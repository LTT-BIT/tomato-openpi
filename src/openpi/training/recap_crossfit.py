"""Episode-disjoint five-fold MC fitting; no outer-fold data selects checkpoints."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def episode_folds(table, seed, folds=5):
    uid = np.asarray(table["episode_uid"])
    role = np.asarray(table["role"])
    assignment = {}
    for group in sorted(set(role)):
        members = sorted(set(uid[role == group]), key=lambda u: hashlib.sha256(f"{seed}:{u}".encode()).hexdigest())
        for i, u in enumerate(members):
            if u in assignment:
                raise ValueError("Episode cannot have multiple source roles")
            assignment[u] = i % folds
    labels = np.array([assignment[u] for u in uid], np.int8)
    if set(labels) != set(range(folds)):
        raise ValueError("Need episodes in all five outer folds")
    return labels


def split_fold(table, labels, fold, seed, inner_fraction):
    uid, role = np.asarray(table["episode_uid"]), np.asarray(table["role"])
    outer = labels == fold
    inner_uids = set()
    for group in sorted(set(role)):
        available = sorted(
            set(uid[~outer & (role == group)]),
            key=lambda u: hashlib.sha256(f"inner:{seed}:{fold}:{u}".encode()).hexdigest(),
        )
        count = max(1, math.ceil(len(available) * inner_fraction))
        if count >= len(available):
            raise ValueError("Need train and inner validation episodes in each source group")
        inner_uids.update(available[:count])
    inner = np.array([u in inner_uids for u in uid])
    train = ~outer & ~inner
    if not train.any() or not inner.any() or not outer.any():
        raise ValueError("Empty crossfit partition")
    return train, inner, outer


def near_batches(train, near, batch_size, fraction, seed, fold, epoch):
    """Disjoint pools; exact quota; shuffled cyclic draws cover both pools per epoch."""
    a = np.flatnonzero(train & near)
    b = np.flatnonzero(train & ~near)
    take = round(batch_size * fraction)
    if not len(a) or not len(b) or not 0 < take < batch_size:
        raise ValueError("Need nonempty train-only near/far pools and nonzero quotas")
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold, epoch]))
    a, b = rng.permutation(a), rng.permutation(b)
    count = max(math.ceil(len(a) / take), math.ceil(len(b) / (batch_size - take)))
    positions = [0, 0]
    pools = [a, b]

    def draw(pool, amount):
        result = []
        while amount:
            p = positions[pool]
            n = min(amount, len(pools[pool]) - p)
            result.extend(pools[pool][p : p + n])
            positions[pool] += n
            amount -= n
            if positions[pool] == len(pools[pool]):
                pools[pool] = rng.permutation(pools[pool])
                positions[pool] = 0
        return result

    for _ in range(count):
        yield rng.permutation(np.array(draw(0, take) + draw(1, batch_size - take)))


def checkpoint_proof(root):
    from openpi.training.recap import digest

    root = Path(root)
    return {name: digest(root / name) for name in ("checkpoint.msgpack", "sampling_state.json", "config.json")}


def read_epoch(root, head, optimizer):
    from openpi.training.recap_experience_value import restore_state

    root = Path(root)
    if json.loads((root / "_SUCCESS").read_text()) != checkpoint_proof(root):
        raise ValueError("Incomplete or changed crossfit epoch")
    return restore_state(root, head, optimizer)


def metric_groups(table, values, mask, options, plan):
    from openpi.training.recap_experience_value import value_metrics

    mask = np.asarray(mask, bool)
    near = np.asarray(table["value_near_takeover"], bool)
    result = {}
    for name, selected in [("global", mask), ("near_takeover", mask & near)]:
        result[name] = (
            value_metrics(table, values, selected, n=plan["n_steps"], denom=plan["task_max_steps"])
            if selected.any()
            else {"validation_frames": 0}
        )
        std = result[name].get("paired_residual_std")
        result[name]["reference_comparison"] = {
            str(scale): {"ratio": None if std is None else std / scale, "below": None if std is None else std < scale}
            for scale in options["error_reference_scales"]
        }
    return result


def validate_oof(table, scores, proof):
    """Reject in-sample values, partial coverage, and forged episode-to-head assignment."""
    if proof.get("prediction_method") != "episode_5fold_crossfit" or len(proof.get("fold_plan", [])) != 5:
        raise ValueError("Five-fold out-of-episode Value predictions required")
    uid = np.asarray(table["episode_uid"])
    labels = episode_folds(table, proof["seed"])
    if not np.array_equal(np.asarray(scores["prediction_fold"]), labels):
        raise ValueError("OOF prediction fold identity differs")
    for f, plan in enumerate(proof["fold_plan"]):
        train = set(plan["train_uids"])
        inner = set(plan["inner_validation_uids"])
        outer = set(plan["outer_test_uids"])
        if (
            train & inner
            or train & outer
            or inner & outer
            or outer != set(uid[labels == f])
            or train | inner | outer != set(uid)
        ):
            raise ValueError("Episode leakage or missing crossfit partition")


def fit_crossfit(x, meta, table, cache_meta, cache, inputs, output, seed, resume=None):
    import os

    import flax.nnx as nnx
    import jax.numpy as jnp
    import pyarrow as pa
    import pyarrow.parquet as pq
    import wandb

    from openpi.models.recap_value import train_step
    from openpi.training.recap import digest
    from openpi.training.recap_experience_value import create_head
    from openpi.training.recap_experience_value import save_state

    options = meta["config"]["head"]
    plan = meta["config"]
    if (
        options["crossfit_folds"] != 5
        or options["target"] != "monte_carlo_gamma1_no_bootstrap"
        or options["quality_pretraining"]
    ):
        raise ValueError("Five scalar MC heads required")
    targets = np.asarray(table["return_target"], np.float32)
    if not np.isfinite(targets).all():
        raise ValueError("Finite MC targets required")
    uid = np.asarray(table["episode_uid"])
    near = np.asarray(table["value_near_takeover"], bool)
    labels = episode_folds(table, seed)
    splits = [split_fold(table, labels, f, seed, options["inner_validation_fraction"]) for f in range(5)]
    fold_plan = [
        {
            "train_uids": sorted(set(uid[a])),
            "inner_validation_uids": sorted(set(uid[b])),
            "outer_test_uids": sorted(set(uid[c])),
        }
        for a, b, c in splits
    ]
    run = {
        "objective": "MC-gamma1-Huber",
        "prediction_method": "episode_5fold_crossfit",
        "seed": seed,
        "options": options,
        "backbone_sha256": cache_meta["backbone_sha256"],
        "feature_manifest_sha256": digest(Path(cache) / "manifest.json"),
        "experience_manifest_sha256": digest(Path(inputs) / "manifest.json"),
        "fold_plan": fold_plan,
    }
    if resume and json.loads(Path(resume, "config.json").read_text()) != run:
        raise ValueError("Resume cache/configuration/episode splits differ")
    Path(output, "config.json").write_text(json.dumps(run, indent=2))
    predicted = np.full(len(table), np.nan, np.float32)
    reports = []
    update = nnx.jit(
        lambda h, o, a, b: train_step(
            h, o, a, b, jnp.ones(len(a), bool), objective="return", huber_delta=options["delta"]
        )
    )
    forward = nnx.jit(lambda h, batch: h(batch))

    def predict_indices(h, indices):
        return np.concatenate(
            [
                np.asarray(forward(h, jnp.asarray(x[indices[start : start + 1024]])))
                for start in range(0, len(indices), 1024)
            ]
        )

    for f, (train, inner, outer) in enumerate(splits):
        directory = Path(output, f"fold-{f}")
        directory.mkdir()
        head, optimizer = create_head(options, seed + f)
        state = {
            "completed_epochs": 0,
            "step": 0,
            "best_loss": None,
            "bad_epochs": 0,
            "best_checkpoint": None,
            "best_epoch": None,
            "fold": f,
        }
        if resume:
            epochs = sorted((Path(resume) / f"fold-{f}").glob("epoch-*"))
            epochs = [e for e in epochs if (e / "_SUCCESS").exists()]
            reference = epochs[-1] if epochs else None
            pointer = Path(resume) / f"fold-{f}" / "resume.json"
            if reference is None and pointer.exists():
                reference = Path(json.loads(pointer.read_text())["last_checkpoint"])
            if reference is not None:
                state = read_epoch(reference, head, optimizer)
                if state.get("fold") != f:
                    raise ValueError("Resume head belongs to another fold")

        def inner_loss(head=head, inner=inner):
            # Uniform inner validation selects checkpoints; outer data never does.
            ids = np.flatnonzero(inner)
            delta = options["delta"]
            error = np.abs(predict_indices(head, ids) - targets[ids])
            return float(np.where(error <= delta, 0.5 * error**2, delta * (error - 0.5 * delta)).mean())

        with (
            wandb.init(
                project="franka-sharpa-recap-v2",
                mode=os.environ.get("WANDB_MODE", "offline"),
                dir=str(directory),
                config={**run, "fold": f},
            ) as tracking,
            (directory / "metrics.jsonl").open("w") as log,
        ):
            for epoch in range(state["completed_epochs"], options["max_epochs"]):
                if state["bad_epochs"] >= options["early_stop_patience"]:
                    break
                near_count = total_count = 0
                for ix in near_batches(
                    train, near, options["batch_size"], options["near_takeover_fraction"], seed, f, epoch
                ):
                    loss = update(head, optimizer, jnp.asarray(x[ix]), jnp.asarray(targets[ix]))
                    state["step"] += 1
                    near_count += int(near[ix].sum())
                    total_count += len(ix)
                score = inner_loss()
                if not np.isfinite(score):
                    raise ValueError("Nonfinite inner validation loss")
                checkpoint = directory / f"epoch-{epoch + 1:03d}"
                checkpoint.mkdir()
                improved = state["best_loss"] is None or score < state["best_loss"] - options["early_stop_min_delta"]
                if improved:
                    state.update(
                        best_loss=score, bad_epochs=0, best_checkpoint=str(checkpoint.resolve()), best_epoch=epoch + 1
                    )
                else:
                    state["bad_epochs"] += 1
                state["completed_epochs"] = epoch + 1
                state["last_checkpoint"] = str(checkpoint.resolve())
                save_state(checkpoint, head, optimizer, state)
                (checkpoint / "config.json").write_text(json.dumps(run, indent=2))
                (checkpoint / "_SUCCESS").write_text(json.dumps(checkpoint_proof(checkpoint)))
                metrics = {
                    "epoch": epoch + 1,
                    "inner_validation_huber": score,
                    "last_train_huber": float(loss),
                    "near_fraction": near_count / total_count,
                    "best_epoch": state["best_epoch"],
                }
                log.write(json.dumps(metrics) + "\n")
                log.flush()
                tracking.log(metrics, step=state["step"])
            (directory / "resume.json").write_text(json.dumps({"last_checkpoint": state["last_checkpoint"]}))
            selected = state["best_checkpoint"]
            if selected is None:
                raise ValueError("No complete best checkpoint")
            best_state = read_epoch(selected, head, optimizer)
            if best_state.get("fold") != f:
                raise ValueError("Selected checkpoint belongs to another fold")
            selected_output = directory / "selected"
            selected_output.mkdir()
            save_state(selected_output, head, optimizer, state)
            predicted[outer] = predict_indices(head, np.flatnonzero(outer))
            report = {
                "fold": f,
                "train_frames": int(train.sum()),
                "inner_validation_frames": int(inner.sum()),
                "outer_test_frames": int(outer.sum()),
                "trained_epochs": state["completed_epochs"],
                "best_epoch": state["best_epoch"],
                "best_inner_validation_huber": state["best_loss"],
                "early_stopped": state["bad_epochs"] >= options["early_stop_patience"],
                "stop_reason": "inner_validation_patience"
                if state["bad_epochs"] >= options["early_stop_patience"]
                else "max_epochs",
                "selected_checkpoint_sha256": digest(selected_output / "checkpoint.msgpack"),
                "metrics": metric_groups(table, np.where(outer, predicted, 0), outer, options, plan),
            }
            (directory / "report.json").write_text(json.dumps(report, indent=2))
            reports.append(report)
            tracking.summary.update({"outer_test_mae": report["metrics"]["global"]["validation_mae"]})
    if not np.isfinite(predicted).all():
        raise ValueError("Incomplete OOF coverage")
    scores = pa.table(
        {
            "episode_uid": table["episode_uid"],
            "source_frame_index": table["source_frame_index"],
            "predicted_value": predicted,
            "prediction_fold": labels,
        }
    )
    proof = {
        **run,
        "diagnostic_only": False,
        "fold_checkpoints": {str(r["fold"]): r["selected_checkpoint_sha256"] for r in reports},
    }
    validate_oof(table, scores, proof)
    pq.write_table(scores, Path(output, "predictions.parquet"))
    proof["predictions_sha256"] = digest(Path(output, "predictions.parquet"))
    Path(output, "predictions.json").write_text(json.dumps(proof, indent=2))
    validation = {
        "prediction_method": "episode_5fold_crossfit",
        "folds": reports,
        "pooled_oof": metric_groups(table, predicted, np.ones(len(table), bool), options, plan),
    }
    Path(output, "validation.json").write_text(json.dumps(validation, indent=2))
    return run
