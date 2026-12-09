"""Train/infer a single scalar RECAP head on frozen observation features.

Feature extraction uses models.recap_value.encode_observation and the existing
VLA preprocessing. This module never reads body_part or action masks as inputs.
"""

import hashlib
import json
from pathlib import Path

from flax import serialization
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.models.recap_value import ScalarValueHead
from openpi.models.recap_value import train_step
from openpi.training.recap import digest

FEATURE_INPUTS = ["images", "state", "task_prompt"]


def uid_validation(uid, *, seed=0):
    """Deterministic 20% UID-level holdout, identical for every frame of a UID."""
    return int(hashlib.sha256(f"{seed}:{uid}".encode()).hexdigest()[:8], 16) % 5 == 0


def save_features(path, features, uids, frames, *, source_manifest_sha256, backbone_sha256, norm_sha256):
    """Bind a frozen observation cache; callers must use encode_observation."""
    path = Path(path)
    metadata = path.with_suffix(".json")
    if path.suffix != ".npz" or path.exists() or metadata.exists():
        raise ValueError("Feature cache must be a new .npz path")
    features, uids, frames = np.asarray(features), np.asarray(uids), np.asarray(frames)
    if features.ndim != 2 or not len(features) or len(features) != len(uids) or len(features) != len(frames):
        raise ValueError("Feature rows and UID/frame identities must align")
    if not np.isfinite(features).all() or len(set(zip(uids, frames, strict=True))) != len(frames):
        raise ValueError("Invalid or duplicate observation features")
    for identity in (source_manifest_sha256, backbone_sha256, norm_sha256):
        if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError("Feature identities must be explicit SHA256 fingerprints")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=features.astype(np.float32), episode_uid=uids.astype(str), source_frame_index=frames)
    metadata.write_text(
        json.dumps(
            {
                "schema": "recap-observation-features-v1",
                "feature_sha256": digest(path),
                "source_manifest_sha256": source_manifest_sha256,
                "backbone_sha256": backbone_sha256,
                "norm_sha256": norm_sha256,
                "inputs": FEATURE_INPUTS,
                "frozen_backbone": True,
            },
            indent=2,
        )
    )


def load_features(path):
    path = Path(path)
    if path.is_dir():
        metadata = json.loads((path / "metadata.json").read_text())
        proof = json.loads((path / "_SUCCESS").read_text())
        if metadata.get("schema") == "recap-observation-features-view-v1":
            from openpi.training.recap import verify_v1

            if proof.get("metadata_sha256") != digest(path / "metadata.json") or metadata["binding_sha256"] != digest(
                path / "binding.json"
            ):
                raise ValueError("Cache binding proof changed")
            binding = json.loads((path / "binding.json").read_text())
            original = Path(binding["original_cache"]).resolve()
            if original == path.resolve() or binding.get("schema") != "recap-cache-binding-v1":
                raise ValueError("Invalid cache binding")
            if (
                digest(original / "metadata.json") != binding["original_metadata_sha256"]
                or json.loads((original / "metadata.json").read_text()).get("schema") != "recap-observation-features-v2"
            ):
                raise ValueError("Original cache identity changed or nested view")
            x, uids, frames, base = load_features(original)
            if (
                base.get("cache_binding_sha256")
                or base["source_manifest_sha256"] != binding["original_source_manifest_sha256"]
                or base["feature_sha256"] != binding["feature_sha256"]
                or len(x) != binding["rows"]
                or binding.get("observation_inputs_identical") is not True
                or verify_v1(binding["published_root"]) != binding["source_manifest_sha256"]
            ):
                raise ValueError("Bound release/cache identity changed")
            return (
                x,
                uids,
                frames,
                {
                    **base,
                    "source_manifest_sha256": binding["source_manifest_sha256"],
                    "original_source_manifest_sha256": base["source_manifest_sha256"],
                    "cache_binding_sha256": metadata["binding_sha256"],
                },
            )
        if (
            metadata.get("schema") != "recap-observation-features-v2"
            or proof.get("metadata_sha256") != digest(path / "metadata.json")
            or metadata.get("conditioned") is not False
            or metadata.get("inputs") != FEATURE_INPUTS
            or metadata.get("frozen_backbone") is not True
        ):
            raise ValueError("Incomplete or incompatible observation cache")
        for name in ("features.npy", "episode_uid.npy", "source_frame_index.npy", "source_proof.json"):
            if metadata["files"].get(name) != digest(path / name):
                raise ValueError("Observation cache payload changed")
        features = np.load(path / "features.npy", mmap_mode="r")
        uids = np.load(path / "episode_uid.npy", allow_pickle=False)
        frames = np.load(path / "source_frame_index.npy", allow_pickle=False)
        if (
            features.ndim != 2
            or features.shape[0] != metadata["rows"]
            or len(uids) != len(features)
            or frames.shape != uids.shape
            or not np.isfinite(features).all()
            or len(set(zip(uids, frames, strict=True))) != len(frames)
        ):
            raise ValueError("Invalid observation cache rows")
        return features, uids, frames, metadata
    metadata = json.loads(path.with_suffix(".json").read_text())
    if (
        metadata.get("schema") != "recap-observation-features-v1"
        or metadata.get("inputs") != FEATURE_INPUTS
        or metadata.get("frozen_backbone") is not True
        or metadata.get("feature_sha256") != digest(path)
    ):
        raise ValueError("Feature cache provenance or payload mismatch")
    with np.load(path, allow_pickle=False) as cache:
        features, uids, frames = cache["features"], cache["episode_uid"], cache["source_frame_index"]
    if (
        features.ndim != 2
        or uids.shape != (len(features),)
        or frames.shape != uids.shape
        or not np.isfinite(features).all()
        or len(set(zip(uids, frames, strict=True))) != len(frames)
    ):
        raise ValueError("Invalid observation cache")
    return features, uids, frames, metadata


def predict_head(head, features, *, batch_size=1024):
    """Detached scalar prediction snapshot; one trainable Head, no target network."""
    forward = nnx.jit(lambda model, batch: model(batch))
    return np.concatenate(
        [
            np.asarray(forward(head, jnp.asarray(features[i : i + batch_size])))
            for i in range(0, len(features), batch_size)
        ]
    )


def fit_head(
    feature_path,
    feedback_root,
    output,
    *,
    steps=2000,
    batch_size=256,
    learning_rate=1e-3,
    seed=0,
    target_root=None,
    initialize_head=None,
    bootstrap_refresh_steps=100,
):
    """Quality-stage training with balanced BCE and held-out recording UIDs.

    An explicit command is required to train; audit/prepare never call this.
    The final artifact includes head + optimizer + RNG/step state and provenance.
    """
    import wandb

    feedback_root, output = Path(feedback_root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if steps <= 0 or batch_size <= 0 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training budget and learning rate must be positive")
    x, uids, frames, metadata = load_features(feature_path)
    feedback_meta = json.loads((feedback_root / "metadata.json").read_text())
    if (
        feedback_meta.get("schema") != "recap-global-feedback-v1"
        or feedback_meta["source_manifest_sha256"] != metadata["source_manifest_sha256"]
        or feedback_meta["feedback_sha256"] != digest(feedback_root / "feedback.parquet")
    ):
        raise ValueError("Feedback/feature identities differ")
    if "published_root" in feedback_meta and output.resolve().is_relative_to(
        Path(feedback_meta["published_root"]).resolve()
    ):
        raise ValueError("Head output must be outside published datasets")
    table = pq.read_table(feedback_root / "feedback.parquet")
    lookup = {
        (uid, frame): (label, known)
        for uid, frame, label, known in zip(
            table["episode_uid"].to_pylist(),
            table["source_frame_index"].to_pylist(),
            table["quality_label"].to_pylist(),
            table["quality_known"].to_pylist(),
            strict=True,
        )
    }
    if len(lookup) != len(table):
        raise ValueError("Duplicate training feedback identity")
    target_meta = None
    td = None
    if target_root is not None:
        target_root = Path(target_root)
        target_meta = json.loads((target_root / "metadata.json").read_text())
        if (
            target_meta.get("schema") not in ("recap-scalar-targets-v1", "recap-scalar-targets-v2")
            or target_meta["source_manifest_sha256"] != metadata["source_manifest_sha256"]
            or target_meta["feedback_sha256"] != feedback_meta["feedback_sha256"]
            or target_meta["targets_sha256"] != digest(target_root / "targets.parquet")
        ):
            raise ValueError("Return target provenance differs")
        targets = pq.read_table(target_root / "targets.parquet")
        return_lookup = {
            (u, f): (v, valid)
            for u, f, v, valid in zip(
                targets["episode_uid"].to_pylist(),
                targets["source_frame_index"].to_pylist(),
                targets["return_target"].to_pylist(),
                targets["return_valid"].to_pylist(),
                strict=True,
            )
        }
        if len(return_lookup) != len(targets) or set(return_lookup) != set(lookup):
            raise ValueError("Return target identities differ from feedback")
        lookup = return_lookup
        if target_meta.get("target_mode") == "nstep_td":
            from openpi.training.recap import RewardConfig
            from openpi.training.recap_td import read_td

            if type(bootstrap_refresh_steps) is not int or bootstrap_refresh_steps <= 0:
                raise ValueError("Positive bootstrap refresh interval required")
            if list(
                zip(targets["episode_uid"].to_pylist(), targets["source_frame_index"].to_pylist(), strict=True)
            ) != list(zip(uids.tolist(), frames.tolist(), strict=True)):
                raise ValueError("TD bootstrap indices require exact feature order")
            td = read_td(targets, RewardConfig(**target_meta["reward_config"]))
    target = []
    for uid, frame in zip(uids, frames, strict=True):
        key = (str(uid), int(frame))
        if key not in lookup:
            raise ValueError("Observation not present in frozen feedback")
        label, known = lookup[key]
        target.append(label if known else np.nan)
    target = np.asarray(target, np.float32)
    mc_target = target.copy()
    if td is not None:
        target = td.reward_return.astype(np.float32)
    validation = np.array([uid_validation(uid, seed=seed) for uid in uids])
    valid = np.isfinite(target)
    train_ids = np.flatnonzero(valid & ~validation)
    val_ids = np.flatnonzero(valid & validation)
    if not len(train_ids) or not len(val_ids):
        raise ValueError("Need UID-disjoint train/validation targets")
    if target_root is None and not all(np.any(target[train_ids] == c) for c in (0, 1)):
        raise ValueError("Need UID-disjoint train/validation and both training classes")
    positive_weight = (
        float(np.sum(target[train_ids] == 0) / np.sum(target[train_ids] == 1)) if target_root is None else 1.0
    )
    head = ScalarValueHead(x.shape[1], rngs=nnx.Rngs(seed))
    if initialize_head is not None:
        initial_root = Path(initialize_head)
        initial_config = json.loads((initial_root / "config.json").read_text())
        for key in ("source_manifest_sha256", "backbone_sha256", "norm_sha256", "inputs", "preprocessing_sha256"):
            if initial_config.get(key) != metadata.get(key):
                raise ValueError("Head initialization identity differs")
        if initial_config["seed"] != seed:
            raise ValueError("Keep the same UID split seed across head stages")
        payload = serialization.msgpack_restore((initial_root / "checkpoint.msgpack").read_bytes())
        state = nnx.state(head)
        state.replace_by_pure_dict(payload["head"])
        nnx.update(head, state)
    if td is not None:
        # Carry learned quality features, not classification logits as return values.
        head.out.kernel.value = jnp.zeros_like(head.out.kernel.value)
        head.out.bias.value = jnp.zeros_like(head.out.bias.value)
    snapshot = np.zeros(len(x), np.float32) if td is not None else None
    snapshot_step = 0
    optimizer = nnx.Optimizer(head, optax.adam(learning_rate))
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True)
    run_config = {
        **metadata,
        "objective": "global-quality-bce" if target_root is None else "feedback-return-huber",
        "config_name": "recap.global-feedback.v1",
        "experiment_name": output.name,
        "english_prompts": sorted(set(table["task_prompt"].to_pylist())),
        "implementation_sha256": digest(Path(__file__)),
        "steps": steps,
        "seed": seed,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "positive_weight": positive_weight,
        "train_samples": len(train_ids),
        "validation_samples": len(val_ids),
        "train_uids": sorted(set(uids[train_ids].tolist())),
        "validation_uids": sorted(set(uids[val_ids].tolist())),
        "feedback_sha256": feedback_meta["feedback_sha256"],
        "published_root": feedback_meta.get("published_root"),
        "head_input_dim": x.shape[1],
        "head_hidden_dim": 256,
        "targets_sha256": None if target_meta is None else target_meta["targets_sha256"],
        "target_configuration": target_meta,
        "target_mode": None if target_meta is None else target_meta.get("target_mode", "terminal_mc"),
        "bootstrap_refresh_steps": bootstrap_refresh_steps if td is not None else None,
        "value_output_zero_initialized": td is not None,
        "initial_head_sha256": None
        if initialize_head is None
        else digest(Path(initialize_head) / "checkpoint.msgpack"),
    }
    (output / "config.json").write_text(json.dumps(run_config, indent=2))
    run = wandb.init(project="franka-sharpa-recap", mode="offline", dir=str(output), config=run_config)
    update = nnx.jit(train_step, static_argnames=("objective", "positive_weight"))
    try:
        with (output / "metrics.jsonl").open("w") as log:
            for step in range(steps):
                if td is not None and step and step % bootstrap_refresh_steps == 0:
                    from openpi.training.recap_td import targets_from_values

                    snapshot = predict_head(head, x)
                    snapshot_step = step
                    target = targets_from_values(td, snapshot).astype(np.float32)
                ids = rng.choice(train_ids, size=batch_size, replace=True)
                loss = update(
                    head,
                    optimizer,
                    jnp.asarray(x[ids]),
                    jnp.asarray(target[ids]),
                    jnp.ones(batch_size, bool),
                    objective="quality" if target_root is None else "return",
                    positive_weight=positive_weight,
                )
                if not np.isfinite(float(loss)):
                    raise FloatingPointError("Non-finite quality loss")
                if step % 100 == 0 or step + 1 == steps:
                    if td is not None:
                        from openpi.training.recap_td import td_metrics

                        current = predict_head(head, x)
                        validation_metrics = td_metrics(
                            td, current, np.asarray(table["quality_label"], float), validation
                        )
                        metrics = {
                            "step": step + 1,
                            "train_loss": float(loss),
                            "validation_td_residual_mae": validation_metrics["all"]["mae"],
                            "validation_td_contexts": validation_metrics,
                        }
                        mc_ids = validation & np.isfinite(mc_target)
                        if mc_ids.any():
                            metrics["validation_mc_mae_audit"] = float(
                                np.abs(current[mc_ids] - mc_target[mc_ids]).mean()
                            )
                    else:
                        error = count = 0
                        for start in range(0, len(val_ids), batch_size):
                            vi = val_ids[start : start + batch_size]
                            predicted = np.asarray(head(jnp.asarray(x[vi])))
                            if target_root is None:
                                error += float(np.sum((predicted >= 0) == target[vi]))
                            else:
                                error += float(np.sum(np.abs(predicted - target[vi])))
                            count += len(vi)
                        metric_name = "validation_accuracy" if target_root is None else "validation_return_mae"
                        metrics = {"step": step + 1, "train_loss": float(loss), metric_name: error / count}
                    log.write(json.dumps(metrics) + "\n")
                    log.flush()
                    run.log(metrics, step=step + 1)
        payload = {"head": nnx.state(head).to_pure_dict(), "optimizer": nnx.state(optimizer).to_pure_dict()}
        if td is not None:
            payload["bootstrap_snapshot"] = snapshot
            payload["bootstrap_snapshot_step"] = snapshot_step
        (output / "checkpoint.msgpack").write_bytes(serialization.to_bytes(jax.device_get(payload)))
        (output / "sampling_state.json").write_text(json.dumps({"step": steps, "rng": rng.bit_generator.state}))
    finally:
        run.finish()
    return run_config


def score_head(feature_path, checkpoint_root, output):
    """Export quality probabilities or expected returns, explicitly tagged."""
    output, checkpoint_root = Path(output), Path(checkpoint_root)
    if output.suffix != ".parquet" or output.exists():
        raise FileExistsError("Scores need a new .parquet path")
    x, uids, frames, metadata = load_features(feature_path)
    config = json.loads((checkpoint_root / "config.json").read_text())
    for key in ("source_manifest_sha256", "backbone_sha256", "norm_sha256", "inputs", "preprocessing_sha256"):
        if config.get(key) != metadata.get(key):
            raise ValueError(f"Inference feature identity differs: {key}")
    if config.get("published_root") and output.resolve().is_relative_to(Path(config["published_root"]).resolve()):
        raise ValueError("Score output must be outside published datasets")
    if output.with_suffix(".json").exists():
        raise FileExistsError(output.with_suffix(".json"))
    quality = config["objective"] == "global-quality-bce"
    if not quality and config["objective"] != "feedback-return-huber":
        raise ValueError("Unknown scalar checkpoint objective")
    head = ScalarValueHead(config["head_input_dim"], hidden_dim=config["head_hidden_dim"], rngs=nnx.Rngs(0))
    payload = serialization.msgpack_restore((checkpoint_root / "checkpoint.msgpack").read_bytes())
    state = nnx.state(head)
    state.replace_by_pure_dict(payload["head"])
    nnx.update(head, state)
    chunks = []
    for i in range(0, len(x), 256):
        prediction = head(jnp.asarray(x[i : i + 256]))
        chunks.append(np.asarray(jax.nn.sigmoid(prediction) if quality else prediction))
    score = np.concatenate(chunks)
    output.parent.mkdir(parents=True, exist_ok=True)
    column = "quality_score" if quality else "expected_return"
    pq.write_table(pa.table({"episode_uid": uids, "source_frame_index": frames, column: score}), output)
    report = {
        "samples": len(score),
        "checkpoint_sha256": digest(checkpoint_root / "checkpoint.msgpack"),
        "diagnostic_only": config.get("diagnostic_only", False),
        "objective": config["objective"],
        "target_mode": config.get("target_mode"),
        "targets_sha256": config["targets_sha256"],
        "prediction_sha256": digest(output),
        "source_manifest_sha256": metadata["source_manifest_sha256"],
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report
