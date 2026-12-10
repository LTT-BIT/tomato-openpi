"""Explicit v2 preparation, GPU-gated extraction/fitting, publication and diagnostics."""

import argparse
import json
from pathlib import Path


def analyze(inputs, output, *, predictions=None, seed=None):
    import numpy as np
    import pyarrow.parquet as pq

    from openpi.training.recap_crossfit import episode_folds
    from openpi.training.recap_crossfit import metric_groups
    from openpi.training.recap_crossfit import validate_oof
    from openpi.training.recap_experience_policy import load_experience
    from openpi.training.recap_experience_value import new_output

    meta, table = load_experience(inputs, require_conditions=predictions is None)
    out = new_output(output, meta)
    proof = json.loads(Path(predictions).with_suffix(".json").read_text()) if predictions else {}
    if seed is None:
        seed = proof.get("seed", meta.get("value_split_seed", 0))
    if predictions:
        scores = pq.read_table(predictions)
        for key in ("episode_uid", "source_frame_index"):
            if not scores[key].equals(table[key]):
                raise ValueError("Prediction identities differ")
        values = np.asarray(scores["predicted_value"])
    else:
        values = np.asarray(table["predicted_value"])
    labels = episode_folds(table, seed)
    if predictions:
        validate_oof(table, scores, proof)
    elif meta.get("prediction_method") != "episode_5fold_crossfit" or not np.array_equal(
        np.asarray(table["prediction_fold"]), labels
    ):
        raise ValueError("Analysis requires episode OOF values")
    options = meta["config"]["head"]
    report = {
        "pooled_oof": metric_groups(table, values, np.ones(len(table), bool), options, meta["config"]),
        "folds": {str(f): metric_groups(table, values, labels == f, options, meta["config"]) for f in range(5)},
        "seed": seed,
    }
    if not predictions:
        role = np.asarray(table["role"])
        human = np.asarray(table["is_human"], bool)
        policy = np.asarray(table["is_policy"], bool)
        condition = table["condition"].to_pylist()
        condition = np.array([-1 if v is None else v for v in condition])
        a = np.asarray(table["raw_advantage"])
        retry = np.asarray(table["retry_roll_negative"], bool)

        def summary(mask):
            x = a[mask]
            return {
                "frames": int(mask.sum()),
                "positive_fraction_all_frames": float(np.mean(condition[mask] == 1)) if mask.any() else None,
                "unconditioned_frames": int(np.sum(condition[mask] == -1)),
                "raw_A_quantiles": np.quantile(x, [0, 0.1, 0.5, 0.9, 1]).tolist() if len(x) else [],
                "raw_A_positive": int((x > 0).sum()),
                "raw_A_zero": int((x == 0).sum()),
                "raw_A_negative": int((x < 0).sum()),
            }

        report["by_source"] = {
            key: summary(mask)
            for key, mask in {
                "all": np.ones(len(table), bool),
                "demo": role == "demo",
                "dagger_policy": (role == "dagger") & policy,
                "dagger_human": (role == "dagger") & human,
                "retry_roll_pre_window": retry,
            }.items()
        }
        plot_curves(table, values, a, meta, out)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def plot_curves(table, values, advantage, meta, out):
    """Event-aligned descriptive traces and same-episode, same-stage normal controls."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    uid = np.asarray(table["episode_uid"])
    clock = np.asarray(table["source_timestamp_ns"])
    prompts = np.asarray(table["stage_prompt"])
    ids = np.asarray(table["intervention_id"])
    policy = np.asarray(table["is_policy"], bool)
    valid = np.asarray(table["action_valid"], bool)
    retry = np.asarray(table["retry_roll_negative"], bool)
    early = np.asarray(table["early_pre_window"], bool)
    events = pq.read_table(Path(meta["config"]["local_root"]) / "events/intervention_index.parquet").to_pylist()
    rows = []
    offsets = np.arange(-60, 61)
    matches = 0
    for event in events:
        positions = np.flatnonzero(uid == event["episode_uid"])
        local = int(np.searchsorted(clock[positions], event["human_start_ns"]))
        if local >= len(positions):
            continue
        center = positions[local]
        stage = prompts[center]
        normal = positions[
            (ids[positions] <= 0)
            & policy[positions]
            & valid[positions]
            & ~retry[positions]
            & ~early[positions]
            & (prompts[positions] == stage)
        ]
        normal = normal[(normal >= positions[0] + 60) & (normal + 110 <= positions[-1])]
        controls = []
        for x in normal:
            window = slice(x - 60, x + 111)
            if np.all(ids[window] <= 0) and np.all(prompts[window] == stage):
                controls = [int(x)]
                matches += 1
                break
        for kind, c in [("takeover", center)] + [("same_stage_normal", x) for x in controls]:
            for d in offsets:
                i = c + int(d)
                if i < positions[0] or i > positions[-1]:
                    continue
                dv = values[i + 50] - values[i] if i + 50 <= positions[-1] else None
                rows.append(
                    {
                        "event_key": event["event_key"],
                        "reason": event["reason"],
                        "kind": kind,
                        "offset_retained_frames": int(d),
                        "value": float(values[i]),
                        "delta_value_50": None if dv is None else float(dv),
                        "raw_advantage": float(advantage[i]),
                    }
                )
    pq.write_table(pa.Table.from_pylist(rows), out / "event_curves.parquet")
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for kind in ("takeover", "same_stage_normal"):
        for ax, key in zip(axes, ("value", "delta_value_50", "raw_advantage"), strict=True):
            means = []
            for d in offsets:
                y = [
                    r[key]
                    for r in rows
                    if r["kind"] == kind and r["offset_retained_frames"] == d and r[key] is not None
                ]
                means.append(np.mean(y) if y else np.nan)
            ax.plot(offsets / 30, means, label=kind)
            ax.set_ylabel(key)
            ax.axvline(0, color="gray")
            ax.legend()
    axes[-1].set_xlabel("Retained-frame seconds relative to event (not wall-clock gaps)")
    fig.tight_layout()
    fig.savefig(out / "takeover_value_curves.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for event in events:
        if event["reason"] == "F01_early":
            trace = [
                r
                for r in rows
                if r["event_key"] == event["event_key"] and r["kind"] == "takeover" and r["offset_retained_frames"] <= 0
            ]
            ax.plot([r["offset_retained_frames"] / 30 for r in trace], [r["raw_advantage"] for r in trace], alpha=0.15)
    ax.axhline(0, color="gray")
    ax.set(xlabel="Retained-frame seconds before Early", ylabel="Raw Advantage")
    fig.tight_layout()
    fig.savefig(out / "early_advantage.png")
    plt.close(fig)
    (out / "curve_matching.json").write_text(
        json.dumps(
            {
                "events": len(events),
                "matched_same_episode_same_stage": matches,
                "unmatched": len(events) - matches,
                "note": "Descriptive diagnostics; no causal or success-rate claim",
            }
        )
    )


def compare_conditions(infer, observations, noise):
    """Supply identical observation and diffusion noise to both conditions; no CFG."""
    import numpy as np

    rows = []
    for i, obs in enumerate(observations):
        positive = infer({**obs, "recap.condition": 1}, noise=noise)["actions"]
        negative = infer({**obs, "recap.condition": 0}, noise=noise)["actions"]
        delta = np.asarray(positive) - np.asarray(negative)
        if delta.shape != (50, 58):
            raise ValueError("Expected full 50 x 58 output chunks")
        rows.append(
            {
                "observation": i,
                "mean_absolute_difference": float(np.abs(delta).mean()),
                "rms_difference": float(np.sqrt(np.mean(delta**2))),
                "max_absolute_difference": float(np.abs(delta).max()),
            }
        )
    return rows


def probe(inputs, policy_params, output, indices, *, approved=False, seed=0):
    """Post-policy validation only, with fixed noise and original output transforms."""
    from dataclasses import replace

    import flax.nnx as nnx
    import jax
    import numpy as np

    from openpi import transforms
    from openpi.models.model import Observation
    from openpi.models.model import restore_params
    from openpi.training.recap_experience_policy import ExperienceDataset
    from openpi.training.recap_experience_policy import checkpoint_config
    from openpi.training.recap_experience_policy import checkpoint_data
    from openpi.training.recap_experience_policy import load_experience
    from openpi.training.recap_experience_value import gpu_gate
    from openpi.training.recap_experience_value import new_output

    gpu_gate(approved)
    meta, _ = load_experience(inputs, require_conditions=True)
    out = new_output(output, meta)
    base = checkpoint_config(meta["config"], lora=True)
    policy = base.model.load(restore_params(policy_params), remove_extra_params=False)
    policy.eval()
    data = checkpoint_data(meta["config"], base.model)
    data = replace(data, recap_experience_root=inputs)
    dataset = ExperienceDataset(data, base.model)
    sample_actions = nnx.jit(lambda m, o, z: m.sample_actions(jax.random.key(seed), o, noise=z))
    output_transform = transforms.compose(
        [
            *data.model_transforms.outputs,
            transforms.Unnormalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.data_transforms.outputs,
        ]
    )
    chunks = []

    def infer(raw, noise):
        sample = dataset.pipeline(raw)
        obs = Observation.from_dict(jax.tree.map(lambda x: np.asarray(x)[None], sample))
        actions = np.asarray(sample_actions(policy, obs, noise))[0]
        result = output_transform({"actions": actions, "state": sample["state"]})
        chunks.append(result["actions"])
        return result

    if any(dataset.table["stage_filled"][i].as_py() for i in indices):
        raise ValueError("Filled-stage frames are always unconditioned; choose other probe frames")
    observations = [dataset.raw(i)[0] for i in indices]
    noise = jax.random.normal(jax.random.key(seed), (1, 50, 58))
    result = compare_conditions(infer, observations, noise)
    np.save(out / "action_blocks.npy", np.asarray(chunks).reshape(len(indices), 2, 50, 58))
    (out / "report.json").write_text(
        json.dumps(
            {
                "indices": indices,
                "seed": seed,
                "same_noise": True,
                "differences": result,
                "units": "physical joint targets after checkpoint inverse transforms",
            },
            indent=2,
        )
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--config", required=True)
    a.add_argument("--output", required=True)
    for name in ("extract", "fit", "publish", "analyze"):
        a = sub.add_parser(name)
        a.add_argument("--inputs", required=True)
        a.add_argument("--output", required=True)
        if name in ("extract", "fit"):
            a.add_argument("--gpu-approved", action="store_true")
        if name == "extract":
            a.add_argument("--batch-size", type=int, default=8)
        if name == "fit":
            a.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
            a.add_argument("--cache", required=True)
            a.add_argument("--resume")
            a.add_argument("--seed", type=int, default=0)
        if name == "publish":
            a.add_argument("--values", required=True)
            a.add_argument("--early-pre-window", choices=("advantage", "unconditioned"))
        if name == "analyze":
            a.add_argument("--predictions")
            a.add_argument("--seed", type=int)
    a = sub.add_parser("probe")
    a.add_argument("--inputs", required=True)
    a.add_argument("--policy-params", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--indices", type=int, nargs="+", required=True)
    a.add_argument("--gpu-approved", action="store_true")
    a.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    args = vars(a)
    command = args.pop("command")
    if command == "prepare":
        from openpi.training.recap_experience import build_inputs

        return build_inputs(json.loads(Path(args.pop("config")).read_text()), **args)
    if command == "publish":
        from openpi.training.recap_experience import publish_conditions

        args["values_path"] = args.pop("values")
        return publish_conditions(**args)
    if command == "analyze":
        return analyze(**args)
    if command == "probe":
        args["approved"] = args.pop("gpu_approved")
        return probe(**args)
    from openpi.training.recap_experience_value import extract
    from openpi.training.recap_experience_value import fit

    args["approved"] = args.pop("gpu_approved")
    return {"extract": extract, "fit": fit}[command](**args)


if __name__ == "__main__":
    main()
