"""Read-only formal RECAP plan checks and held-out head acceptance; never train."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi.training.recap import RewardConfig
from openpi.training.recap import digest
from openpi.training.recap_head import load_features
from openpi.training.recap_head import uid_validation
from openpi.training.recap_td import read_td
from openpi.training.recap_td import td_metrics

DEFAULT_PLAN = Path(__file__).resolve().parents[1] / "training_configs/experiments/tomato_sharpa/recap/formal_2s.json"


def validate_plan(path):
    path = Path(path)
    plan = json.loads(path.read_text())
    release = json.loads(path.with_name("policy.release.example.json").read_text())
    head, actor = plan["head"], plan["policy"]
    if (
        plan["schema"] != "recap-formal-plan-v1"
        or plan["auto_start"] is not False
        or head["outputs"] != 1
        or head["parameters"] != head["input_dim"] * head["hidden_dim"] + 2 * head["hidden_dim"] + 1
        or head["seed"] != plan["split"]["seed"]
    ):
        raise ValueError("Invalid single-head formal plan")
    if release["training_plan_sha256"] != digest(path) or release["status"] == "ready":
        raise ValueError("Template must bind the plan and remain blocked")
    for key in (
        "batch_size",
        "fsdp_devices",
        "num_train_steps",
        "lr_schedule",
        "optimizer",
        "save_interval",
        "keep_period",
        "log_interval",
        "seed",
        "model_seed",
        "data_seed",
        "augmentation_seed",
    ):
        if release[key] != actor[key]:
            raise ValueError(f"Policy template differs: {key}")
    if release["dataset_root"] != plan["dataset_root"] or release["advantage_root"] is not None:
        raise ValueError("Template must await the accepted model Advantage")
    return plan


def target_path(plan, inputs_root=None):
    return Path(inputs_root) / "targets" if inputs_root else Path(plan["targets_root"])


def split_counts(feedback, targets, seed):
    uids = np.asarray(feedback["episode_uid"].to_pylist())
    q = np.asarray(feedback["quality_label"], float)
    returns = (
        np.asarray(targets["td_valid"], bool)
        if "td_valid" in targets.column_names
        else np.isfinite(np.asarray(targets["return_target"], float))
    )
    validation = np.asarray([uid_validation(u, seed=seed) for u in uids])
    result = {}
    for name, mask in [("train", ~validation), ("validation", validation)]:
        valid = mask & np.isfinite(q)
        result[name] = {
            "recordings": len(set(uids[mask].tolist())),
            "quality": {
                "valid": int(valid.sum()),
                "negative": int(np.sum(valid & (q == 0))),
                "positive": int(np.sum(valid & (q == 1))),
            },
            "return_valid": int(np.sum(mask & returns)),
        }
    return result


def check_inputs(plan, inputs_root=None):
    root = Path(inputs_root or plan["inputs_root"])
    missing = [
        str(root / name) for name in ("features-bound/_SUCCESS", "feedback/metadata.json") if not (root / name).exists()
    ]
    if not (target_path(plan, inputs_root) / "metadata.json").exists():
        missing.append(str(target_path(plan, inputs_root) / "metadata.json"))
    if missing:
        return {
            "head_inputs_verified": False,
            "missing": missing,
            "local_staging_required": True,
            "formal_training_started": False,
        }
    x, u, f, meta = load_features(root / "features-bound")
    for key, expected in [
        ("source_manifest_sha256", plan["dataset_manifest_sha256"]),
        ("feature_sha256", plan["original_feature_sha256"]),
        ("backbone_sha256", plan["backbone_sha256"]),
        ("norm_sha256", plan["norm_sha256"]),
    ]:
        if meta[key] != expected:
            raise ValueError(f"Formal input identity differs: {key}")
    if list(x.shape) != [plan["acceptance"]["inputs"]["frames"], plan["head"]["input_dim"]]:
        raise ValueError("Formal feature shape differs")
    feedback, targets = _tables(root, plan, inputs_root)
    keys = list(zip(u.tolist(), f.tolist(), strict=True))
    for table in (feedback, targets):
        if keys != list(zip(table["episode_uid"].to_pylist(), table["source_frame_index"].to_pylist(), strict=True)):
            raise ValueError("Formal UID/frame order differs")
    counts = split_counts(feedback, targets, plan["split"]["seed"])
    for name in ("train", "validation"):
        if (
            counts[name]["recordings"] != plan["split"][name + "_recordings"]
            or counts[name]["quality"] != plan["split"]["quality_" + name]
            or counts[name]["return_valid"] != plan["split"]["return_" + name]
        ):
            raise ValueError("Frozen formal split counts changed")
    target_meta = json.loads((target_path(plan, inputs_root) / "metadata.json").read_text())
    td = read_td(targets, RewardConfig(**target_meta["reward_config"]))
    q = np.asarray(feedback["quality_label"], float)
    observed = {
        "valid": int(td.valid.sum()),
        "negative_feedback": int(np.sum(td.valid & (q == 0))),
        "positive_feedback": int(np.sum(td.valid & (q == 1))),
        "nonzero_reward_return": int(np.sum(td.valid & (td.reward_return != 0))),
        "nonzero_recordings": len(set(u[td.valid & (td.reward_return != 0)].tolist())),
    }
    for key, value in observed.items():
        if value != plan["value_target_review"]["observed"][key]:
            raise ValueError("TD target coverage changed; version the formal plan")
    for name in ("negative", "positive"):
        if observed[name + "_feedback"] / target_meta["td_coverage"]["eligible_" + name] < 0.99:
            raise ValueError("TD feedback coverage below 99 percent")
    return {
        "head_inputs_verified": True,
        "split": counts,
        "feature_shape": list(x.shape),
        "quality_stage_ready_on_verified_inputs": True,
        "value_stage_ready": plan["value_target_review"]["status"] != "blocked",
        "value_target_review": plan["value_target_review"],
        "policy_ready": False,
        "policy_blockers": [
            "accepted formal Value/Advantage required",
            "native capacity check required",
        ],
        "formal_training_started": False,
    }


def _tables(root, plan, inputs_root=None):
    root = Path(root)
    target_root = target_path(plan, inputs_root)
    for name, field in [("feedback", "feedback_sha256"), ("targets", "targets_sha256")]:
        metadata = json.loads(((root / name if name == "feedback" else target_root) / "metadata.json").read_text())
        if (
            metadata["source_manifest_sha256"] != plan["dataset_manifest_sha256"]
            or digest((root / name if name == "feedback" else target_root) / (name + ".parquet")) != metadata[field]
        ):
            raise ValueError("Formal feedback/target identity differs")
    target_meta = json.loads((target_root / "metadata.json").read_text())
    if target_meta.get("target_mode") != plan["target_mode"] or target_meta["targets_sha256"] != plan["targets_sha256"]:
        raise ValueError("Official repaired target identity differs")
    if target_meta["feedback_sha256"] != digest(root / "feedback/feedback.parquet"):
        raise ValueError("Return targets used different feedback")
    return pq.read_table(root / "feedback/feedback.parquet"), pq.read_table(target_root / "targets.parquet")


def quality_metrics(labels, scores):
    labels, scores = np.asarray(labels, float), np.asarray(scores, float)
    if (
        labels.shape != scores.shape
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("Invalid validation quality predictions")
    negative, positive = labels == 0, labels == 1
    if not negative.any() or not positive.any():
        raise ValueError("Both held-out classes required")
    nr = float(np.mean(scores[negative] < 0.5))
    pr = float(np.mean(scores[positive] >= 0.5))
    p = np.clip(scores, 1e-7, 1 - 1e-7)
    return {
        "negative_recall": nr,
        "positive_recall": pr,
        "balanced_accuracy": (nr + pr) / 2,
        "balanced_bce": float(-0.5 * (np.log(1 - p[negative]).mean() + np.log(p[positive]).mean())),
    }


def value_metrics(train_targets, labels, scores):
    train_targets, labels, scores = (np.asarray(a, float) for a in (train_targets, labels, scores))
    if (
        not all(a.size and np.isfinite(a).all() for a in (train_targets, labels, scores))
        or labels.shape != scores.shape
    ):
        raise ValueError("Invalid validation Return predictions")
    return {
        "mae": float(np.abs(labels - scores).mean()),
        "rmse": float(np.sqrt(np.mean((labels - scores) ** 2))),
        "constant_median_mae": float(np.abs(labels - np.median(train_targets)).mean()),
        "constant_mean_rmse": float(np.sqrt(np.mean((labels - np.mean(train_targets)) ** 2))),
    }


def assess(plan, stage, checkpoint, predictions, inputs_root=None):
    if stage == "value" and plan["value_target_review"]["status"] == "blocked":
        return {
            "stage": stage,
            "accepted": False,
            "reason": plan["value_target_review"]["reason"],
            "formal_training_started": False,
        }
    checkpoint, predictions = Path(checkpoint), Path(predictions)
    config = json.loads((checkpoint / "config.json").read_text())
    score_meta = json.loads(predictions.with_suffix(".json").read_text())
    objective = "global-quality-bce" if stage == "quality" else "feedback-return-huber"
    if (
        config["source_manifest_sha256"] != plan["dataset_manifest_sha256"]
        or config.get("diagnostic_only", False)
        or config["objective"] != objective
        or config["seed"] != plan["split"]["seed"]
        or score_meta["objective"] != objective
        or score_meta["prediction_sha256"] != digest(predictions)
        or score_meta["checkpoint_sha256"] != digest(checkpoint / "checkpoint.msgpack")
    ):
        raise ValueError("Acceptance requires matching formal checkpoint and scores")
    state = json.loads((checkpoint / "sampling_state.json").read_text())
    budget = plan["head"][stage]["steps"]
    if (
        config.get("steps") != budget
        or state.get("step") != budget
        or config.get("batch_size") != plan["head"]["batch_size"]
        or config.get("learning_rate") != plan["head"]["learning_rate"]
        or config.get("backbone_sha256") != plan["backbone_sha256"]
        or config.get("norm_sha256") != plan["norm_sha256"]
    ):
        raise ValueError("Head checkpoint does not match the completed formal budget/assets")
    feedback, targets = _tables(inputs_root or plan["inputs_root"], plan, inputs_root)
    truth = feedback if stage == "quality" else targets
    if stage == "value" and config["targets_sha256"] != digest(target_path(plan, inputs_root) / "targets.parquet"):
        raise ValueError("Value checkpoint used different Return targets")
    if config["feedback_sha256"] != digest(Path(inputs_root or plan["inputs_root"]) / "feedback/feedback.parquet"):
        raise ValueError("Head checkpoint used different feedback")
    table = pq.read_table(predictions)

    def keys(table):
        return list(zip(table["episode_uid"].to_pylist(), table["source_frame_index"].to_pylist(), strict=True))

    expected, actual = keys(truth), keys(table)
    if len(set(actual)) != len(actual) or set(expected) != set(actual):
        raise ValueError("Scores must cover the release exactly")
    scores = dict(
        zip(actual, table["quality_score" if stage == "quality" else "expected_return"].to_pylist(), strict=True)
    )
    values = np.asarray([scores[k] for k in expected], float)
    if not np.isfinite(values).all():
        raise ValueError("All exported predictions must be finite")
    labels = np.asarray(truth["quality_label" if stage == "quality" else "return_target"], float)
    valid = np.isfinite(labels)
    val = np.asarray([uid_validation(u, seed=plan["split"]["seed"]) for u, _ in expected])
    validation_uids = set(np.asarray(truth["episode_uid"].to_pylist())[val])
    if validation_uids.intersection(config["train_uids"]):
        raise ValueError("Validation UID leaked into Head training")
    if stage == "quality":
        metrics = quality_metrics(labels[val & valid], values[val & valid])
        g = plan["acceptance"]["quality"]
        passed = (
            metrics["balanced_accuracy"] >= g["min_balanced_accuracy"]
            and metrics["negative_recall"] >= g["min_negative_recall"]
            and metrics["positive_recall"] >= g["min_positive_recall"]
            and metrics["balanced_bce"] < g["max_balanced_bce_exclusive"]
        )
    else:
        if config.get("bootstrap_refresh_steps") != plan["head"]["value"]["bootstrap_refresh_steps"]:
            raise ValueError("Value bootstrap refresh interval differs from plan")
        target_meta = json.loads((target_path(plan, inputs_root) / "metadata.json").read_text())
        if target_meta.get("target_mode") != "nstep_td" or config.get("target_mode") != "nstep_td":
            raise ValueError("Formal Value requires the repaired TD targets")
        td = read_td(targets, RewardConfig(**target_meta["reward_config"]))
        contexts = td_metrics(td, values, np.asarray(feedback["quality_label"], float), val)
        anchors = value_metrics(labels[~val & valid], labels[val & valid], values[val & valid])
        metrics = {"td_contexts": contexts, "mc_anchor_audit": anchors}
        passed = (
            all(m["mae"] < m["zero_value_baseline_mae"] for m in contexts.values())
            and anchors["mae"] < anchors["constant_median_mae"]
            and anchors["rmse"] < anchors["constant_mean_rmse"]
        )
    return {
        "stage": stage,
        "accepted": bool(passed),
        "validation_frames": int(np.sum(val & (td.valid if stage == "value" else valid))),
        "mc_audit_validation_frames": int(np.sum(val & valid)) if stage == "value" else None,
        "metrics": metrics,
        "checkpoint_sha256": score_meta["checkpoint_sha256"],
        "formal_training_started": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--inputs-root")
    parser.add_argument("--assess", choices=["quality", "value"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--predictions")
    args = parser.parse_args()
    plan = validate_plan(args.plan)
    if args.assess:
        if not args.checkpoint or not args.predictions:
            parser.error("--assess requires --checkpoint and --predictions")
        result = assess(plan, args.assess, args.checkpoint, args.predictions, args.inputs_root)
    elif args.check_inputs:
        result = check_inputs(plan, args.inputs_root)
    else:
        result = {
            "plan_valid": True,
            "auto_start": False,
            "policy_template_ready": False,
            "formal_training_started": False,
        }
    print(json.dumps(result, indent=2))
    if result.get("accepted") is False or result.get("head_inputs_verified") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
