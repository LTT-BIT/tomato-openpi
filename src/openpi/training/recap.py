"""Read-only V1 feedback adapter and scalar RECAP target definitions.

The published local01 arrays remain untouched. One UID/frame contributes at most
one global quality target, regardless of how many source slots carry that label.
"""

from dataclasses import asdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

V1_SCHEMA = "local01-evidence-v1"
LABELS = "samples/local01_labels.parquet"
CANDIDATES = "samples/local01_candidates.parquet"
VALUE_INDEX = "value/episode_value_index.parquet"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def published_tree(root):
    root = Path(root).resolve()
    source = json.loads((root / "meta/info.json").read_text()).get("source_root")
    return Path(source).resolve().parent if source else root.parent.parent


def verify_v1(root):
    """Verify the published completion proof and every indexed payload, read-only."""
    root = Path(root).resolve(strict=True)
    manifest = root / "manifest.json"
    proof = json.loads((root / "_SUCCESS").read_text())
    if proof.get("manifest_sha256") != digest(manifest):
        raise ValueError("V1 completion proof does not match manifest")
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("schema") != V1_SCHEMA:
        raise ValueError("Expected frozen local01-evidence-v1")
    seen = set()
    for item in json.loads(manifest.read_text())["files"]:
        path = root / item["path"]
        linked_video = info.get("local_recap_format") == "local-recap-lerobot-v1" and "target" in item
        if Path(item["path"]).is_absolute() or ".." in Path(item["path"]).parts:
            raise ValueError("Unsafe Local RECAP path")
        if item["path"] in seen or not path.absolute().is_relative_to(root):
            raise ValueError("Unsafe or duplicate V1 manifest entry")
        seen.add(item["path"])
        if linked_video:
            if not path.is_symlink() or str(path.resolve()) != item["target"] or not item["path"].startswith("videos/"):
                raise ValueError("Invalid Local RECAP video link")
            source_manifest = Path(item["source_manifest"])
            if digest(source_manifest) != item["source_manifest_sha256"] or path.stat().st_size != item["size"]:
                raise ValueError("Linked source publication changed")
            entries = {
                name: sha for sha, name in (line.split("  ", 1) for line in source_manifest.read_text().splitlines())
            }
            if entries.get(item["source_relative"]) != item["sha256"]:
                raise ValueError("Linked video identity changed")
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Unsafe Local RECAP payload")
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"V1 payload changed: {item['path']}")
    if not {LABELS, CANDIDATES, VALUE_INDEX, "meta/info.json", "meta/protocol.json"} <= seen:
        raise ValueError("V1 manifest is incomplete")
    return proof["manifest_sha256"]


def global_feedback(conditions, known):
    """Collapse existing slots to one label; Unknown/conflicts have zero loss mask.

    No vote counting: repeated source labels do not increase sample weight.
    Unknown is NaN internally, Arrow null on disk, never negative class zero.
    """
    condition = np.asarray(conditions, dtype=np.float64)
    known = np.asarray(known)
    if condition.ndim != 2 or condition.shape != known.shape or known.dtype != np.bool_:
        raise ValueError("Expected matching condition and boolean known matrices")
    if np.any(known != np.isfinite(condition)) or np.any(known & ~np.isin(condition, [0, 1])):
        raise ValueError("Known labels must be 0/1; Unknown must be null")
    negative = np.any(known & (condition == 0), axis=1)
    positive = np.any(known & (condition == 1), axis=1)
    conflict = negative & positive
    valid = (negative | positive) & ~conflict
    labels = np.where(valid, positive.astype(np.float32), np.nan).astype(np.float32)
    return labels, valid, conflict


def read_feedback(root):
    """Return one row per recorded frame and a small requested label inventory."""
    root = Path(root)
    fingerprint = verify_v1(root)
    local = json.loads((root / "meta/info.json").read_text()).get("local_recap_format")
    if local == "local-recap-lerobot-v1":
        from openpi.training.recap_dataset import scalar_feedback

        output = scalar_feedback(root)
        labels = np.asarray(output["quality_label"], dtype=float)
        known = np.asarray(output["quality_known"], bool)
        conflict = np.asarray(output["quality_conflict"], bool)
        table = output
    else:
        table = pq.read_table(root / LABELS)
        labels, known, conflict = global_feedback(
            table["local01_condition"].to_pylist(), np.asarray(table["local01_known"].to_pylist(), dtype=bool)
        )
        output = table.select(["episode_uid", "source_frame_index", "source_timestamp"])
        output = output.append_column("quality_label", pa.array(labels, mask=~known, type=pa.float32()))
        output = output.append_column("quality_known", pa.array(known))
        output = output.append_column("quality_conflict", pa.array(conflict))
    keys = list(zip(output["episode_uid"].to_pylist(), output["source_frame_index"].to_pylist(), strict=True))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate UID/frame in feedback")
    report = {
        "schema": "recap-global-feedback-v1",
        "source_manifest_sha256": fingerprint,
        "source_file": str(root / ("data" if local else LABELS)),
        "published_root": str(published_tree(root)),
        "total_frames": len(table),
        "negative_frames": int(np.sum(labels == 0)),
        "positive_frames": int(np.sum(labels == 1)),
        "valid_frames": int(known.sum()),
        "unknown_frames": int(np.sum(~known & ~conflict)),
        "conflicting_frames": int(conflict.sum()),
        "semantics": {"0": "policy pre-takeover weak negative", "1": "human corrective weak positive"},
        "unknown": "null label, quality_known=false, no quality loss; never class 0",
        "aggregation": "one label per UID/frame; agreeing known slots collapse; conflicts masked",
    }
    return output, report


def prepare_feedback(root, output):
    """Write a NEW training artifact, never inside any published dataset tree."""
    root, output = Path(root).resolve(strict=True), Path(output).absolute()
    # V1 is normally dagger/local01/version; reject siblings under dagger too.
    published = published_tree(root)
    if output.exists() or output.resolve().is_relative_to(published):
        raise ValueError("Training output must be new and outside the published dataset tree")
    table, report = read_feedback(root)
    refs = pq.read_table(root / VALUE_INDEX)
    for col in ("episode_uid", "source_frame_index", "source_timestamp"):
        if not table[col].equals(refs[col]):
            raise ValueError(f"Value-index alignment differs: {col}")
    # Keep observation/state/language references; never expose labels, event IDs,
    # ownership or action references as Value Model input features.
    for col in ("observation_reference", "state_reference", "task_prompt", "coarse_stage"):
        table = table.append_column(col, refs[col])
    output.mkdir(parents=True)
    pq.write_table(table, output / "feedback.parquet", compression="zstd")
    report["feedback_sha256"] = digest(output / "feedback.parquet")
    (output / "metadata.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


@dataclass(frozen=True)
class RewardConfig:
    """Task adaptation: sparse operator feedback, one shared scalar objective.

    All rewards and V use the same units. Unknown contributes no observed local
    feedback event; this is NOT a claim of neutral quality and not a BCE target.
    Defaults integrate signed feedback per cleaned second, without time penalty
    or episode-success bonus. They do not reproduce the paper's time-only reward.
    """

    fps: int = 30
    feedback_per_second: float = 1.0
    time_cost_per_second: float = 0.0
    success_bonus: float = 0.0
    failure_penalty: float = 1.0
    discount_per_second: float = 0.95
    lookahead_steps: int = 50

    def __post_init__(self):
        if type(self.fps) is not int or self.fps <= 0:
            raise ValueError("fps must be a positive integer")
        if type(self.lookahead_steps) is not int or self.lookahead_steps <= 0:
            raise ValueError("lookahead_steps must be a positive integer")
        if any(not np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Reward parameters must be finite")
        if not 0 < self.discount_per_second <= 1:
            raise ValueError("discount_per_second must be in (0,1]")
        if min(self.feedback_per_second, self.time_cost_per_second, self.failure_penalty) < 0:
            raise ValueError("Feedback, time and failure weights must be nonnegative")

    @property
    def gamma(self):
        return self.discount_per_second ** (1 / self.fps)


def rewards(labels, known, eligible, terminal_outcome, config):
    """Per-step sparse reward; terminal_outcome is 0=none, 1=success, 2=failure.

    Eligibility (including existing F04 exclusion) is supplied independently of
    quality_known: unknown feedback must not turn into invalid state observation.
    Terminal outcomes must be explicitly established by the training adapter.
    """
    labels = np.asarray(labels, dtype=float)
    known, eligible = np.asarray(known, bool), np.asarray(eligible, bool)
    outcome = np.asarray(terminal_outcome)
    if labels.ndim != 1 or not labels.shape == known.shape == eligible.shape == outcome.shape:
        raise ValueError("Reward columns must be aligned 1D arrays")
    if np.any(known & ~np.isin(labels, [0, 1])) or np.any(~np.isin(outcome, [0, 1, 2])):
        raise ValueError("Invalid label or terminal outcome")
    feedback = np.where(known, 2 * np.nan_to_num(labels) - 1, 0)
    result = (config.feedback_per_second * feedback - config.time_cost_per_second) / config.fps
    result += np.where(outcome == 1, config.success_bonus, 0)
    result -= np.where(outcome == 2, config.failure_penalty, 0)
    return np.where(eligible, result, np.nan)


def _trajectory_inputs(uid, reward, terminal, break_after):
    uid, reward = np.asarray(uid), np.asarray(reward, dtype=float)
    terminal, break_after = np.asarray(terminal, bool), np.asarray(break_after, bool)
    if reward.ndim != 1 or not uid.shape == reward.shape == terminal.shape == break_after.shape:
        raise ValueError("Trajectory columns must be aligned 1D arrays")
    # Each UID must occupy one contiguous, chronological segment.
    groups = uid[np.r_[True, uid[1:] != uid[:-1]]] if len(uid) else uid
    if len(set(groups.tolist())) != len(groups):
        raise ValueError("UID segments must be contiguous and ordered")
    for i in np.flatnonzero(terminal):
        if i + 1 < len(uid) and uid[i] == uid[i + 1]:
            raise ValueError("Terminal is only valid at the end of a source episode")
    return uid, reward, terminal, break_after


def monte_carlo_returns(uid, reward, terminal, break_after, gamma):
    """Discounted returns only when a valid path reaches a confirmed terminal.

    UID/file boundaries, unknown endings, exclusions and unexplained gaps cannot
    silently become terminal. Invalid targets are NaN, never fabricated zero.
    """
    if not np.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("gamma must be in (0,1]")
    uid, reward, terminal, breaks = _trajectory_inputs(uid, reward, terminal, break_after)
    target = np.full(len(reward), np.nan)
    for i in range(len(reward) - 1, -1, -1):
        if not np.isfinite(reward[i]):
            continue
        if terminal[i]:
            target[i] = reward[i]
        elif i + 1 < len(reward) and uid[i] == uid[i + 1] and not breaks[i]:
            target[i] = reward[i] + gamma * target[i + 1]
    return target


def n_step_advantage(uid, reward, value, terminal, break_after, *, gamma, steps):
    """R_n + gamma**n V_next - V_now, with explicit ending/gap semantics."""
    if type(steps) is not int or steps <= 0 or not np.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("Invalid advantage horizon or gamma")
    uid, reward, terminal, breaks = _trajectory_inputs(uid, reward, terminal, break_after)
    value = np.asarray(value, dtype=float)
    if value.shape != reward.shape:
        raise ValueError("Predicted scalar values must align with trajectory")
    out = np.full(len(reward), np.nan)
    for i in range(len(reward)):
        if not np.isfinite(value[i]):
            continue
        total, discount = 0.0, 1.0
        for j in range(i, min(i + steps, len(reward))):
            if uid[j] != uid[i] or not np.isfinite(reward[j]):
                break
            total += discount * reward[j]
            if terminal[j]:
                out[i] = total - value[i]
                break
            discount *= gamma
            if breaks[j] or j + 1 == len(reward) or uid[j + 1] != uid[i]:
                break
            if j + 1 == i + steps:
                if np.isfinite(value[j + 1]):
                    out[i] = total + discount * value[j + 1] - value[i]
                break
    return out


def prepare_targets(v1, feedback_root, output, *, config, terminal_mode, gap_mode, target_mode="terminal_mc"):
    """New reward/return artifact; published V1/full/RECAP remain read-only.

    Ending and cleaned-time gap conventions must be selected explicitly.
    Existing RECAP value_mask controls eligibility independently of local labels.
    """
    v1, feedback_root, output = Path(v1).resolve(strict=True), Path(feedback_root), Path(output).absolute()
    if output.exists() or output.resolve().is_relative_to(published_tree(v1)):
        raise ValueError("Targets must be new and outside the published dataset tree")
    if terminal_mode not in ("published", "reviewed-success-last-retained") or gap_mode not in ("cut", "compressed"):
        raise ValueError("Explicit terminal_mode and gap_mode required")
    if target_mode not in ("terminal_mc", "nstep_td"):
        raise ValueError("Explicit supported target mode required")
    if target_mode == "nstep_td" and gap_mode != "cut":
        raise ValueError("TD targets require real gaps to remain cut")
    fingerprint = verify_v1(v1)
    if json.loads((v1 / "meta/info.json").read_text())["fps"] != config.fps:
        raise ValueError("Reward fps must match the published data")
    metadata = json.loads((feedback_root / "metadata.json").read_text())
    if metadata["source_manifest_sha256"] != fingerprint or metadata["feedback_sha256"] != digest(
        feedback_root / "feedback.parquet"
    ):
        raise ValueError("Feedback identity differs from V1")
    feedback = pq.read_table(feedback_root / "feedback.parquet")
    index = pq.read_table(v1 / VALUE_INDEX)
    for col in ("episode_uid", "source_frame_index", "source_timestamp"):
        if not feedback[col].equals(index[col]):
            raise ValueError("Feedback/value index identity mismatch")
    uids = np.asarray(index["episode_uid"].to_pylist())
    frames = index["source_frame_index"].to_numpy()
    stamps = index["source_timestamp"].to_numpy()
    eligible = np.zeros(len(index), dtype=bool)
    lineage = json.loads((v1 / "lineage/source_mapping.json").read_text())["episodes"]
    source_base = Path(json.loads((v1 / "meta/info.json").read_text())["source_root"])
    for uid in dict.fromkeys(uids):
        ids = np.flatnonzero(uids == uid)
        source = lineage[uid]
        pair = source_base.parent / "RECAP" / Path(source["dataset"]).relative_to(source_base)
        relative = source["parquet"]
        hashes = dict(line.split("  ", 1)[::-1] for line in (pair / "checksums.sha256").read_text().splitlines())
        payload = pair / relative
        if payload.is_symlink() or not payload.resolve().is_relative_to(pair.resolve()):
            raise ValueError("Unsafe source numeric reference")
        if hashes.get(relative) != digest(payload):
            raise ValueError("Paired RECAP numeric SHA mismatch")
        table = pq.read_table(payload, columns=["source_timestamp_ns", "recap.value_mask"])
        if (
            not np.array_equal(frames[ids], np.arange(len(ids)))
            or len(ids) != len(table)
            or not np.array_equal(stamps[ids], table["source_timestamp_ns"].to_numpy())
        ):
            raise ValueError("RECAP/V1 trajectory alignment mismatch")
        eligible[ids] = table["recap.value_mask"].to_numpy()
    label = np.array(feedback["quality_label"].to_pylist(), dtype=float)
    known = feedback["quality_known"].to_numpy()
    terminal = np.zeros(len(index), bool)
    outcomes = np.zeros(len(index), np.int8)
    endings = {e["episode_uid"]: e["ending"] for e in json.loads((v1 / "value/episodes.json").read_text())}
    for uid in dict.fromkeys(uids):
        last = np.flatnonzero(uids == uid)[-1]
        ending = endings[uid]
        confirmed = ending.get("is_terminal") is True and ending.get("is_truncated") is False
        if terminal_mode == "reviewed-success-last-retained":
            confirmed = ending["episode_outcome"] == "success"
        if confirmed:
            terminal[last] = True
            outcomes[last] = {"success": 1, "failure": 2}.get(ending["episode_outcome"], 0)
            if outcomes[last] == 0:
                terminal[last] = False
    breaks = index["source_time_gap_after"].to_numpy() if gap_mode == "cut" else np.zeros(len(index), bool)
    reward = rewards(label, known, eligible, outcomes, config)
    target = monte_carlo_returns(uids, reward, terminal, breaks, config.gamma)
    table = feedback.select(["episode_uid", "source_frame_index", "source_timestamp"])
    for name, values in (("reward", reward), ("return_target", target)):
        table = table.append_column(name, pa.array(values, mask=~np.isfinite(values)))
    for name, values in (
        ("reward_valid", eligible),
        ("return_valid", np.isfinite(target)),
        ("terminal", terminal),
        ("break_after", breaks),
        ("quality_known", known),
    ):
        table = table.append_column(name, pa.array(values))
    td_report = None
    if target_mode == "nstep_td":
        from openpi.training.recap_td import plan_td

        td = plan_td(uids, reward, terminal, breaks, gamma=config.gamma, steps=config.lookahead_steps)
        for name, values in (
            ("td_reward_return", td.reward_return),
            ("td_bootstrap_index", td.bootstrap_index),
            ("td_bootstrap_discount", td.bootstrap_discount),
            ("td_horizon", td.horizon),
            ("td_valid", td.valid),
        ):
            table = table.append_column(name, pa.array(values, mask=~np.isfinite(values)))
        td_report = {
            "valid": int(td.valid.sum()),
            "bootstrap": int(np.sum(td.valid & (td.bootstrap_index >= 0))),
            "negative_feedback": int(np.sum(td.valid & (label == 0))),
            "positive_feedback": int(np.sum(td.valid & (label == 1))),
            "eligible_negative": int(np.sum(eligible & (label == 0))),
            "eligible_positive": int(np.sum(eligible & (label == 1))),
            "nonzero_reward_return": int(np.sum(td.valid & (td.reward_return != 0))),
            "nonzero_recordings": len(set(uids[td.valid & (td.reward_return != 0)].tolist())),
            "boundary_without_observed_transition": int(np.sum(eligible & ~td.valid)),
        }
    output.mkdir(parents=True)
    pq.write_table(table, output / "targets.parquet", compression="zstd")
    report = {
        "schema": "recap-scalar-targets-v2" if target_mode == "nstep_td" else "recap-scalar-targets-v1",
        "target_mode": target_mode,
        "td_coverage": td_report,
        "source_manifest_sha256": fingerprint,
        "published_root": str(published_tree(v1)),
        "feedback_sha256": metadata["feedback_sha256"],
        "reward_config": asdict(config),
        "terminal_mode": terminal_mode,
        "gap_mode": gap_mode,
        "time_basis": "cleaned-30hz",
        "unknown_feedback": "no observed reward event; not a negative quality target",
        "targets_sha256": digest(output / "targets.parquet"),
    }
    (output / "metadata.json").write_text(json.dumps(report, indent=2))
    return report


def export_advantage(target_root, prediction_path, output):
    """Compute genuine scalar advantage only from a return-trained head."""
    target_root, prediction_path, output = Path(target_root), Path(prediction_path), Path(output)
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((target_root / "metadata.json").read_text())
    prediction_meta = json.loads(prediction_path.with_suffix(".json").read_text())
    if "published_root" in metadata and output.resolve().is_relative_to(Path(metadata["published_root"]).resolve()):
        raise ValueError("Advantage output must be outside published datasets")
    if (
        metadata["schema"] not in ("recap-scalar-targets-v1", "recap-scalar-targets-v2")
        or digest(target_root / "targets.parquet") != metadata["targets_sha256"]
        or prediction_meta.get("objective") != "feedback-return-huber"
        or prediction_meta.get("targets_sha256") != metadata["targets_sha256"]
        or prediction_meta.get("prediction_sha256") != digest(prediction_path)
    ):
        raise ValueError("Advantage requires matching return-trained predictions and targets")
    targets = pq.read_table(target_root / "targets.parquet")
    predicted = pq.read_table(prediction_path)
    mapping = {
        (u, f): v
        for u, f, v in zip(
            predicted["episode_uid"].to_pylist(),
            predicted["source_frame_index"].to_pylist(),
            predicted["expected_return"].to_pylist(),
            strict=True,
        )
    }
    if len(mapping) != len(predicted):
        raise ValueError("Duplicate value prediction identities")
    keys = list(zip(targets["episode_uid"].to_pylist(), targets["source_frame_index"].to_pylist(), strict=True))
    if set(mapping) != set(keys):
        raise ValueError("Advantage needs complete UID/frame-aligned predictions")
    value = np.array([mapping[k] for k in keys], dtype=float)
    config = RewardConfig(**metadata["reward_config"])
    if metadata.get("target_mode") == "nstep_td":
        if prediction_meta.get("target_mode") != "nstep_td":
            raise ValueError("TD Advantage requires a TD-trained Value checkpoint")
        from openpi.training.recap_td import read_td
        from openpi.training.recap_td import targets_from_values

        td = read_td(targets, config)
        result = targets_from_values(td, value) - value
    else:
        result = n_step_advantage(
            np.array([k[0] for k in keys]),
            np.array(targets["reward"].to_pylist(), dtype=float),
            value,
            targets["terminal"].to_numpy(),
            targets["break_after"].to_numpy(),
            gamma=config.gamma,
            steps=config.lookahead_steps,
        )
    valid = np.isfinite(result)
    table = targets.select(["episode_uid", "source_frame_index", "source_timestamp"])
    table = table.append_column("advantage", pa.array(result, mask=~valid))
    table = table.append_column("advantage_valid", pa.array(valid))
    table = table.append_column("improvement_condition", pa.array((result > 0).astype(np.int8), mask=~valid))
    output.mkdir(parents=True)
    pq.write_table(table, output / "advantage.parquet", compression="zstd")
    report = {
        "schema": "recap-scalar-advantage-v1",
        "target_mode": metadata.get("target_mode", "terminal_mc"),
        "source_manifest_sha256": metadata["source_manifest_sha256"],
        "targets_sha256": metadata["targets_sha256"],
        "checkpoint_sha256": prediction_meta["checkpoint_sha256"],
        "diagnostic_only": prediction_meta.get("diagnostic_only", False),
        "threshold": 0,
        "advantage_sha256": digest(output / "advantage.parquet"),
    }
    (output / "metadata.json").write_text(json.dumps(report, indent=2))
    return report
