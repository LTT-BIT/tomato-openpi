"""RECAP v2: retained-time costs, one scalar value, and whole-frame conditions."""

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from openpi.training.recap import digest
from openpi.training.recap import published_tree
from openpi.training.recap_td import plan_td
from openpi.training.recap_td import targets_from_values


def advantage_prompt(stage, condition):
    if not isinstance(stage, str) or not stage.strip() or "Advantage:" in stage:
        raise ValueError("Expected original nonempty stage instruction")
    if condition is None:
        return stage
    if condition not in (0, 1):
        raise ValueError("Binary Advantage condition required")
    return stage.rstrip() + " Advantage: " + ("positive." if condition else "negative.")


def stage_instructions(stages, config):
    """Preserve raw stage, fill only the authorized state-machine gaps, never task text."""
    stages = list(stages)
    valid = [i for i, stage in enumerate(stages) if stage is not None and stage != ""]
    if not valid:
        raise ValueError("Episode has no recorded stage; manual review required")
    filled = np.array([stage is None or stage == "" for stage in stages])
    limits = config["stage_fill"]
    if filled.sum() > limits["max_frames_per_episode"] or filled.mean() > limits["max_fraction_per_episode"]:
        raise ValueError("Concentrated missing stages; pause for manual review")
    resolved = list(stages)
    position = np.full(len(stages), "recorded", object)
    for i in np.flatnonzero(filled):
        before = [j for j in valid if j < i]
        after = [j for j in valid if j > i]
        if not before:
            resolved[i] = stages[valid[0]]
            position[i] = "beginning"
        else:
            if after and stages[before[-1]] != stages[after[0]] and limits["pause_between_distinct_stages"]:
                raise ValueError("Missing stage between distinct phases; pause for manual review")
            resolved[i] = stages[before[-1]]
            position[i] = "middle" if after else "end"
    mapping = config["dagger_stage_prompt_map"]
    unknown = set(resolved) - set(mapping)
    if unknown:
        raise ValueError(f"Unmapped recorded stages: {unknown}")
    return [mapping[stage] for stage in resolved], filled, position.tolist(), resolved


def recorded_stage_index(root):
    """Local numeric parquet omitted stages; use its read-only per-frame value index."""
    path = Path(root) / "value/episode_value_index.parquet"
    table = pq.read_table(path, columns=["episode_uid", "source_frame_index", "source_timestamp", "recorded_stage"])
    result = {}
    for row in table.to_pylist():
        key = (row["episode_uid"], row["source_frame_index"])
        if key in result:
            raise ValueError("Duplicate recorded-stage frame")
        result[key] = (row["source_timestamp"], row["recorded_stage"])
    return result


def value_neighborhood(stamps, policy, human, events, seconds):
    near = np.asarray(human, bool).copy()
    stamps = np.asarray(stamps, np.int64)
    for event in events:
        start = event["human_start_ns"]
        near |= np.asarray(policy, bool) & (stamps >= start - int(seconds * 1e9)) & (stamps < start)
    return near


def monte_carlo_returns(uids, rewards):
    """Undiscounted retained-frame return to true episode end; no bootstrap."""
    uids, rewards = np.asarray(uids), np.asarray(rewards, np.float64)
    out = np.empty_like(rewards)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        if i == len(rewards) - 1 or uids[i] != uids[i + 1]:
            running = 0.0
        running += rewards[i]
        out[i] = running
    return out


def cost_targets(stamps, policy, events, config):
    """Retained frames are continuous; request time is ONLY used to place cost."""
    stamps = np.asarray(stamps, np.int64)
    policy = np.asarray(policy, bool)
    if stamps.ndim != 1 or policy.shape != stamps.shape or np.any(np.diff(stamps) <= 0):
        raise ValueError("Strictly ordered retained source clock required")
    reward = np.full(len(stamps), -config["step_cost"], float)
    cost_count = np.zeros(len(stamps), np.int32)
    missing = []
    for event in events:
        candidates = np.flatnonzero(policy & (stamps < event["human_start_ns"]))
        if not len(candidates):
            missing.append(event["event_key"])
            continue
        i = int(candidates[-1])
        reward[i] -= config["takeover_cost"]
        cost_count[i] += 1
    if len(reward) and cost_count[-1]:
        raise ValueError("Takeover cost would be erased by the success terminal; inspect event coverage")
    if len(reward):
        reward[-1] = config["success_terminal_reward"]
    return reward / config["task_max_steps"], cost_count, missing


def conditions(table, values, config):
    """Forced demo/human/retry overrides; rank only remaining DAgger policy rows."""
    uid = np.asarray(table["episode_uid"].to_pylist())
    values = np.asarray(values, float)
    if values.shape != (len(table),) or not np.isfinite(values).all():
        raise ValueError("Complete finite Value predictions required")
    from openpi.training.recap import RewardConfig
    from openpi.training.recap_td import read_td

    cfg = RewardConfig(
        fps=config["fps"], discount_per_second=config["discount_per_second"], lookahead_steps=config["n_steps"]
    )
    td = read_td(table, cfg)
    raw = targets_from_values(td, values) - values
    role = np.asarray(table["role"])
    human = np.asarray(table["is_human"], bool)
    forced = np.asarray(table["retry_roll_negative"], bool)
    indicator = np.full(len(table), None, object)
    source = np.full(len(table), "unconditioned", object)
    demo = role == "demo"
    indicator[demo] = 1
    source[demo] = "demo_forced"
    h = ~demo & human
    indicator[h] = 1
    source[h] = "human_forced"
    negative = ~demo & ~human & forced
    indicator[negative] = 0
    source[negative] = "retry_roll_forced"
    early_mode = config.get("early_pre_window", "advantage")
    if early_mode not in ("advantage", "unconditioned"):
        raise ValueError("early_pre_window must be advantage or unconditioned")
    early = np.asarray(table["early_pre_window"], bool)
    candidate_mask = (
        ~demo & ~human & ~forced & np.asarray(table["is_policy"], bool) & np.asarray(table["action_valid"], bool)
    )
    if early_mode == "unconditioned":
        candidate_mask &= ~early
    filled = np.asarray(table["stage_filled"], bool)
    candidate_mask &= ~filled
    candidates = np.flatnonzero(candidate_mask)
    indicator[candidates] = 0
    source[candidates] = "advantage_percentile"
    if not np.isfinite(raw).all():
        raise ValueError("Unresolved Advantage; no condition publication")
    # Stable rank handles ties without accidentally making every tied row positive.
    frames = np.asarray(table["source_frame_index"])
    order = np.lexsort((frames[candidates], uid[candidates], -raw[candidates]))
    k = math.ceil(len(candidates) * config["positive_fraction"])
    indicator[candidates[order[:k]]] = 1
    indicator[filled] = None
    source[filled] = "unconditioned"
    return raw, indicator, source


def build_inputs(config, output):
    """Numeric derivatives only; no feature extraction or value optimization."""
    from openpi.training.dagger_bc import canonical_vectors
    from openpi.training.dagger_bc import stage_prompts

    root = Path(config["local_root"])
    output = Path(output).absolute()
    if output.exists() or output.resolve().is_relative_to(published_tree(root)):
        raise ValueError("New training version directory required")
    frozen = json.loads(Path(config["demo_manifest"]).read_text())
    protected = [Path(config["checkpoint"]), *[Path(s["root"]) for s in frozen["sources"]]]
    if any(output.resolve().is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Experience output must stay outside all source data/checkpoints")
    if not config["all_success"] or config["discount_per_second"] != 1.0:
        raise ValueError("This release requires successful episodes and gamma=1")
    lineage = json.loads((root / "lineage/source_mapping.json").read_text())["episodes"]
    events = pq.read_table(root / "events/intervention_index.parquet").to_pylist()
    stage_index = recorded_stage_index(root)
    event_lookup = {(e["episode_uid"], e["intervention_id"]): e for e in events}
    episodes = []
    tables = []
    missing_costs = []
    global_index = 0
    demo_sources = [s for s in frozen["sources"] if s["role"] == "demo"]
    sources = [("demo", Path(s["root"])) for s in demo_sources] + [("dagger", root)]
    for role, r in sources:
        info = json.loads((r / "meta/info.json").read_text())
        if info["fps"] != config["fps"]:
            raise ValueError("No training-side resampling")
        tasks = {t["task_index"]: t["task"] for t in map(json.loads, (r / "meta/tasks.jsonl").read_text().splitlines())}
        for ep in map(json.loads, (r / "meta/episodes.jsonl").read_text().splitlines()):
            i = ep["episode_index"]
            p = r / info["data_path"].format(episode_chunk=i // info.get("chunks_size", 1000), episode_index=i)
            table = pq.read_table(p)
            n = len(table)
            data = table.to_pydict()
            uid = (
                ep.get("source_episode_uid")
                if role == "dagger"
                else "demo:" + digest(r / "meta/info.json")[:16] + f":{i}"
            )
            canonical_vectors(info, np.asarray(data["observation.state"]), np.asarray(data["action"]))
            if role == "demo":
                try:
                    prompts = stage_prompts(r, i, n, tasks, data["task_index"], "demo").tolist()
                except ValueError as e:
                    raise ValueError(f"Missing reviewed demo stages {r}:{i}; no inferred labels") from e
                raw_stages = [None] * n
                resolved_stages = [None] * n
                filled = np.zeros(n, bool)
                fill_position = ["recorded"] * n
                mask = np.ones((n, 58), bool)
                horizon = np.minimum(np.arange(n, 0, -1), config["action_horizon"])[:, None] * np.ones((1, 4), int)
                human = np.zeros(n, bool)
                policy = np.ones(n, bool)
                ids = np.full(n, -1)
                retry = np.zeros(n, bool)
                early = np.zeros(n, bool)
                local = [None] * n
                known = [None] * n
                episode_events = []
            else:
                raw_stages = []
                for frame, stamp in enumerate(data["source_timestamp_ns"]):
                    recorded_stamp, stage = stage_index[(uid, frame)]
                    if recorded_stamp != stamp:
                        raise ValueError("Recorded-stage/source clock mismatch")
                    raw_stages.append(stage)
                prompts, filled, fill_position, resolved_stages = stage_instructions(raw_stages, config)
                mask = np.asarray(data["source_recap.action_mask"], bool)
                horizon = np.asarray(data["source_recap.max_horizon"], int)
                full = lineage[uid]
                original = pq.read_table(
                    Path(full["dataset"]) / full["parquet"], columns=["recap.action_mask", "recap.max_horizon"]
                )
                if not np.array_equal(
                    mask, np.asarray(original["recap.action_mask"].to_pylist())
                ) or not np.array_equal(horizon, np.asarray(original["recap.max_horizon"].to_pylist())):
                    raise ValueError(f"Full action supervision mismatch: {uid}")
                owners = np.asarray(data["dagger.ownership"])
                human = np.any(owners == config["human_owner_code"], axis=1)
                policy = (np.asarray(data["dagger.control_state"]) == config["policy_control_state"]) & ~human
                ids = (
                    np.asarray(data["dagger.intervention_id"], int)
                    if "dagger.intervention_id" in data
                    else np.full(n, -1)
                )
                episode_events = [e for e in events if e["episode_uid"] == uid]
                if "dagger.intervention_id" not in data:
                    for e in episode_events:
                        ids[
                            (np.asarray(data["source_timestamp_ns"]) >= e["human_start_ns"])
                            & (np.asarray(data["source_timestamp_ns"]) < e["event_bound_ns"])
                        ] = e["intervention_id"]
                for ident in set(ids[ids > 0]):
                    if (uid, int(ident)) not in event_lookup:
                        raise ValueError("Active intervention_id has no event")
                local = data["recap.local01_condition"]
                known = data["recap.local01_known"]
                part_ids = np.asarray(data["recap.intervention_id_by_part"])
                retry = np.zeros(n, bool)
                early = np.zeros(n, bool)
                for part in range(part_ids.shape[1]):
                    for ident in set(part_ids[:, part]):
                        e = event_lookup.get((uid, int(ident)))
                        if e and e["reason"] in (*config["forced_negative_reasons"], "F01_early"):
                            window = (
                                (part_ids[:, part] == ident)
                                & (np.asarray(local)[:, part] == 0)
                                & np.asarray(known)[:, part]
                            )
                            if e["reason"] == "F01_early":
                                early |= window
                            else:
                                retry |= window
                retry &= policy
                early &= policy
            reward, cost_count, missing = cost_targets(data["source_timestamp_ns"], policy, episode_events, config)
            missing_costs.extend(missing)
            eligible = np.any(mask & (np.repeat(horizon, config["part_dimensions"], axis=1) > 0), axis=1)
            tables.append(
                pa.table(
                    {
                        "episode_uid": [uid] * n,
                        "episode_index": [global_index] * n,
                        "source_frame_index": np.arange(n, dtype=np.int64),
                        "source_timestamp_ns": data["source_timestamp_ns"],
                        "role": [role] * n,
                        "stage_prompt": prompts,
                        "recorded_stage": raw_stages,
                        "resolved_recorded_stage": resolved_stages,
                        "stage_filled": filled,
                        "stage_fill_position": fill_position,
                        "value_near_takeover": value_neighborhood(
                            data["source_timestamp_ns"],
                            policy,
                            human,
                            episode_events,
                            config["head"]["near_takeover_seconds"],
                        ),
                        "is_human": human,
                        "is_policy": policy,
                        "intervention_id": ids,
                        "retry_roll_negative": retry,
                        "early_pre_window": early,
                        "local01_condition": local,
                        "local01_known": known,
                        "reward": reward,
                        "takeover_count": cost_count,
                        "action_valid": eligible,
                    }
                )
            )
            episodes.append(
                {
                    "episode_uid": uid,
                    "episode_index": global_index,
                    "source_episode_index": i,
                    "root": str(r),
                    "role": role,
                    "frames": n,
                    "numeric_sha256": digest(p),
                    "info_sha256": digest(r / "meta/info.json"),
                    "data_path": str(p),
                }
            )
            global_index += 1
    frames = pa.concat_tables(tables, promote_options="permissive")
    if len(episodes) != config["expected_episodes"] or len(frames) != config["expected_frames"]:
        raise ValueError("Frozen 349-episode coverage differs")
    if len({e["episode_uid"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate source episode UID")
    demo_prompts = set(frames.filter(pc.equal(frames["role"], "demo"))["stage_prompt"].to_pylist())
    dagger_prompts = set(frames.filter(pc.equal(frames["role"], "dagger"))["stage_prompt"].to_pylist())
    if demo_prompts != dagger_prompts:
        raise ValueError("Mapped demo/DAgger prompt sets differ")
    if missing_costs:
        raise ValueError("Takeover cost could not be placed: " + json.dumps(missing_costs))
    uid = np.asarray(frames["episode_uid"])
    reward = np.asarray(frames["reward"])
    terminal = np.zeros(len(frames), bool)
    terminal[np.r_[uid[1:] != uid[:-1], True]] = True
    td = plan_td(uid, reward, terminal, np.zeros(len(frames), bool), gamma=1.0, steps=config["n_steps"])
    for name, values in [
        ("terminal", terminal),
        ("break_after", np.zeros(len(frames), bool)),
        ("td_reward_return", td.reward_return),
        ("td_bootstrap_index", td.bootstrap_index),
        ("td_bootstrap_discount", td.bootstrap_discount),
        ("td_horizon", td.horizon),
        ("td_valid", td.valid),
    ]:
        frames = frames.append_column(name, pa.array(values))
    mc = monte_carlo_returns(uid, reward)
    frames = frames.append_column("return_target", pa.array(mc))
    # Value predictions and conditions remain pending until actual inference.
    for name, kind in [
        ("predicted_value", pa.float64()),
        ("raw_advantage", pa.float64()),
        ("condition", pa.int8()),
        ("indicator_source", pa.string()),
    ]:
        frames = frames.append_column(name, pa.nulls(len(frames), type=kind))
    output.mkdir(parents=True)
    pq.write_table(frames, output / "frames.parquet", compression="zstd")
    meta = {
        "schema": "recap-experience-v2",
        "episodes": episodes,
        "config": config,
        "frames_sha256": digest(output / "frames.parquet"),
        "status": "value_predictions_pending",
        "missing_cost_events": missing_costs,
        "demo_manifest_sha256": digest(config["demo_manifest"]),
        "events_sha256": digest(root / "events/intervention_index.parquet"),
        "recorded_stage_index_sha256": digest(root / "value/episode_value_index.parquet"),
        "gpu_used": False,
        "formal_training_started": False,
    }
    (output / "manifest.json").write_text(json.dumps(meta, indent=2))
    (output / "_SUCCESS").write_text(digest(output / "manifest.json"))
    return meta


def publish_conditions(inputs, values_path, output, *, early_pre_window=None):
    root = Path(inputs)
    meta = json.loads((root / "manifest.json").read_text())
    output = Path(output)
    protected = [
        Path(meta["config"]["checkpoint"]),
        Path(meta["config"]["local_root"]),
        *[Path(e["root"]) for e in meta["episodes"]],
    ]
    if output.exists() or any(output.resolve().is_relative_to(p.resolve()) for p in protected):
        raise ValueError("New training version outside source data required")
    config = dict(meta["config"])
    if early_pre_window is not None:
        config["early_pre_window"] = early_pre_window
    if digest(root / "frames.parquet") != meta["frames_sha256"]:
        raise ValueError("Input frames changed")
    table = pq.read_table(root / "frames.parquet")
    proof_path = Path(values_path).with_suffix(".json")
    proof = json.loads(proof_path.read_text())
    if (
        proof.get("diagnostic_only") is not False
        or proof.get("objective") != "MC-gamma1-Huber"
        or len(proof.get("backbone_sha256", "")) != 64
        or proof.get("experience_manifest_sha256") != digest(root / "manifest.json")
        or proof.get("predictions_sha256") != digest(values_path)
    ):
        raise ValueError("Trained MC Value prediction provenance required")
    scores = pq.read_table(values_path)

    def keys(t):
        return list(zip(t["episode_uid"].to_pylist(), t["source_frame_index"].to_pylist(), strict=True))

    if keys(table) != keys(scores):
        raise ValueError("Value frame identities differ")
    from openpi.training.recap_crossfit import validate_oof

    validate_oof(table, scores, proof)
    values = np.asarray(scores["predicted_value"], float)
    raw, indicator, source = conditions(table, values, config)
    for name, array in [
        ("predicted_value", values),
        ("raw_advantage", raw),
        ("condition", indicator),
        ("indicator_source", source),
    ]:
        table = table.set_column(
            table.column_names.index(name),
            name,
            pa.array(
                array.tolist() if isinstance(array, np.ndarray) else array,
                type=pa.int8() if name == "condition" else None,
            ),
        )
    table = table.append_column("prediction_fold", scores["prediction_fold"])
    output.mkdir(parents=True)
    pq.write_table(table, output / "frames.parquet", compression="zstd")
    manifest = {
        **meta,
        "status": "conditions_ready",
        "config": config,
        "parent_manifest_sha256": digest(root / "manifest.json"),
        "values_sha256": digest(values_path),
        "value_split_seed": proof.get("seed", 0),
        "backbone_sha256": proof["backbone_sha256"],
        "prediction_method": proof["prediction_method"],
        "fold_plan": proof["fold_plan"],
        "frames_sha256": digest(output / "frames.parquet"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "_SUCCESS").write_text(digest(output / "manifest.json"))
    return manifest
