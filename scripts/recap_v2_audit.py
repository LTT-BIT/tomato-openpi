"""Read-only 349-episode metadata/mask audit. Outputs only in a new training directory."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from openpi.training.dagger_bc import canonical_vectors
from openpi.training.dagger_bc import stage_prompts


def audit(demo_manifest, local_root, output, experience=None):
    root, output = Path(local_root), Path(output)
    if output.exists() or output.resolve().is_relative_to(root.resolve().parent.parent):
        raise ValueError("New training output required")
    output.mkdir(parents=True)
    source = json.loads((root / "lineage/source_mapping.json").read_text())["episodes"]
    events = pq.read_table(root / "events/intervention_index.parquet").to_pylist()
    event_keys = {(e["episode_uid"], e["intervention_id"]) for e in events}
    from openpi.training.recap_experience import recorded_stage_index

    stage_index = recorded_stage_index(root)
    fill_rows = []
    rows = []
    unmatched = normal_ids = active_ids = 0
    max_length = 0
    full_count = local_count = 0
    for ep in map(json.loads, (root / "meta/episodes.jsonl").read_text().splitlines()):
        uid = ep["source_episode_uid"]
        i = ep["episode_index"]
        s = source[uid]
        local = pq.read_table(root / f"data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet")
        full = pq.read_table(Path(s["dataset"]) / s["parquet"])
        mask = np.asarray(local["source_recap.action_mask"].to_pylist(), bool)
        cap = np.asarray(local["source_recap.max_horizon"].to_pylist(), int)
        fm = np.asarray(full["recap.action_mask"].to_pylist(), bool)
        fc = np.asarray(full["recap.max_horizon"].to_pylist(), int)
        old = np.asarray(local["recap.action_mask"].to_pylist(), bool)
        count = int(np.any(mask & (np.repeat(cap, [7, 22, 7, 22], axis=1) > 0), axis=1).sum())
        expected = int(np.any(fm & (np.repeat(fc, [7, 22, 7, 22], axis=1) > 0), axis=1).sum())
        match = (
            np.array_equal(mask, fm)
            and np.array_equal(cap, fc)
            and local["source_timestamp_ns"].equals(full["source_timestamp_ns"])
        )
        raw = (
            local["dagger.intervention_id"].to_pylist()
            if "dagger.intervention_id" in local.column_names
            else [None] * len(local)
        )
        bad = 0
        for stamp, identifier in zip(local["source_timestamp_ns"].to_pylist(), raw, strict=True):
            if identifier is not None and identifier > 0:
                active_ids += 1
                bad += int((uid, identifier) not in event_keys)
            elif "dagger.intervention_id" not in local.column_names:
                matches = [
                    e
                    for e in events
                    if e["episode_uid"] == uid
                    and e["human_start_ns"] <= stamp <= (e["event_bound_ns"] or e["human_end_ns"] or stamp - 1)
                ]
                if not matches:
                    normal_ids += 1
            else:
                normal_ids += 1
        unmatched += bad
        raw_stages = [stage_index[(uid, f)][1] for f in range(len(local))]
        null = np.array([x is None or x == "" for x in raw_stages])
        valid = np.flatnonzero(~null)
        if not len(valid):
            raise ValueError("No valid recorded stage; review required")
        frame = np.arange(len(local))
        stamps = np.asarray(local["source_timestamp_ns"])
        near = np.zeros(len(local), bool)
        for event in events:
            if event["episode_uid"] != uid:
                continue
            for boundary in (event["human_start_ns"], event.get("human_end_ns")):
                if boundary is not None:
                    near |= np.abs(stamps - boundary) <= 5e9
        states = np.asarray(local["dagger.control_state"])
        record = {
            "episode_uid": uid,
            "episode_index": i,
            "episode_frames": len(local),
            "beginning": int((null & (frame < valid[0])).sum()),
            "middle": int((null & (frame > valid[0]) & (frame < valid[-1])).sum()),
            "end": int((null & (frame > valid[-1])).sum()),
            "HOLD": int((null & (states == 1)).sum()),
            "RESUMING": int((null & (states == 3)).sum()),
            "near_human_start_or_end_5s": int((null & near).sum()),
        }
        if null.any():
            fill_rows.append(record)
        full_count += count
        local_count += int(np.any(old, axis=1).sum())
        max_length = max(max_length, len(local))
        rows.append(
            {
                "episode_uid": uid,
                "frames": len(local),
                "source_valid_starts": count,
                "full_valid_starts": expected,
                "old_local_valid_starts": int(np.any(old, axis=1).sum()),
                "masks_and_horizon_equal": match,
                "unmatched_active_ids": bad,
            }
        )
    demos = []
    prompts = set()
    errors = []
    frames = 0
    manifest = json.loads(Path(demo_manifest).read_text())
    for spec in manifest["sources"]:
        if spec["role"] != "demo":
            continue
        r = Path(spec["root"])
        info = json.loads((r / "meta/info.json").read_text())
        tasks = {t["task_index"]: t["task"] for t in map(json.loads, (r / "meta/tasks.jsonl").read_text().splitlines())}
        for ep in map(json.loads, (r / "meta/episodes.jsonl").read_text().splitlines()):
            i = ep["episode_index"]
            n = ep["length"]
            path = r / info["data_path"].format(episode_chunk=i // info.get("chunks_size", 1000), episode_index=i)
            table = pq.read_table(path, columns=["observation.state", "action", "task_index"])
            canonical_vectors(
                info, np.asarray(table["observation.state"].to_pylist()), np.asarray(table["action"].to_pylist())
            )
            try:
                prompts.update(stage_prompts(r, i, n, tasks, table["task_index"].to_pylist(), "demo"))
            except ValueError as exc:
                errors.append({"root": str(r), "episode": i, "error": str(exc)})
            demos.append({"root": str(r), "episode_index": i, "frames": n, "fps": info["fps"]})
            frames += n
            max_length = max(max_length, n)
    raw_index = {
        "episodes": {
            uid: {
                "raw_archive": item["native"].get("raw_archive"),
                "source": item["native"]["source_integrity"]["source"],
            }
            for uid, item in source.items()
        },
        "events": events,
    }
    (output / "raw-index.json").write_text(json.dumps(raw_index, indent=2))
    fields = list(rows[0])
    with (output / "dagger_masks.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (output / "stage_fill_by_episode.csv").open("w") as f:
        fields = list(fill_rows[0]) if fill_rows else ["episode_uid", "beginning", "middle", "end"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(fill_rows)
    report = {
        "dagger_episodes": len(rows),
        "dagger_frames": sum(r["frames"] for r in rows),
        "new_valid_dagger_starts": full_count,
        "old_local_mask_rows": local_count,
        "mask_mismatches": [
            r for r in rows if not r["masks_and_horizon_equal"] or r["source_valid_starts"] != r["full_valid_starts"]
        ],
        "active_intervention_frames": active_ids,
        "unmatched_active_intervention_frames": unmatched,
        "no_active_intervention_frames": normal_ids,
        "event_reasons": dict(Counter(e["reason"] for e in events)),
        "demo_episodes": len(demos),
        "demo_frames": frames,
        "demo_fps": sorted({d["fps"] for d in demos}),
        "demo_stage_errors": errors,
        "demo_prompts": sorted(prompts),
        "max_retained_episode_steps": max_length,
        "data_modified": False,
        "gpu_used": False,
        "stage_fill_by_episode": fill_rows,
    }
    dagger_prompts = sorted({t["task"] for t in map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())})
    report["dagger_prompts"] = dagger_prompts
    report["prompt_sets_equal"] = set(dagger_prompts) == prompts
    report["demo_only_prompts"] = sorted(prompts - set(dagger_prompts))
    report["dagger_only_prompts"] = sorted(set(dagger_prompts) - prompts)
    if experience:
        from openpi.training.recap_experience_policy import load_experience

        meta, table = load_experience(experience)
        role = np.asarray(table["role"])
        dagger = role == "dagger"
        local = table["local01_condition"].to_pylist()
        known = table["local01_known"].to_pylist()
        original_negative = np.array(
            [
                False if r is None else any(v == 0 and k for v, k in zip(r, ks, strict=True))
                for r, ks in zip(local, known, strict=True)
            ]
        )
        retry = np.asarray(table["retry_roll_negative"], bool)
        report.update(
            {
                "total_episodes": len(meta["episodes"]),
                "total_frames": len(table),
                "participating_loss_frames": int(np.asarray(table["action_valid"], bool).sum()),
                "original_local_negative_frames": int(original_negative.sum()),
                "retry_roll_negative_frames": int(retry.sum()),
                "retry_roll_outside_original_negative": int((retry & ~original_negative).sum()),
                "early_pre_window_policy_frames": int(np.asarray(table["early_pre_window"], bool).sum()),
                "percentile_candidate_frames": int(
                    (
                        dagger
                        & ~np.asarray(table["is_human"], bool)
                        & ~retry
                        & np.asarray(table["is_policy"], bool)
                        & np.asarray(table["action_valid"], bool)
                    ).sum()
                ),
                "takeover_count_gt1_frames": int((np.asarray(table["takeover_count"]) > 1).sum()),
                "placed_takeover_costs": int(np.asarray(table["takeover_count"]).sum()),
                "missing_cost_count": len(meta["missing_cost_events"]),
                "value_target": "MC gamma=1 to episode end; no bootstrap",
                "mc_target_finite_frames": int(np.isfinite(np.asarray(table["return_target"])).sum()),
                "new_valid_demo_starts": int((~dagger & np.asarray(table["action_valid"], bool)).sum()),
            }
        )
        mapped_demo = set(table.filter(pc.equal(table["role"], "demo"))["stage_prompt"].to_pylist())
        mapped_dagger = set(table.filter(pc.equal(table["role"], "dagger"))["stage_prompt"].to_pylist())
        report["source_dagger_task_prompts"] = report["dagger_prompts"]
        report["demo_prompts"] = sorted(mapped_demo)
        report["dagger_prompts"] = sorted(mapped_dagger)
        report["prompt_sets_equal"] = mapped_demo == mapped_dagger
        report["demo_only_prompts"] = sorted(mapped_demo - mapped_dagger)
        report["dagger_only_prompts"] = sorted(mapped_dagger - mapped_demo)
        report["stage_filled_frames"] = int(np.asarray(table["stage_filled"], bool).sum())
        positions = Counter(table.filter(table["stage_filled"])["stage_fill_position"].to_pylist())
        report["stage_fill_positions"] = {name: positions.get(name, 0) for name in ("beginning", "middle", "end")}
        report["value_near_takeover_frames"] = int(np.asarray(table["value_near_takeover"], bool).sum())
        report["percentile_candidate_frames"] = int(
            (
                dagger
                & ~np.asarray(table["is_human"], bool)
                & ~retry
                & np.asarray(table["is_policy"], bool)
                & np.asarray(table["action_valid"], bool)
                & ~np.asarray(table["stage_filled"], bool)
            ).sum()
        )
        from openpi.training.recap_crossfit import episode_folds
        from openpi.training.recap_crossfit import split_fold

        labels = episode_folds(table, 0)
        report["crossfit"] = [
            {
                "fold": f,
                "train_frames": int(a.sum()),
                "inner_validation_frames": int(b.sum()),
                "outer_test_frames": int(c.sum()),
                "train_episodes": len(set(np.asarray(table["episode_uid"])[a])),
                "inner_validation_episodes": len(set(np.asarray(table["episode_uid"])[b])),
                "outer_test_episodes": len(set(np.asarray(table["episode_uid"])[c])),
            }
            for f in range(5)
            for a, b, c in [split_fold(table, labels, f, 0, meta["config"]["head"]["inner_validation_fraction"])]
        ]
        if not report["prompt_sets_equal"]:
            raise ValueError("Mapped prompt sets must match")
        if report["retry_roll_outside_original_negative"] or report["retry_roll_negative_frames"] > 12600:
            raise ValueError("Retry/Roll negative-window sanity check failed")
    (output / "report.json").write_text(json.dumps(report, indent=2))
    (output / "demo_episodes.json").write_text(json.dumps(demos, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo-manifest", required=True)
    p.add_argument("--local-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--experience")
    a = p.parse_args()
    audit(a.demo_manifest, a.local_root, a.output, a.experience)
