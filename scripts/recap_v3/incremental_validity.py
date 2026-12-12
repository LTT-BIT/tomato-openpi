from pathlib import Path
import json, hashlib, csv, time, os
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("RECAP_RUNTIME_ROOT", "/home/mengxiang/workspace/training_runtimes"))
BASE = Path(os.environ["RECAP_VALIDITY_DIR"])
V3 = Path(os.environ.get("RECAP_VALUE_DIR", str(ROOT / "value-v3")))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h.update(b)
    return h.hexdigest()


def put(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def auc(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    p = int(y.sum())
    q = len(y) - p
    return None if not p or not q else float((rankdata(s, method="average")[y].sum() - p * (p + 1) / 2) / (p * q))


def csvfile(p, rows):
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    BASE.mkdir(parents=True, exist_ok=False)
    start = time.time()
    before = {str(p.resolve()): sha(p) for p in V3.rglob("*") if p.is_file()}
    put(BASE / "protected-v3-before.json", before)
    meta = json.loads((V3 / "inputs/manifest.json").read_text())
    proof = json.loads((V3 / "diagnostics/report.json").read_text())
    assert sha(V3 / "diagnostics/OOF-V-A.parquet") == proof["OOF_V_A_sha256"]
    t = pq.read_table(V3 / "inputs/frames.parquet")
    s = pq.read_table(V3 / "diagnostics/OOF-V-A.parquet")
    for key in ["episode_uid", "source_frame_index"]:
        assert s[key].equals(t[key])
    v = np.asarray(s["predicted_value"], float)
    a = np.asarray(s["raw_advantage"], float)
    uid = np.asarray(t["episode_uid"])
    clock = np.asarray(t["source_timestamp_ns"])
    role = np.asarray(t["role"])
    policy = np.asarray(t["is_policy"], bool)
    cost = np.asarray(t["takeover_count"], int)
    frame = np.asarray(t["source_frame_index"])
    assert np.isfinite(v).all() and np.isfinite(a).all()
    events = pq.read_table(Path(meta["config"]["local_root"]) / "events/intervention_index.parquet").to_pylist()
    by = {}
    for e in events:
        by.setdefault(e["episode_uid"], []).append(e)
    n = len(t)
    eligible = np.zeros(n, bool)
    penaltyfree = np.zeros(n, bool)
    before_next = np.zeros(n, bool)
    endpoint_valid = np.zeros(n, bool)
    labels = {k: np.zeros(n, bool) for k in ["Any", "Early", "Retry", "Roll", "Other"]}
    tail = np.zeros(n, bool)
    mapping = []
    off = 0
    types = {"F01_early": "Early", "F02_retry": "Retry", "F03_roll": "Roll"}
    for ep in meta["episodes"]:
        end = off + ep["frames"]
        local = np.arange(end - off)
        ids = off + local
        times = clock[ids]
        evs = by.get(ep["episode_uid"], [])
        h = np.asarray([np.searchsorted(times, e["human_start_ns"], side="left") for e in evs], int)
        for e, z in zip(evs, h):
            mapping.append(
                {
                    "event_key": e["event_key"],
                    "episode_uid": ep["episode_uid"],
                    "reason": e["reason"],
                    "human_start_insertion_frame": int(z),
                    "episode_frames": ep["frames"],
                }
            )
        endpoint = local + 50
        valid_end = endpoint < len(local)
        endpoint_valid[ids] = valid_end
        hs = np.sort(h)
        j = np.searchsorted(hs, local, side="right")
        next_h = np.full(len(local), np.iinfo(np.int64).max)
        has = j < len(hs)
        next_h[has] = hs[j[has]]
        before_next[ids] = endpoint < next_h
        cs = np.r_[0, np.cumsum(cost[ids])]
        upper = np.minimum(local + 50, len(local))
        penaltyfree[ids] = (cs[upper] - cs[local]) == 0
        tail[ids] = local + 200 >= len(local)
        for e, z in zip(evs, h):
            inside = (z > endpoint) & (z <= endpoint + 150)
            labels["Any"][ids[inside]] = True
            labels[types.get(e["reason"], "Other")][ids[inside]] = True
        eligible[ids] = (role[ids] == "dagger") & policy[ids] & valid_end & before_next[ids] & penaltyfree[ids]
        off = end
    ids = np.flatnonzero(eligible)
    assert len(ids) > 0
    # Fixed equal-frequency rank groups. Ties broken without any outcome information.
    order = ids[np.lexsort((frame[ids], uid[ids], v[ids]))]
    parts = np.array_split(order, 10)
    bins = np.full(n, -1, np.int8)
    for g, ix in enumerate(parts):
        bins[ix] = g
    tie_boundaries = sum(v[parts[k][-1]] == v[parts[k + 1][0]] for k in range(9))
    allrows = []
    summaries = {}
    for kind in ["Any", "Early", "Retry"]:
        rows = []
        for g, ixall in enumerate(parts):
            if kind == "Any":
                ix = ixall
            else:
                ix = ixall[labels[kind][ixall] | ~labels["Any"][ixall]]
            y = labels[kind][ix]
            value = auc(y, -a[ix])
            pos = int(y.sum())
            neg = len(ix) - pos
            row = {
                "group": g + 1,
                "kind": kind,
                "rank_percentile": f"{10 * g}-{10 * (g + 1)}%",
                "full_group_frames": len(ixall),
                "positive_frames": pos,
                "negative_frames": neg,
                "excluded_other_reason_frames": len(ixall) - len(ix),
                "AUC_minus_A": value,
                "AUC_gt_0_5": bool(value > 0.5) if value is not None else False,
                "V_min": float(v[ixall].min()),
                "V_max": float(v[ixall].max()),
                "V_mean": float(v[ixall].mean()),
                "V_min_equivalent_frames": float(v[ixall].min() * 9672),
                "V_max_equivalent_frames": float(v[ixall].max() * 9672),
                "V_mean_equivalent_frames": float(v[ixall].mean() * 9672),
            }
            rows.append(row)
        totalpos = sum(z["positive_frames"] for z in rows)
        invalid = [z["group"] for z in rows if z["positive_frames"] and z["AUC_minus_A"] is None]
        weighted = (
            None
            if invalid or totalpos == 0
            else sum(z["AUC_minus_A"] * z["positive_frames"] for z in rows if z["AUC_minus_A"] is not None) / totalpos
        )
        for z in rows:
            z["positive_sample_weight"] = z["positive_frames"] / totalpos if totalpos else 0
        summaries[kind] = {
            "weighted_AUC": weighted,
            "positive_frames": totalpos,
            "negative_frames": sum(z["negative_frames"] for z in rows),
            "groups_AUC_gt_0_5": sum(z["AUC_gt_0_5"] for z in rows),
            "defined_groups": sum(z["AUC_minus_A"] is not None for z in rows),
            "invalid_positive_weight_groups": invalid,
            "group_rows": rows,
        }
        if kind != "Any":
            ovr = []
            for ix in parts:
                ovr.append((int(labels[kind][ix].sum()), auc(labels[kind][ix], -a[ix])))
            summaries[kind]["one_vs_rest_supplement_weighted_AUC"] = (
                sum(p * z for p, z in ovr if z is not None) / totalpos
                if totalpos and not any(p and z is None for p, z in ovr)
                else None
            )
        allrows += rows
        csvfile(BASE / f"groups-{kind.lower()}.csv", rows)
    main = summaries["Any"]
    checks = {
        "weighted_AUC_at_least_0_60": {
            "value": main["weighted_AUC"],
            "threshold": 0.60,
            "passed": main["weighted_AUC"] is not None and main["weighted_AUC"] >= 0.60,
        },
        "at_least_8_groups_strictly_above_0_5": {
            "value": main["groups_AUC_gt_0_5"],
            "minimum": 8,
            "passed": main["groups_AUC_gt_0_5"] >= 8,
        },
    }
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for kind, color in [("Any", "#2674b8"), ("Early", "#009e73"), ("Retry", "#d55e00")]:
        rows = summaries[kind]["group_rows"]
        ax.plot(
            [z["group"] for z in rows],
            [z["AUC_minus_A"] if z["AUC_minus_A"] is not None else np.nan for z in rows],
            marker="o",
            label=f"{kind}: weighted AUC={summaries[kind]['weighted_AUC']:.4f}",
            color=color,
        )
    ax.axhline(0.5, ls=":", color="gray", label="Chance 0.5")
    ax.axhline(0.6, ls="--", color="black", alpha=0.5, label="Weighted target 0.6")
    ax.set(
        xlabel="Equal-frequency V(t) group (1 = lowest V)",
        ylabel="Within-group AUC of -A",
        xticks=np.arange(1, 11),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(BASE / "incremental-AUC-by-V-decile.png", dpi=180)
    plt.close(fig)
    # Identities retained for exact reproducibility, without writing conditions or modifying OOF data.
    selection = t.take(ids).select(["episode_uid", "source_frame_index"])
    import pyarrow as pa

    selection = selection.append_column("V_group", pa.array(bins[ids] + 1))
    selection = selection.append_column("human_start_after_endpoint_in_150_frames", pa.array(labels["Any"][ids]))
    pq.write_table(selection, BASE / "selected-frame-identities.parquet", compression="zstd")
    csvfile(BASE / "human-start-frame-mapping.csv", mapping)
    now = {str(p.resolve()): sha(p) for p in V3.rglob("*") if p.is_file()}
    assert now == before, "v3 changed"
    policy_all = (role == "dagger") & policy
    report = {
        "status": "COMPLETE",
        "cpu_only": True,
        "source_version": "value-v3",
        "source_OOF_V_A_sha256": proof["OOF_V_A_sha256"],
        "eligible_frames": len(ids),
        "dagger_policy_frames": int(policy_all.sum()),
        "excluded_missing_tplus50": int((policy_all & ~endpoint_valid).sum()),
        "excluded_endpoint_not_before_next_human_start": int((policy_all & endpoint_valid & ~before_next).sum()),
        "excluded_penalty_despite_endpoint_before_event": int(
            (policy_all & endpoint_valid & before_next & ~penaltyfree).sum()
        ),
        "eligible_with_shorter_than_200_frame_remaining_episode": int((eligible & tail).sum()),
        "frame_window_definition": "retained frame indices within each episode; human_start assigned by left insertion into that episode source timestamps; require valid t+50 before next future start and no takeover penalty in [t,t+50). Label any human_start insertion in (t+50,t+200]. Never cross episodes. Successful terminal is absorbing, so the label window is truncated at episode end.",
        "next_start_absent": "treated as infinity for eligibility; label false unless a recorded same-episode start lies in the specified interval",
        "group_definition": "10 equal-frequency ranks in V(t), ascending; ties by episode_uid and source_frame_index; same bins used for Any/Early/Retry",
        "tie_boundaries": int(tie_boundaries),
        "weight_definition": "sum(group AUC * group positive-frame count) / total positive-frame count; not episode count; undefined groups with positive weight invalidate average",
        "subtype_definition": "type-specific positives versus common no-human-start-in-label-window negatives, excluding other-type positive frames; one-vs-rest also included as supplement",
        "score_direction": "-A, never flipped after results",
        "time_units": {
            "score_transition_frames": 50,
            "forecast_label_frames": 150,
            "label_end_offset_frames": 200,
            "nominal_seconds": [50 / 30, 150 / 30, 200 / 30],
            "no_wall_clock_resampling": True,
        },
        "checks": checks,
        "all_checks_pass": all(z["passed"] for z in checks.values()),
        "summaries": summaries,
        "protected_v3_files_unchanged": len(before),
        "v3_unchanged": True,
        "retraining_started": False,
        "conditions_published": False,
        "policy_training_started": False,
        "elapsed_seconds": time.time() - start,
    }
    put(BASE / "report.json", report)
    files = {
        str(p.relative_to(BASE)): sha(p)
        for p in sorted(BASE.rglob("*"))
        if p.is_file() and p.name not in ["output-sha256.json"] and not p.name.endswith(".log")
    }
    put(BASE / "output-sha256.json", files)
    print(
        json.dumps(
            {
                "checks": checks,
                "all_checks_pass": report["all_checks_pass"],
                "eligible_frames": len(ids),
                "summaries": {k: {a: b for a, b in z.items() if a != "group_rows"} for k, z in summaries.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
