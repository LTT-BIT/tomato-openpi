from scripts.recap_v3.value.common import *
import time
import pyarrow as pa
from scipy.stats import rankdata
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpi.training.recap import RewardConfig
from openpi.training.recap_td import read_td, targets_from_values
from openpi.training.recap_experience import conditions
from openpi.training.recap_crossfit import validate_oof


def auc(y, score):
    y = np.asarray(y, bool)
    score = np.asarray(score, float)
    assert np.isfinite(score).all()
    p = int(y.sum())
    q = len(y) - p
    return {
        "AUC": float((rankdata(score, method="average")[y].sum() - p * (p + 1) / 2) / (p * q)) if p and q else None,
        "positive_frames": p,
        "negative_frames": q,
        "total_frames": len(y),
    }


def dist(x):
    x = np.asarray(x, float)
    qs = np.quantile(x, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]) if len(x) else np.array([])
    return {
        "frames": len(x),
        "mean": float(x.mean()) if len(x) else None,
        "std": float(x.std()) if len(x) else None,
        "mean_equivalent_frames": float(x.mean() * 9672) if len(x) else None,
        "std_equivalent_frames": float(x.std() * 9672) if len(x) else None,
        "quantiles": qs.tolist(),
        "quantiles_equivalent_frames": (qs * 9672).tolist(),
        "negative_fraction": float((x < 0).mean()) if len(x) else None,
        "negative_frames": int((x < 0).sum()),
    }


def main():
    start = time.time()
    meta, t = inputs()
    cfg = meta["config"]
    n = len(t)
    out = BASE / "diagnostics"
    out.mkdir()
    scores = pq.read_table(BASE / "v3-fit/predictions.parquet")
    proof = read(BASE / "v3-fit/predictions.json")
    validate_oof(t, scores, proof)
    for key in ["episode_uid", "source_frame_index"]:
        assert scores[key].equals(t[key])
    v = np.asarray(scores["predicted_value"], float)
    g = np.asarray(t["return_target"], float)
    r = np.asarray(t["reward"], float)
    uid = np.asarray(t["episode_uid"])
    clock = np.asarray(t["source_timestamp_ns"])
    role = np.asarray(t["role"])
    policy = np.asarray(t["is_policy"], bool)
    valid = np.asarray(t["action_valid"], bool)
    near = np.asarray(t["value_near_takeover"], bool)
    retry = np.asarray(t["retry_roll_negative"], bool)
    early = np.asarray(t["early_pre_window"], bool)
    filled = np.asarray(t["stage_filled"], bool)
    fold = np.asarray(scores["prediction_fold"])
    takeovers = np.asarray(t["takeover_count"], int)
    eligible = (role == "dagger") & policy
    assert eligible.sum() == 456639 and np.isfinite(v).all()
    plan = read_td(t, RewardConfig(fps=30, discount_per_second=GAMMA**30, lookahead_steps=50))
    a = targets_from_values(plan, v) - v
    raw, indicator, source = conditions(t, v, cfg)
    assert np.max(np.abs(raw - a)) < 1e-12
    # Independent A formula, including all tail cases, with no cross-episode continuation.
    offsets = []
    off = 0
    expected = np.empty(n)
    penalty50 = np.zeros(n, bool)
    dv = np.full(n, np.nan)
    for e in meta["episodes"]:
        end = off + e["frames"]
        offsets.append((e, off, end))
        ix = np.arange(off, end)
        kernel = GAMMA ** np.arange(49, -1, -1)
        rs = np.convolve(r[off:end], kernel, mode="full")[49 : 49 + end - off]
        boot = np.zeros(end - off)
        ok = ix + 50 < end
        boot[ok] = GAMMA**50 * v[ix[ok] + 50]
        expected[ix] = rs + boot - v[ix]
        cs = np.r_[0, np.cumsum(takeovers[off:end])]
        penalty50[ix] = (cs[np.minimum(ix + 50, end) - off] - cs[ix - off]) > 0
        dv[ix[ok]] = v[ix[ok] + 50] - v[ix[ok]]
        off = end
    formula_error = float(np.max(np.abs(expected - a)))
    assert formula_error < 1e-12
    frame_table = scores.append_column("raw_advantage", pa.array(a))
    frame_table = frame_table.append_column("value_equivalent_frames", pa.array(v * 9672))
    frame_table = frame_table.append_column("advantage_equivalent_frames", pa.array(a * 9672))
    pq.write_table(frame_table, out / "OOF-V-A.parquet", compression="zstd")
    events = pq.read_table(Path(cfg["local_root"]) / "events/intervention_index.parquet").to_pylist()
    reason_map = {"F01_early": "Early", "F02_retry": "Retry", "F03_roll": "Roll"}
    kinds = ["Early", "Retry", "Roll", "Other"]
    future = {kind: np.zeros(n, bool) for kind in kinds}
    pre = np.zeros(n, bool)
    far = np.zeros(n, bool)
    early2 = np.zeros(n, bool)
    indices = {e["episode_uid"]: np.arange(lo, hi) for e, lo, hi in offsets}
    by_uid = {}
    for ev in events:
        by_uid.setdefault(ev["episode_uid"], []).append(ev)
    for e, lo, hi in offsets:
        ids = np.arange(lo, hi)
        evs = by_uid.get(e["episode_uid"], [])
        starts = np.array(sorted(ev["human_start_ns"] for ev in evs), np.int64)
        if len(starts):
            j = np.searchsorted(starts, clock[ids])
            left = starts[np.maximum(j - 1, 0)]
            right = starts[np.minimum(j, len(starts) - 1)]
            far[ids] = np.minimum(np.abs(clock[ids] - left), np.abs(clock[ids] - right)) > 10e9
        else:
            far[ids] = True
        for ev in evs:
            dt = (clock[ids] - ev["human_start_ns"]) / 1e9
            kind = reason_map.get(ev["reason"], "Other")
            future[kind][ids[(dt >= -5) & (dt < 0)]] = True
            pre[ids[(dt >= -5) & (dt < -50 / 30)]] = True
            if kind == "Early":
                early2[ids[(dt >= -2) & (dt < 0)]] = True
    anyfuture = np.logical_or.reduce(list(future.values()))
    negative = eligible & ~anyfuture
    risk = auc(anyfuture[eligible], -v[eligible])
    risk["threshold"] = 0.7
    risk["passed"] = risk["AUC"] >= 0.7
    risk["score"] = "-OOF_V"
    typed = {}
    for kind in kinds:
        mask = eligible & (future[kind] | ~anyfuture)
        row = auc(future[kind][mask], -v[mask])
        row["one_vs_rest"] = auc(future[kind][eligible], -v[eligible])
        typed[kind] = row
    p_raw = pre & eligible
    n_raw = far & eligible
    p_strict = p_raw & ~penalty50
    n_strict = n_raw & ~penalty50
    mask = p_strict | n_strict
    anticipation = auc(p_strict[mask], -a[mask])
    anticipation.update(
        threshold=0.6,
        passed=anticipation["AUC"] >= 0.6,
        score="-raw_A (positive class is pre-takeover)",
        positive_source_clock_window_seconds=[-5, -50 / 30],
        positive_nominal_frame_window=[-150, -50],
        negative_min_distance_seconds=10,
        negative_nominal_distance_frames=300,
        pre_window_raw_frames=int(p_raw.sum()),
        pre_window_penalty_contaminated_excluded=int((p_raw & penalty50).sum()),
        far_raw_frames=int(n_raw.sum()),
        far_penalty_contaminated_excluded=int((n_raw & penalty50).sum()),
        raw_A_score_same_labels=auc(p_strict[mask], a[mask]),
    )
    rawmask = p_raw | n_raw
    anticipation["without_penalty_exclusion"] = auc(p_raw[rawmask], -a[rawmask])
    rr = eligible & retry
    neg = float((a[rr] < 0).mean())
    rrcheck = {
        "fraction": neg,
        "threshold": 0.85,
        "passed": neg >= 0.85,
        "negative_frames": int((a[rr] < 0).sum()),
        "window_frames": int(rr.sum()),
        "A_distribution": dist(a[rr]),
    }
    fold_reports = [read(BASE / f"fold-{f}/report.json") for f in range(5)]
    best = [x["best_epoch"] for x in fold_reports]
    epochcheck = {
        "best_epochs": best,
        "minimum": 3,
        "passed": min(best) >= 3,
        "trained_epochs": [x["trained_epochs"] for x in fold_reports],
    }
    checks = {
        "future_human_start_5s_AUC": risk,
        "prewarning_A_AUC": anticipation,
        "retry_roll_A_negative": rrcheck,
        "best_epoch_at_least_3": epochcheck,
    }
    # Compute condition counts only in RAM. No condition columns are written to a release.
    cond = np.array([-1 if x is None else x for x in indicator], np.int8)

    def frac(m):
        count = int(m.sum())
        return {
            "frames": count,
            "positive_frames": int((cond[m] == 1).sum()),
            "negative_frames": int((cond[m] == 0).sum()),
            "unconditioned_frames": int((cond[m] == -1).sum()),
            "positive_fraction": float((cond[m] == 1).mean()) if count else None,
            "negative_fraction": float((cond[m] == 0).mean()) if count else None,
            "unconditioned_fraction": float((cond[m] == -1).mean()) if count else None,
        }

    groups = {
        "all": np.ones(n, bool),
        "demo": role == "demo",
        "dagger_policy": eligible,
        "human": (role == "dagger") & np.asarray(t["is_human"], bool),
        "forced_negative_window": rr,
        "unconditioned": cond == -1,
    }
    ratios = {name: frac(m) for name, m in groups.items()}
    early_frac = frac(early2 & eligible)
    early_frac["A_distribution"] = dist(a[early2 & eligible])
    # DAgger-policy-only value/advantage summaries and per-fold risks.
    error_rows = []
    auc_rows = []
    for f in ["pooled", 0, 1, 2, 3, 4]:
        fm = eligible if f == "pooled" else eligible & (fold == f)
        err = v[fm] - g[fm]
        mae = float(np.abs(err).mean())
        rmse = float(np.sqrt(np.mean(err**2)))
        error_rows.append(
            {
                "fold": f,
                "policy_frames": int(fm.sum()),
                "MAE": mae,
                "RMSE": rmse,
                "MAE_equivalent_frames": mae * 9672,
                "RMSE_equivalent_frames": rmse * 9672,
                "A_std": float(a[fm].std()),
                "A_std_equivalent_frames": float(a[fm].std() * 9672),
            }
        )
        au = auc(anyfuture[fm], -v[fm])
        auc_rows.append({"fold": f, **au})
    writecsv(out / "policy-value-errors-frame-units.csv", error_rows)
    writecsv(out / "risk-AUC-by-fold.csv", auc_rows)
    # Aligned 5-second curves, same real source-clock method as v2, now with discounted A.
    curves = []
    for ev in events:
        if ev["reason"] not in ["F01_early", "F02_retry"]:
            continue
        ids = indices[ev["episode_uid"]]
        dt = (clock[ids] - ev["human_start_ns"]) / 1e9
        pick = (dt >= -5) & (dt < 0) & eligible[ids] & valid[ids]
        sel = ids[pick]
        bins = np.minimum(149, np.floor((dt[pick] + 5) * 30).astype(int))
        for b in np.unique(bins):
            ix = sel[bins == b]
            finite = dv[ix][np.isfinite(dv[ix])]
            curves.append(
                {
                    "event_key": ev["event_key"],
                    "reason": ev["reason"],
                    "bin": int(b),
                    "seconds": -5 + (b + 0.5) / 30,
                    "nominal_frame_offset": -150 + b + 0.5,
                    "frames": len(ix),
                    "value": float(v[ix].mean()),
                    "deltaV50": float(finite.mean()) if len(finite) else None,
                    "A": float(a[ix].mean()),
                }
            )
    pq.write_table(pa.Table.from_pylist(curves), out / "event-curves.parquet", compression="zstd")
    means = []
    for reason in ["F01_early", "F02_retry"]:
        for b in range(150):
            rows = [z for z in curves if z["reason"] == reason and z["bin"] == b]
            row = {
                "reason": reason,
                "bin": b,
                "seconds": -5 + (b + 0.5) / 30,
                "nominal_frame_offset": -150 + b + 0.5,
                "events": len(rows),
                "observed_frames": sum(z["frames"] for z in rows),
            }
            for key in ["value", "deltaV50", "A"]:
                ys = [z[key] for z in rows if z[key] is not None]
                row[key] = float(np.mean(ys)) if ys else None
                row[key + "_equivalent_frames"] = row[key] * 9672 if row[key] is not None else None
            means.append(row)
    writecsv(out / "event-curve-means-frame-units.csv", means)
    normal = n_strict & valid & ~near & ~retry & ~early & ~filled
    baseline = {
        "frames": int(normal.sum()),
        "V": float(v[normal].mean()),
        "deltaV50": float(np.nanmean(dv[normal])),
        "A": float(a[normal].mean()),
        "definition": "DAgger policy, distance to any human_start >10 seconds, actual reward window contains no takeover penalty, action valid, no human/near/filled/forced windows",
    }
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, key, label in zip(
        axes, ["value", "deltaV50", "A"], ["OOF V x 9672", "DeltaV50 x 9672", "Discounted A x 9672"]
    ):
        for reason, title, color in [("F01_early", "Early", "#2674b8"), ("F02_retry", "Retry", "#d55e00")]:
            rows = [z for z in means if z["reason"] == reason]
            ax.plot(
                [z["seconds"] for z in rows],
                [z[key + "_equivalent_frames"] if z[key] is not None else np.nan for z in rows],
                label=title,
                color=color,
            )
        val = baseline["V" if key == "value" else key]
        ax.axhline(val * 9672, color="#009e73", ls="--", label="Far normal policy")
        ax.axvline(-50 / 30, color="gray", ls=":", lw=0.8)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.legend()
    axes[-1].set(xlabel="Source-clock seconds to human_start (5s=150 frames; 50 frames=1.667s)", xlim=(-5, 0))
    axes[0].secondary_xaxis("top", functions=(lambda z: z * 30, lambda z: z / 30)).set_xlabel(
        "Nominal 30Hz frame offset"
    )
    fig.tight_layout()
    fig.savefig(out / "early-retry-normal-5s-frame-units.png", dpi=180)
    plt.close(fig)
    chosen = read(V2 / "v1-noise/report.json")["selected_episodes"]
    fig, axes = plt.subplots(3, 2, figsize=(15, 10))
    for ax, e in zip(axes.T.ravel(), chosen):
        ids = indices[e["uid"]]
        seconds = (clock[ids] - clock[ids[0]]) / 1e9
        ax.plot(seconds, g[ids] * 9672, color="black", lw=1.3, label="Discounted MC G")
        ax.plot(seconds, v[ids] * 9672, color="#2674b8", lw=0.7, label="v3 OOF V")
        for ev in by_uid.get(e["uid"], []):
            ax.axvline((ev["human_start_ns"] - clock[ids[0]]) / 1e9, color="#d55e00", alpha=0.6, lw=0.8)
        ax.set(
            title=f"{e['role']}: {e['uid']}",
            xlabel="Elapsed source-clock seconds",
            ylabel="Return-equivalent discounted cost frames",
        )
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "same-six-episodes-V-G-frame-units.png", dpi=170)
    plt.close(fig)
    # ROC figures have AUCs and sample-frame counts, not an invalid dimensional conversion.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, y, score, title in [
        (axes[0], anyfuture[eligible], -v[eligible], "Future takeover: -V"),
        (axes[1], p_strict[mask], -a[mask], "Penalty-free prewarning: -A"),
    ]:
        order = np.argsort(-score, kind="stable")
        ys = np.asarray(y, bool)[order]
        ss = np.asarray(score)[order]
        ends = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), len(ss) - 1]
        tp = np.cumsum(ys)[ends]
        fp = ends + 1 - tp
        ax.plot(np.r_[0, fp / (~ys).sum()], np.r_[0, tp / ys.sum()], label=f"AUC={auc(y, score)['AUC']:.4f}")
        ax.plot([0, 1], [0, 1], ls=":", color="gray")
        ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "risk-prewarning-ROC.png", dpi=180)
    plt.close(fig)
    # Preserve protected versions byte-for-byte.
    before = read(BASE / "protected-before.json")
    current = {str(p.resolve()): sha(p) for root in [V1, V2] for p in root.rglob("*") if p.is_file()}
    assert current == before, "Protected versions changed"
    assert (
        sha(CACHE / "features-full349/features.npy")
        == "d5148ebe6c55c965168205b44b3cb71dc570ffa1decff370f45d2ccbefefa437"
    )
    report = {
        "status": "COMPLETE",
        "version": "value-v3",
        "cpu_only": True,
        "all_checks_pass": all(z["passed"] for z in checks.values()),
        "gamma": GAMMA,
        "gamma50": GAMMA**50,
        "effective_horizon_frames": 300,
        "effective_horizon_seconds": 10,
        "C": 150,
        "C_equivalent_frames": 150,
        "normalized_C": 150 / 9672,
        "MC_no_bootstrap": True,
        "only_training_change_from_v2": "discounted MC target; identical features, normalizers, episode splits, sampling, optimizer, dropout, seeds and early stopping settings",
        "checks": checks,
        "risk_AUC_by_reason": typed,
        "risk_AUC_by_fold": auc_rows,
        "conditions_diagnostic_only": ratios,
        "early_pre2s_diagnostic_only": early_frac,
        "condition_rule": "unchanged priority and top 30% eligible percentile; computed in RAM only, not published",
        "policy_value_errors": error_rows,
        "policy_advantage_distribution": dist(a[eligible]),
        "retry_roll_distribution": dist(a[rr]),
        "far_normal_advantage": dist(a[normal]),
        "curve_baseline": baseline,
        "curve_aggregation": "same-event source-clock bins, within-event means then equal-event mean; missing intervals not interpolated",
        "selected_six_episodes": chosen,
        "independent_A_formula_max_abs_error": formula_error,
        "target_audit": read(BASE / "target-audit.json"),
        "folds": fold_reports,
        "protected_files_unchanged": len(before),
        "feature_cache_unchanged": True,
        "early_pre_window": "advantage",
        "conditions_published": False,
        "strategy_training_started": False,
        "prediction_sha256": sha(BASE / "v3-fit/predictions.parquet"),
        "OOF_V_A_sha256": sha(out / "OOF-V-A.parquet"),
        "evaluation_spec_sha256": sha(BASE / "evaluation-spec.json"),
        "finished_unix": time.time(),
    }
    put(out / "report.json", report)
    auc_table = [
        {"kind": "All", **{k: risk[k] for k in ["AUC", "positive_frames", "negative_frames", "total_frames"]}}
    ] + [
        {"kind": name, **{k: typed[name][k] for k in ["AUC", "positive_frames", "negative_frames", "total_frames"]}}
        for name in kinds
    ]
    writecsv(out / "risk-AUC-by-reason.csv", auc_table)
    flat = [{"group": name, **row} for name, row in ratios.items()]
    writecsv(out / "diagnostic-positive-frame-counts.csv", flat)
    files = {
        str(p.relative_to(BASE)): sha(p)
        for p in sorted(BASE.rglob("*"))
        if p.is_file()
        and p.name not in ["output-sha256.json", "status.json"]
        and not p.name.endswith(".log")
        and not p.name.startswith("progress")
    }
    put(BASE / "output-sha256.json", files)
    print(
        json.dumps(
            {
                "checks": checks,
                "risk_AUC_by_reason": typed,
                "policy_errors": error_rows[:1],
                "OOF_sha256": report["prediction_sha256"],
                "complete": True,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
