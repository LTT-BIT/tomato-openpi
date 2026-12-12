from pathlib import Path
import json, hashlib, time, csv, os, argparse
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from openpi.training.recap_experience_policy import load_experience
from openpi.training.recap_experience import conditions
from openpi.training.recap_crossfit import validate_oof

ROOT = Path(os.environ.get("RECAP_RUNTIME_ROOT", "/home/mengxiang/workspace/training_runtimes"))
V3 = Path(os.environ.get("RECAP_VALUE_DIR", str(ROOT / "value-v3")))
OUT = None


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h.update(b)
    return h.hexdigest()


def put(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def published_frames(table, score, config):
    original = table
    v = np.asarray(score["predicted_value"], float)
    a, labels, sources = conditions(table, v, config)
    for key, x in zip(["predicted_value", "raw_advantage", "condition", "indicator_source"], [v, a, labels, sources]):
        arr = pa.array(x.tolist(), type=pa.int8() if key == "condition" else None)
        table = table.set_column(table.column_names.index(key), key, arr)
    table = table.append_column("prediction_fold", score["prediction_fold"])
    assert all(
        table[k].equals(original[k])
        for k in original.column_names
        if k not in ["predicted_value", "raw_advantage", "condition", "indicator_source"]
    )
    return table


def main():
    global OUT
    parser = argparse.ArgumentParser(description="CPU-only conditions-v3 reproduction into a NEW directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    OUT = args.output
    assert not OUT.exists()
    protected = {
        str(p): sha(p)
        for r in [ROOT / "recap_value_5fold_4bf2ff9_20261211", ROOT / "value-v2", V3]
        for p in sorted(r.rglob("*"))
        if p.is_file()
    }
    # Source files are hashed before/after but never written.
    meta, t = load_experience(V3 / "inputs")
    cfg = dict(meta["config"])
    assert cfg["auto_start"] is False and cfg["early_pre_window"] == "advantage" and cfg["takeover_cost"] == 150
    gamma = 1 - 1 / 300
    assert cfg["discount_per_step"] == gamma and abs(cfg["discount_per_second"] - gamma**30) < 1e-15
    scorepath = V3 / "v3-fit/predictions.parquet"
    score = pq.read_table(scorepath)
    proof = json.loads(scorepath.with_suffix(".json").read_text())
    assert (
        sha(scorepath)
        == "3c05188b11a8baa9f3d1afc5e845b640314014c8951551474176f01d6a43f5bc"
        == proof["predictions_sha256"]
    )
    assert (
        proof["objective"] == "discounted-MC-Huber"
        and proof["MC_bootstrap"] is False
        and proof["gamma_per_step"] == gamma
    )
    assert proof["experience_manifest_sha256"] == sha(V3 / "inputs/manifest.json")
    assert proof["backbone_sha256"] == "a623b5a0aa9a0f183366110ba372f5b0d21849e9584cfce7072db6e3a005fdb5"
    assert all(score[k].equals(t[k]) for k in ["episode_uid", "source_frame_index"])
    validate_oof(t, score, proof)
    accepted = ROOT / "value-v3-incremental-validity/report.json"
    accept = json.loads(accepted.read_text())
    assert accept["all_checks_pass"] is True
    assert accept["source_OOF_V_A_sha256"] == sha(V3 / "diagnostics/OOF-V-A.parquet")
    assert sha(cfg["norm_file"]) == cfg["norm_sha256"]
    v = np.asarray(score["predicted_value"], float)
    a, labels, sources = conditions(t, v, cfg)
    prior = pq.read_table(V3 / "diagnostics/OOF-V-A.parquet")
    assert np.array_equal(a, np.asarray(prior["raw_advantage"]))
    assert len(t) == 1236503 and np.isfinite(v).all() and np.isfinite(a).all()
    t = published_frames(t, score, cfg)
    OUT.mkdir(parents=True)
    pq.write_table(t, OUT / "frames.parquet", compression="zstd")
    release = {
        "version": "conditions-v3",
        "objective": "discounted-MC-Huber",
        "gamma_per_step": gamma,
        "gamma50": gamma**50,
        "MC_bootstrap": False,
        "C": 150,
        "early_pre_window": "advantage",
        "authorization": "User explicitly accepted incremental validity test and authorized conditions-v3 publication, no formal policy training",
        "original_prediction_proof_sha256": sha(scorepath.with_suffix(".json")),
        "original_diagnostic_only": proof["diagnostic_only"],
        "accepted_test_report": str(accepted),
        "accepted_test_report_sha256": sha(accepted),
        "accepted_test": accept["checks"],
        "publisher_sha256": sha(__file__),
        "OOF_V_A_sha256": sha(V3 / "diagnostics/OOF-V-A.parquet"),
        "causal_overlay": proof.get("causal_overlay"),
        "v1_v2_v3_immutable": True,
        "formal_training_started": False,
    }
    put(OUT / "release-proof.json", release)
    manifest = {
        **meta,
        "status": "conditions_ready",
        "config": cfg,
        "parent_manifest_sha256": sha(V3 / "inputs/manifest.json"),
        "values_sha256": sha(scorepath),
        "value_split_seed": proof.get("seed", 0),
        "backbone_sha256": proof["backbone_sha256"],
        "prediction_method": proof["prediction_method"],
        "fold_plan": proof["fold_plan"],
        "frames_sha256": sha(OUT / "frames.parquet"),
        "release_proof_sha256": sha(OUT / "release-proof.json"),
        "conditions_version": "conditions-v3",
        "value_version": "value-v3",
    }
    put(OUT / "manifest.json", manifest)
    cond = np.array([-1 if x is None else x for x in labels], np.int8)
    role = np.asarray(t["role"])
    pol = np.asarray(t["is_policy"], bool)
    human = np.asarray(t["is_human"], bool)

    def count(m):
        z = cond[m]
        return {
            "frames": len(z),
            "positive": int((z == 1).sum()),
            "negative": int((z == 0).sum()),
            "unconditioned": int((z == -1).sum()),
            "positive_fraction": float((z == 1).mean()) if len(z) else None,
            "negative_fraction": float((z == 0).mean()) if len(z) else None,
        }

    groups = {
        "all": np.ones(len(t), bool),
        "demo": role == "demo",
        "dagger": role == "dagger",
        "dagger_policy": (role == "dagger") & pol,
        "dagger_human": (role == "dagger") & human,
        "dagger_other": (role == "dagger") & ~pol & ~human,
    }
    clocks = np.asarray(t["source_timestamp_ns"])
    uids = np.asarray(t["episode_uid"])
    early = np.zeros(len(t), bool)
    events = pq.read_table(Path(cfg["local_root"]) / "events/intervention_index.parquet").to_pylist()
    for ev in events:
        if ev["reason"] == "F01_early":
            early |= (
                (uids == ev["episode_uid"])
                & (clocks >= ev["human_start_ns"] - 2000000000)
                & (clocks < ev["human_start_ns"])
            )
    report = {
        "status": "PASSED",
        "frames": len(t),
        "by_source": {k: count(m) for k, m in groups.items()},
        "by_indicator_source": {k: count(sources == k) for k in cfg["condition_priority"]},
        "early_pre2s_policy_source_clock": count(early & pol & (role == "dagger")),
        "early_pre_window_stored_policy_mask": count(
            np.asarray(t["early_pre_window"], bool) & pol & (role == "dagger")
        ),
        "priority": cfg["condition_priority"],
        "gamma_per_step": gamma,
        "C": 150,
        "early_pre_window": "advantage",
        "original_columns_unchanged_except_four_published_outputs": True,
        "OOF_validated": True,
        "training_started": False,
    }
    assert (
        report["by_source"]["all"]["positive"] == 886753
        and report["by_source"]["all"]["negative"] == 323368
        and report["by_source"]["all"]["unconditioned"] == 26382
    )
    assert report["early_pre2s_policy_source_clock"]["positive"] == 681
    put(OUT / "report.json", report)
    expected = json.loads(
        (
            Path(__file__).resolve().parents[2] / "training_configs/experiments/tomato_sharpa/recap/b32_s20000.json"
        ).read_text()
    )["conditions_frames_sha256"]
    if sha(OUT / "frames.parquet") != expected:
        raise ValueError("conditions-v3 frames SHA differs; do not publish or push")
    assert all(sha(p) == x for p, x in protected.items())
    (OUT / "_SUCCESS").write_text(sha(OUT / "manifest.json") + "\n")
    files = {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}
    put(OUT / "SHA256.json", files)
    assert all(sha(p) == x for p, x in protected.items())
    put(
        OUT / "publication-verification.json",
        {
            "status": "PASSED",
            "protected_files_unchanged": len(protected),
            "published_manifest_sha256": sha(OUT / "manifest.json"),
            "published_frames_sha256": sha(OUT / "frames.parquet"),
            "files": files,
        },
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
