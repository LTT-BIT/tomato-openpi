from scripts.recap_v3.value.common import *
import pyarrow as pa
from openpi.training.recap_crossfit import episode_folds, metric_groups, validate_oof

meta, t = inputs()
o = dict(meta["config"]["head"])
o.update(early_stop_patience=10, learning_rate=1e-4 / 3, weight_decay=0.01, dropout=0.2, input_dim=2112)
labels = episode_folds(t, 0)
n = len(t)
v = np.full(n, np.nan, np.float32)
seen = np.zeros(n, bool)
reports = []
plans = []
out = BASE / "v3-fit"
out.mkdir()
for f in range(5):
    root = BASE / f"fold-{f}"
    ix = np.load(root / "oof_indices.npy")
    pred = np.load(root / "oof_values.npy")
    assert not seen[ix].any() and np.all(labels[ix] == f)
    v[ix] = pred
    seen[ix] = True
    config = read(root / "config.json")
    plans.append(config["fold_plan"])
    r = read(root / "report.json")
    r["metrics"] = metric_groups(t, np.where(labels == f, v, 0), labels == f, o, meta["config"])
    reports.append(r)
    (out / f"fold-{f}").symlink_to(root, target_is_directory=True)
assert seen.all() and np.isfinite(v).all()
scores = pa.table(
    {
        "episode_uid": t["episode_uid"],
        "source_frame_index": t["source_frame_index"],
        "predicted_value": v,
        "prediction_fold": labels,
    }
)
pq.write_table(scores, out / "predictions.parquet")
proof = {
    "prediction_method": "episode_5fold_crossfit",
    "seed": 0,
    "fold_plan": plans,
    "diagnostic_only": True,
    "objective": "discounted-MC-Huber",
    "gamma_per_step": GAMMA,
    "MC_bootstrap": False,
    "options": o,
    "backbone_sha256": read(CACHE / "features-full349/manifest.json")["backbone_sha256"],
    "experience_manifest_sha256": sha(BASE / "inputs/manifest.json"),
    "predictions_sha256": sha(out / "predictions.parquet"),
    "conditions_published": False,
    "causal_overlay_sha256": sha(BASE / "causal-overlay/features.npy"),
}
validate_oof(t, scores, proof)
put(out / "predictions.json", proof)
put(out / "config.json", proof)
put(
    out / "validation.json",
    {
        "folds": reports,
        "pooled_oof": metric_groups(t, v, np.ones(n, bool), o, meta["config"]),
        "prediction_method": "episode_5fold_crossfit",
    },
)
print("OOF", len(v), proof["predictions_sha256"])
