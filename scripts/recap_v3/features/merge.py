from pathlib import Path
import json, hashlib, shutil, time
import numpy as np
import pyarrow.parquet as pq
from scripts.recap_v3.features.runner import BASE, COMMIT, sha, read, put, code_hash
from scripts.recap_v3.features import runner

SHARDS = len(read(BASE / "preflight.json")["shards"])
from openpi.training.recap_experience_policy import load_experience
from openpi.training.recap_experience_value import load_cache

start = time.time()
meta, table = load_experience(BASE / "inputs")
n = len(table)
assert n == 1236503 and len(meta["episodes"]) == 349
assert code_hash() == read(BASE / "preflight.json")["code_sha256"]
assert shutil.disk_usage(BASE).free > 15 * 1024**3
seen = np.zeros(n, np.uint8)
verified = []
model_ids = set()
batches = set()
# Validate every shard's sealed bytes, exact identities, coverage and finiteness BEFORE merging.
for rank in range(SHARDS):
    root = BASE / "shards" / f"{rank:02d}"
    out = root / "features"
    inputs = root / "inputs"
    s = read(out / "manifest.json")
    sm, st = load_experience(inputs)
    assert (out / "_SUCCESS").read_text().strip() == sha(out / "manifest.json")
    assert sha(out / "features.npy") == s["feature_sha256"]
    assert sha(out / "frame_identity.parquet") == s["frame_identity_sha256"]
    assert s["experience_manifest_sha256"] == sha(inputs / "manifest.json")
    assert sm["parent_manifest_sha256"] == sha(BASE / "inputs/manifest.json")
    assert s["runner_sha256"] == sha(runner.__file__) and s["code_snapshot_sha256"] == code_hash()
    assert s["source_commit"] == COMMIT and not s["conditioned"] and s["prompt_field"] == "stage_prompt"
    assert s["norm_sha256"] == meta["config"]["norm_sha256"] and s["checkpoint"] == meta["config"]["checkpoint"]
    pos = np.load(root / "global_rows.npy")
    assert len(np.unique(pos)) == len(pos) and pos.min() >= 0 and pos.max() < n
    assert not seen[pos].any()
    seen[pos] = 1
    ids = pq.read_table(out / "frame_identity.parquet")
    expected = table.take(pos).select(ids.column_names)
    assert expected.equals(ids) and st.select(ids.column_names).equals(ids)
    x = np.load(out / "features.npy", mmap_mode="r")
    assert x.shape == (len(pos), 2106) and x.dtype == np.float32
    assert all(np.isfinite(x[a : a + 8192]).all() for a in range(0, len(x), 8192))
    model_ids.add(s["backbone_sha256"])
    batches.add(s["batch"])
    verified.append(
        {
            "rank": rank,
            "rows": len(pos),
            "feature_sha256": s["feature_sha256"],
            "identity_sha256": s["frame_identity_sha256"],
        }
    )
assert seen.all() and int(seen.sum()) == n and len(model_ids) == len(batches) == 1
keys = list(zip(table["episode_uid"].to_pylist(), table["source_frame_index"].to_pylist()))
assert len(set(keys)) == n
put(
    BASE / "premerge-verification.json",
    {
        "status": "PASSED",
        "frames": n,
        "missing_frames": 0,
        "duplicate_frames": 0,
        "all_finite": True,
        "frame_identity_exact": True,
        "shards": verified,
    },
)
# Read-only source provenance recheck.
source = read(BASE / "source-before.json")
for p, s in source.items():
    f = Path(p)
    stat = f.stat()
    assert [stat.st_size, stat.st_mtime_ns] == s, f"Input attributes changed: {p}"
for e in meta["episodes"]:
    assert sha(e["data_path"]) == e["numeric_sha256"]
    assert sha(Path(e["root"]) / "meta/info.json") == e["info_sha256"]
assert sha(meta["config"]["norm_file"]) == meta["config"]["norm_sha256"]
output = BASE / "features-full349"
output.mkdir(exist_ok=False)
x = np.lib.format.open_memmap(output / "features.npy", mode="w+", dtype=np.float32, shape=(n, 2106))
for rank in range(SHARDS):
    root = BASE / "shards" / f"{rank:02d}"
    pos = np.load(root / "global_rows.npy")
    a = np.load(root / "features" / "features.npy", mmap_mode="r")
    for i in range(0, len(pos), 8192):
        x[pos[i : i + 8192]] = a[i : i + 8192]
x.flush()
assert all(np.isfinite(x[i : i + 8192]).all() for i in range(0, n, 8192))
# Verify final values at every frame against the independently sealed shard.
for rank in range(SHARDS):
    root = BASE / "shards" / f"{rank:02d}"
    pos = np.load(root / "global_rows.npy")
    a = np.load(root / "features" / "features.npy", mmap_mode="r")
    for i in range(0, len(pos), 8192):
        assert np.array_equal(x[pos[i : i + 8192]], a[i : i + 8192])
pq.write_table(
    table.select(["episode_uid", "source_frame_index", "source_timestamp_ns"]),
    output / "frame_identity.parquet",
    compression="zstd",
)
manifest = {
    "schema": "recap-experience-features-v2",
    "rows": n,
    "experience_manifest_sha256": sha(BASE / "inputs/manifest.json"),
    "backbone_sha256": next(iter(model_ids)),
    "checkpoint": meta["config"]["checkpoint"],
    "norm_sha256": meta["config"]["norm_sha256"],
    "conditioned": False,
    "prompt_field": "stage_prompt",
    "dagger_prompt_source": "recorded_stage mapping with explicit stage_filled audit",
    "feature_sha256": sha(output / "features.npy"),
    "frame_identity_sha256": sha(output / "frame_identity.parquet"),
    "source_commit": COMMIT,
    "batch": next(iter(batches)),
    "workers_per_gpu": 8,
    "gpu_model": "NVIDIA RTX PRO 5000 72GB Blackwell",
    "gpu_count": SHARDS,
    "scope": "full349",
    "runner_sha256": sha(runner.__file__),
    "code_snapshot_sha256": code_hash(),
    "merge_order": "exact frozen experience manifest row order, matched and verified by episode_uid/source_frame_index/source_timestamp_ns",
}
put(output / "manifest.json", manifest)
(output / "_SUCCESS").write_text(sha(output / "manifest.json"))
load_cache(output, BASE / "inputs")
for p, s in source.items():
    f = Path(p)
    stat = f.stat()
    assert [stat.st_size, stat.st_mtime_ns] == s
assert code_hash() == read(BASE / "preflight.json")["code_sha256"]
report = {
    "status": "PASSED",
    "frames": n,
    "episodes": 349,
    "shape": [n, 2106],
    "dtype": "float32",
    "missing_frames": 0,
    "duplicate_frames": 0,
    "all_finite": True,
    "all_merged_values_match_shards": True,
    "frame_identity_exact": True,
    "feature_sha256": manifest["feature_sha256"],
    "frame_identity_sha256": manifest["frame_identity_sha256"],
    "source_snapshot_files_unchanged": len(source),
    "numeric_sources_sha256_passed": 349,
    "formal_code_snapshot_unchanged": True,
    "source_commit": COMMIT,
    "shards": verified,
    "merge_verify_seconds": time.time() - start,
    "formal_training_started": False,
    "value_training_started": False,
    "policy_training_started": False,
}
put(output / "integrity-report.json", report)
print(json.dumps(report, indent=2), flush=True)
