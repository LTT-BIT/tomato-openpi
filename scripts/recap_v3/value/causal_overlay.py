from scripts.recap_v3.value.common import *
import time, os
import pyarrow as pa
from dataclasses import replace
import jax, flax.nnx as nnx
from openpi.training.recap_experience_policy import checkpoint_config, checkpoint_data, ExperienceDataset
from openpi.models.model import restore_params, Observation
from openpi.models.recap_value import encode_observation

assert all(d.platform == "cpu" for d in jax.devices())
meta, t = inputs()
stage, vocab, unknown = causal_stage(meta, t)
assert len(unknown) == 537
out = BASE / "causal-overlay"
out.mkdir()
inp = out / "inputs"
inp.mkdir()
values = t["stage_prompt"].to_pylist()
for i in unknown:
    values[i] = "Current task stage is unknown"
new = t.set_column(t.column_names.index("stage_prompt"), "stage_prompt", pa.array(values))
pq.write_table(new, inp / "frames.parquet", compression="zstd")
m = {
    **meta,
    "frames_sha256": sha(inp / "frames.parquet"),
    "parent_manifest_sha256": sha(CACHE / "inputs/manifest.json"),
    "causal_unknown_prompt_overlay": True,
}
put(inp / "manifest.json", m)
(inp / "_SUCCESS").write_text(sha(inp / "manifest.json"))
np.save(out / "indices.npy", unknown)
c = checkpoint_config(m["config"])
data = checkpoint_data(m["config"], c.model)
data = replace(data, recap_experience_root=str(inp), recap_experience_manifest_sha256=sha(inp / "manifest.json"))
ds = ExperienceDataset(data, c.model, features_only=True)
start = time.time()
backbone = c.model.load(restore_params(Path(m["config"]["checkpoint"]) / "params"), remove_extra_params=False)
backbone.eval()
encode = nnx.jit(encode_observation)
x = np.lib.format.open_memmap(out / "features.npy", mode="w+", dtype=np.float32, shape=(len(unknown), 2106))
bs = 4
for a in range(0, len(unknown), bs):
    ix = unknown[a : a + bs]
    rows = [ds[int(i)] for i in ix]
    n = len(rows)
    rows += [rows[-1]] * (bs - n)
    batch = jax.tree.map(lambda *v: np.stack(v), *rows)
    z = np.asarray(encode(backbone, Observation.from_dict(batch)))[:n]
    assert np.isfinite(z).all()
    x[a : a + n] = z
    x.flush()
    put(out / "progress.json", {"completed": a + n, "total": len(unknown), "elapsed_s": time.time() - start})
    print(json.dumps({"completed": a + n, "total": len(unknown), "elapsed_s": time.time() - start}), flush=True)
put(
    out / "manifest.json",
    {
        "status": "PASSED",
        "source_commit": COMMIT,
        "frames": len(unknown),
        "features_sha256": sha(out / "features.npy"),
        "indices_sha256": sha(out / "indices.npy"),
        "source_cache_sha256": read(CACHE / "features-full349/manifest.json")["feature_sha256"],
        "backend": "CPU",
        "compute_dtype": c.model.dtype,
        "storage_dtype": "float32",
        "prompt": "Current task stage is unknown; beginning frames without any current/past known stage",
        "current_and_past_information_only": True,
        "original_cache_unchanged": True,
        "elapsed_s": time.time() - start,
    },
)
