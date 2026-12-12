"""Read-only verification of a sealed full feature cache."""

import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from openpi.training.recap import digest
from openpi.training.recap_experience_value import load_cache


def verify(cache, inputs):
    cache, inputs = Path(cache), Path(inputs)
    x, meta, table, _ = load_cache(cache, inputs)
    proof = json.loads((cache / "manifest.json").read_text())
    assert digest(cache / "features.npy") == proof["feature_sha256"]
    identity = pq.read_table(cache / "frame_identity.parquet")
    assert digest(cache / "frame_identity.parquet") == proof["frame_identity_sha256"]
    assert identity.equals(table.select(identity.column_names))
    assert x.shape == (len(table), 2106) and x.dtype == np.float32
    assert all(np.isfinite(x[i : i + 8192]).all() for i in range(0, len(x), 8192))
    keys = list(zip(table["episode_uid"].to_pylist(), table["source_frame_index"].to_pylist()))
    assert len(set(keys)) == len(table)
    return {
        "frames": len(table),
        "all_finite": True,
        "unique_identities": True,
        "feature_sha256": proof["feature_sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--inputs", required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.cache, a.inputs), indent=2))
