from pathlib import Path
import json, hashlib, csv, os
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(os.environ.get("RECAP_RUNTIME_ROOT", "/home/mengxiang/workspace/training_runtimes"))
BASE = Path(os.environ.get("RECAP_VALUE_DIR", str(ROOT / "value-v3")))
CACHE = ROOT / "recap_full_4bf2ff9_20261211_29_resume6"
V1 = ROOT / "recap_value_5fold_4bf2ff9_20261211"
CODE = Path(__file__).resolve().parents[3]
V2 = ROOT / "value-v2"
GAMMA = 1 - 1 / 300
COMMIT = "4bf2ff943dfefb26384e2c68d1f9fc3698d2fa65"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def put(p, v):
    p = Path(p)
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")
    q.replace(p)


def writecsv(p, rows):
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs():
    from openpi.training.recap_experience_policy import load_experience

    return load_experience(BASE / "inputs")


def causal_stage(meta, t):
    # Fixed task vocabulary declared in source config, not inferred from held-out labels.
    vocab = list(dict.fromkeys(meta["config"]["dagger_stage_prompt_map"].values())) + ["UNKNOWN"]
    mp = meta["config"]["dagger_stage_prompt_map"]
    raw = t["recorded_stage"].to_pylist()
    prompts = t["stage_prompt"].to_pylist()
    roles = t["role"].to_pylist()
    pos = t["stage_fill_position"].to_pylist()
    ids = []
    unknown = []
    offset = 0
    for e in meta["episodes"]:
        prev = None
        for i in range(offset, offset + e["frames"]):
            if roles[i] == "demo":
                stage = prompts[i]
            elif raw[i]:
                stage = mp[raw[i]]
                prev = stage
            else:
                stage = prev or "UNKNOWN"
            assert stage in vocab
            ids.append(vocab.index(stage))
            if stage == "UNKNOWN":
                unknown.append(i)
        offset += e["frames"]
    return np.asarray(ids, np.int8), vocab, np.asarray(unknown, np.int64)


def causal_x(meta, t):
    x = np.array(np.load(CACHE / "features-full349/features.npy", mmap_mode="r"), dtype=np.float32)
    stage, vocab, unknown = causal_stage(meta, t)
    ov = read(BASE / "causal-overlay/manifest.json")
    assert ov["status"] == "PASSED"
    ix = np.load(BASE / "causal-overlay/indices.npy")
    vals = np.load(BASE / "causal-overlay/features.npy")
    assert np.array_equal(ix, unknown)
    x[ix] = vals
    extra = np.zeros((len(t), 1 + len(vocab)), np.float32)
    extra[:, 0] = np.asarray(t["source_frame_index"], np.float32) / 9672.0
    extra[np.arange(len(t)), 1 + stage] = 1
    return x, extra, stage, vocab


def discounted_mc(reward, terminal, gamma=GAMMA):
    """Discounted episode return, with no continuation at successful terminals."""
    reward = np.asarray(reward, np.float64)
    terminal = np.asarray(terminal, bool)
    if reward.ndim != 1 or terminal.shape != reward.shape or not 0 < gamma <= 1:
        raise ValueError("Invalid discounted MC inputs")
    if not len(reward) or not terminal[-1] or not np.isfinite(reward).all():
        raise ValueError("Finite rewards and a final terminal are required")
    result = np.empty(len(reward))
    running = 0.0
    for i in range(len(reward) - 1, -1, -1):
        if terminal[i]:
            running = 0.0
        running = reward[i] + gamma * running
        result[i] = running
    return result
