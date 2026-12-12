import os, json, time, hashlib, subprocess, threading, multiprocessing as mp, argparse, shutil
from pathlib import Path
import numpy as np

BASE = Path(os.environ["RECAP_FEATURE_RUN_DIR"])
CODE = Path(__file__).resolve().parents[3]
SHARDS = int(os.environ.get("RECAP_FEATURE_SHARDS", "6"))
COMMIT = os.environ.get("RECAP_SOURCE_COMMIT")
if COMMIT is None:
    COMMIT = subprocess.check_output(["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True).strip()
PARENT = Path(
    os.environ.get("RECAP_INPUTS", "/home/mengxiang/workspace/training_runtimes/recap_v2_crossfit_20261210/experience")
)
DATASET = None


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def put(p, v):
    p = Path(p)
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(v, indent=2))
    q.replace(p)


def code_hash():
    return hashlib.sha256(
        json.dumps(
            {
                str(p.relative_to(CODE)): sha(p)
                for folder in ["src", "scripts", "training_configs", "packages"]
                for p in sorted((CODE / folder).rglob("*"))
                if p.is_file() and "__pycache__" not in str(p) and ".pyc" != p.suffix
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def dataset(inputs):
    from dataclasses import replace
    from openpi.training.recap_experience_policy import (
        load_experience,
        checkpoint_config,
        checkpoint_data,
        ExperienceDataset,
    )

    m, t = load_experience(inputs)
    c = checkpoint_config(m["config"])
    d = checkpoint_data(m["config"], c.model)
    d = replace(
        d, recap_experience_root=str(inputs), recap_experience_manifest_sha256=sha(Path(inputs) / "manifest.json")
    )
    return ExperienceDataset(d, c.model, features_only=True), m, t, c


def init_worker(inputs):
    global DATASET
    cores = sorted(os.sched_getaffinity(0))
    slot = (mp.current_process()._identity[-1] - 1) % 8
    os.sched_setaffinity(0, cores[slot * 2 : slot * 2 + 2])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    import torch

    torch.set_num_threads(1)
    DATASET = dataset(inputs)[0]


def prepare_batch(task):
    import jax

    start, end, bs = task
    rows = [DATASET[i] for i in range(start, end)]
    n = len(rows)
    rows += [rows[-1]] * (bs - n)
    return start, n, jax.tree.map(lambda *a: np.stack(a), *rows)


def batches(meta, bs, start=0):
    offset = 0
    for e in meta["episodes"]:
        end = offset + e["frames"]
        for a in range(offset, end, bs):
            if a >= start:
                yield a, min(a + bs, end), bs
        offset = end


def prepare():
    BASE.mkdir(parents=True, exist_ok=False)
    import pyarrow as pa
    import pyarrow.parquet as pq
    from openpi.training.recap_experience_policy import load_experience

    assert shutil.disk_usage(BASE).free >= 30 * 1024**3
    meta, t = load_experience(PARENT)
    assert len(meta["episodes"]) == 349 and len(t) == 1236503
    ids = list(zip(t["episode_uid"].to_pylist(), t["source_frame_index"].to_pylist()))
    assert len(set(ids)) == len(t)
    (BASE / "inputs").mkdir()
    for name in ["manifest.json", "frames.parquet", "_SUCCESS"]:
        shutil.copyfile(PARENT / name, BASE / "inputs" / name)
    # Snapshot source files without writing into any source directory.
    roots = {Path(e["root"]) for e in meta["episodes"]}
    paths = {p for r in roots for p in r.rglob("*") if p.is_file()}
    ckpt = Path(meta["config"]["checkpoint"])
    paths.update(p for p in ckpt.rglob("*") if p.is_file())
    paths.update(p for p in PARENT.rglob("*") if p.is_file())
    paths.add(Path(meta["config"]["norm_file"]))
    snap = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(paths)}
    put(BASE / "source-before.json", snap)
    for e in meta["episodes"]:
        assert sha(e["data_path"]) == e["numeric_sha256"]
        assert sha(Path(e["root"]) / "meta/info.json") == e["info_sha256"]
    assert sha(meta["config"]["norm_file"]) == meta["config"]["norm_sha256"]
    assert 1 <= SHARDS <= 8
    plan = [[] for _ in range(SHARDS)]
    counts = [0] * SHARDS
    for e in sorted(meta["episodes"], key=lambda e: (-e["frames"], e["episode_uid"])):
        i = min(range(SHARDS), key=lambda j: (counts[j], j))
        plan[i].append(e["episode_uid"])
        counts[i] += e["frames"]
    uid = np.asarray(t["episode_uid"])
    chunks = []
    for i, keys in enumerate(plan):
        dest = BASE / "shards" / f"{i:02d}"
        inp = dest / "inputs"
        inp.mkdir(parents=True)
        positions = np.flatnonzero(np.isin(uid, keys))
        np.save(dest / "global_rows.npy", positions)
        sub = t.take(pa.array(positions))
        pq.write_table(sub, inp / "frames.parquet", compression="zstd")
        m = {
            **meta,
            "episodes": [e for e in meta["episodes"] if e["episode_uid"] in keys],
            "config": {**meta["config"], "expected_episodes": len(keys), "expected_frames": len(sub)},
            "frames_sha256": sha(inp / "frames.parquet"),
            "parent_manifest_sha256": sha(BASE / "inputs/manifest.json"),
            "scope": "full349-episode-shard",
            "source_commit": COMMIT,
        }
        put(inp / "manifest.json", m)
        (inp / "_SUCCESS").write_text(sha(inp / "manifest.json"))
        out = dest / "features"
        out.mkdir()
        x = np.lib.format.open_memmap(out / "features.npy", mode="w+", dtype=np.float32, shape=(len(sub), 2106))
        x[:] = np.nan
        x.flush()
        np.save(out / "resume-mask.npy", np.zeros(len(sub), bool))
        put(out / "progress.json", {"batch": 24, "input_sha256": sha(inp / "manifest.json"), "completed_rows": 0})
        chunks.append({"rank": i, "episodes": len(keys), "rows": len(sub)})
    # Identical comparison set for each batch size, covering demo and DAgger.
    old = BASE / "inputs"
    bm, bt = load_experience(old)
    tasks = []
    off = 0
    for role in ["demo", "dagger"]:
        for e in bm["episodes"]:
            if e["role"] == role and e["frames"] >= 768:
                a = sum(x["frames"] for x in bm["episodes"][: bm["episodes"].index(e)])
                tasks.extend([(a + k, a + k + 24, 24) for k in range(0, 768, 24)])
                break
    put(BASE / "benchmark-indices.json", {"inputs": str(old), "ranges": [[a, b] for a, b, _ in tasks], "frames": 1536})
    put(
        BASE / "preflight.json",
        {
            "source_commit": COMMIT,
            "code_sha256": code_hash(),
            "frames": len(t),
            "episodes": 349,
            "source_snapshot_files": len(snap),
            "shards": chunks,
            "free_bytes": shutil.disk_usage(BASE).free,
            "formal_training_started": False,
        },
    )
    print(json.dumps(read(BASE / "preflight.json")), flush=True)


def extract(args):
    import torch

    torch.set_num_threads(1)
    import jax
    import flax.nnx as nnx
    from openpi.models.model import restore_params, Observation
    from openpi.models.recap_value import encode_observation
    from openpi.training.recap_features import checkpoint_identity

    assert len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu"
    assert code_hash() == read(BASE / "preflight.json")["code_sha256"]
    bs = args.batch
    if args.mode == "bench":
        spec = read(BASE / "benchmark-indices.json")
        inputs = Path(spec["inputs"])
        out = BASE / "benchmarks" / f"batch-{bs}"
        out.mkdir(parents=True, exist_ok=False)
    else:
        inputs = BASE / "shards" / f"{args.rank:02d}" / "inputs"
        out = inputs.parent / "features"
        out.mkdir(exist_ok=True)
    ds, m, t, c = dataset(inputs)
    begin = time.perf_counter()
    backbone = c.model.load(restore_params(Path(m["config"]["checkpoint"]) / "params"), remove_extra_params=False)
    backbone.eval()
    load = time.perf_counter() - begin
    encoder = nnx.jit(encode_observation)
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    samples = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            r = subprocess.run(
                ["nvidia-smi", "-i", uuid, "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                mem, util = map(float, r.stdout.strip().split(","))
                samples.append((mem, util))
            stop.wait(0.5)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    if args.mode == "bench":
        tasks = []
        ranges = []
        for a, b in spec["ranges"]:
            if ranges and ranges[-1][1] == a:
                ranges[-1][1] = b
            else:
                ranges.append([a, b])
        for a, b in ranges:
            tasks.extend((x, min(x + bs, b), bs) for x in range(a, b, bs))
    else:
        known = np.load(out / "resume-mask.npy")
        tasks = [task for task in batches(m, bs) if not known[task[0] : task[1]].all()]
    warm = jax.tree.map(lambda *a: np.stack(a), *[ds[0]] * bs)
    start = time.perf_counter()
    ref = np.asarray(encoder(backbone, Observation.from_dict(warm)))
    compile_s = time.perf_counter() - start
    assert np.isfinite(ref).all()
    again = np.asarray(encoder(backbone, Observation.from_dict(warm)))
    assert np.array_equal(ref, again)
    np.save(out / "repeat-reference.npy", ref[:1])
    rows_done = 0
    if args.mode != "bench":
        fpath = out / "features.npy"
        progress = out / "progress.json"
        pr = read(progress)
        assert pr["batch"] == bs and pr["input_sha256"] == sha(inputs / "manifest.json")
        features = np.load(fpath, mmap_mode="r+")
        assert features.shape == (len(t), 2106)
        known = np.load(out / "resume-mask.npy")
        assert known.shape == (len(t),) and known.dtype == np.bool_
        rows_done = int(known.sum())
        for start in range(0, len(t), 8192):
            assert np.isfinite(features[start : start + 8192][known[start : start + 8192]]).all()
    else:
        features = np.empty((sum(b - a for a, b, _ in tasks), 2106), np.float32)
    begin = time.perf_counter()
    count = 0
    encode_s = 0.0
    wait_s = 0.0
    last = begin
    done = rows_done
    bench_rows = 0
    with mp.get_context("spawn").Pool(8, initializer=init_worker, initargs=(str(inputs),)) as pool:
        # Bounded prefetch avoids an unbounded pile of decoded images in RAM.
        pending = []
        iterator = iter(tasks)
        for _ in range(16):
            task = next(iterator, None)
            if task is not None:
                pending.append(pool.apply_async(prepare_batch, (task,)))
        while pending:
            tw = time.perf_counter()
            a, n, batch = pending.pop(0).get()
            wait_s += time.perf_counter() - tw
            task = next(iterator, None)
            if task is not None:
                pending.append(pool.apply_async(prepare_batch, (task,)))
            te = time.perf_counter()
            z = np.asarray(encoder(backbone, Observation.from_dict(batch)))[:n]
            encode_s += time.perf_counter() - te
            assert z.shape == (n, 2106) and np.isfinite(z).all()
            if args.mode == "bench":
                features[bench_rows : bench_rows + n] = z
                bench_rows += n
            else:
                # Preserve reused/previously committed rows exactly.
                keep = ~known[a : a + n]
                features[a : a + n][keep] = z[keep]
                known[a : a + n] = True
            count += n
            done = a + n
            if time.perf_counter() - last > 15 or not pending:
                if args.mode != "bench":
                    features.flush()
                    tmp = out / "resume-mask.tmp.npy"
                    np.save(tmp, known)
                    tmp.replace(out / "resume-mask.npy")
                    put(
                        progress,
                        {
                            "batch": bs,
                            "input_sha256": sha(inputs / "manifest.json"),
                            "completed_rows": int(known.sum()),
                            "elapsed_s": time.perf_counter() - begin,
                            "session_fps": count / (time.perf_counter() - begin),
                        },
                    )
                print(
                    json.dumps(
                        {
                            "rank": args.rank,
                            "batch": bs,
                            "completed": done,
                            "session_rows": count,
                            "fps": count / (time.perf_counter() - begin),
                        }
                    ),
                    flush=True,
                )
                last = time.perf_counter()
    elapsed = time.perf_counter() - begin
    stop.set()
    th.join(3)
    stats = {
        "source_commit": COMMIT,
        "batch": bs,
        "workers": 8,
        "gpu_uuid": uuid,
        "load_s": load,
        "compile_s": compile_s,
        "elapsed_s": elapsed,
        "processed_rows": count,
        "fps": count / elapsed if elapsed else None,
        "encode_s": encode_s,
        "wait_s": wait_s,
        "peak_memory_MiB": max(x[0] for x in samples),
        "repeat_exact": True,
        "all_finite": True,
        "formal_training_started": False,
    }
    if args.mode == "bench":
        np.save(out / "sample-features.npy", features)
        stats["status"] = "PASSED"
        put(out / "report.json", stats)
    else:
        features.flush()
        assert known.all()
        for a in range(0, len(t), 8192):
            assert np.isfinite(features[a : a + 8192]).all()
        identity = checkpoint_identity(Path(m["config"]["checkpoint"]) / "params")
        # Explicit ordered frame identity is saved beside every shard.
        import pyarrow.parquet as pq

        pq.write_table(
            t.select(["episode_uid", "source_frame_index", "source_timestamp_ns"]),
            out / "frame_identity.parquet",
            compression="zstd",
        )
        manifest = {
            "schema": "recap-experience-features-v2",
            "rows": len(t),
            "experience_manifest_sha256": sha(inputs / "manifest.json"),
            "backbone_sha256": identity,
            "checkpoint": m["config"]["checkpoint"],
            "norm_sha256": m["config"]["norm_sha256"],
            "conditioned": False,
            "prompt_field": "stage_prompt",
            "dagger_prompt_source": "recorded_stage mapping with explicit stage_filled audit",
            "feature_sha256": sha(out / "features.npy"),
            "frame_identity_sha256": sha(out / "frame_identity.parquet"),
            "source_commit": COMMIT,
            "batch": bs,
            "workers": 8,
            "scope": "full349-episode-shard",
            "runner_sha256": sha(__file__),
            "code_snapshot_sha256": code_hash(),
        }
        put(out / "manifest.json", manifest)
        stats.update(status="PASSED", rows=len(t), feature_sha256=manifest["feature_sha256"])
        put(out / "report.json", stats)
        (out / "_SUCCESS").write_text(sha(out / "manifest.json"))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "bench", "extract"])
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--rank", type=int, default=0)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare()
    else:
        extract(a)
