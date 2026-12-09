"""Partition full V1 by UID, merge verified GPU shards, and audit full coverage."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from openpi.training.recap import digest
from openpi.training.recap import verify_v1
from openpi.training.recap_features import canonical_hash
from openpi.training.recap_features import checkpoint_identity
from openpi.training.recap_head import load_features
from openpi.training.recap_inputs import V1Reader


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def source_snapshot(reader):
    """Content-changing attributes only: reads may update atime, which is excluded."""
    roots = {s["dataset"]: s["source_manifest_sha256"] for s in reader.sources.values()}
    files = set()
    for name, expected in roots.items():
        root = Path(name).resolve(strict=True)
        manifest = root / "checksums.sha256"
        if digest(manifest) != expected:
            raise ValueError("Full source manifest changed from frozen V1")
        files.add(manifest)
        for line in manifest.read_text().splitlines():
            _, relative = line.split("  ", 1)
            path = root / relative
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("Unsafe published source path")
            files.add(path)
    for item in json.loads((reader.root / "manifest.json").read_text())["files"]:
        files.add(reader.root / item["path"])
    files.update([reader.root / "manifest.json", reader.root / "_SUCCESS"])
    snapshot = {}
    for path in sorted(files):
        st = path.stat()
        snapshot[str(path)] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return snapshot


def prepare(v1, work, *, shards=8, expected_frames=626481):
    reader = V1Reader(v1)
    work = Path(work).absolute()
    try:
        if work.resolve().is_relative_to(reader.root.parent.parent):
            raise ValueError("Work directory must be outside original datasets")
        if len(reader.keys) != expected_frames:
            raise ValueError("V1 frame count differs from requested full extraction")
        counts = Counter(u for u, _ in reader.keys)
        if not 1 <= shards <= len(counts):
            raise ValueError("Shard count must not exceed the number of source recordings")
        groups, loads = [set() for _ in range(shards)], [0] * shards
        for uid, count in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            rank = loads.index(min(loads))
            groups[rank].add(uid)
            loads[rank] += count
        work.mkdir(parents=True, exist_ok=True)
        plan = {
            "schema": "recap-full-cache-job-v1",
            "source_manifest_sha256": reader.fingerprint,
            "frames": expected_frames,
            "recordings": len(counts),
            "shards": [],
        }
        for rank, group in enumerate(groups):
            positions = np.asarray([i for i, (uid, _) in enumerate(reader.keys) if uid in group], np.int64)
            selection = work / f"shard-{rank:02d}-selection.json"
            indices = work / f"shard-{rank:02d}-indices.npy"
            payload = {"keys": [reader.keys[i] for i in positions]}
            if selection.exists() and json.loads(selection.read_text()) != json.loads(json.dumps(payload)):
                raise ValueError("Existing shard selection differs")
            write_json(selection, payload)
            np.save(indices, positions)
            plan["shards"].append(
                {
                    "rank": rank,
                    "rows": len(positions),
                    "uids": sorted(group),
                    "selection": str(selection),
                    "selection_sha256": digest(selection),
                    "indices": str(indices),
                    "indices_sha256": digest(indices),
                    "cache": str(work / f"shard-{rank:02d}"),
                }
            )
        snapshot_path = work / "source-before.json"
        before = source_snapshot(reader)
        if snapshot_path.exists() and json.loads(snapshot_path.read_text()) != before:
            raise ValueError("Original source attributes changed since job preparation")
        write_json(snapshot_path, before)
        plan["source_snapshot_sha256"] = digest(snapshot_path)
        job_path = work / "job.json"
        if job_path.exists() and json.loads(job_path.read_text()) != plan:
            raise ValueError("Prepared full job identity changed")
        write_json(job_path, plan)
        return plan
    finally:
        reader.close()


def merge(v1, work, output, *, params=None):
    work, output = Path(work), Path(output).absolute()
    job = json.loads((work / "job.json").read_text())
    reader = V1Reader(v1)
    try:
        if output.resolve().is_relative_to(reader.root.parent.parent) or (output / "_SUCCESS").exists():
            raise ValueError("Merge needs a new cache outside original datasets")
        if reader.fingerprint != job["source_manifest_sha256"] or len(reader.keys) != job["frames"]:
            raise ValueError("Full V1 job identity changed")
        if digest(work / "source-before.json") != job["source_snapshot_sha256"]:
            raise ValueError("Source snapshot proof changed")
        if source_snapshot(reader) != json.loads((work / "source-before.json").read_text()):
            raise ValueError("Original data changed while features were extracted")
        output.mkdir(parents=True, exist_ok=True)
        coverage = np.zeros(len(reader.keys), bool)
        merged, base, proofs = None, None, {}
        shard_proofs = []
        for shard in job["shards"]:
            if (
                digest(shard["indices"]) != shard["indices_sha256"]
                or digest(shard["selection"]) != shard["selection_sha256"]
            ):
                raise ValueError("Shard plan was altered")
            positions = np.load(shard["indices"], allow_pickle=False)
            x, uids, frames, metadata = load_features(shard["cache"])
            expected = [reader.keys[i] for i in positions]
            if (
                len(x) != shard["rows"]
                or list(zip(uids.tolist(), frames.tolist(), strict=True)) != expected
                or np.any(coverage[positions])
                or metadata["selection_sha256"] != canonical_hash(expected)
            ):
                raise ValueError("Shard coverage/order mismatch or duplicate frames")
            if metadata["source_manifest_sha256"] != reader.fingerprint or metadata.get("scope") != "diagnostic-subset":
                raise ValueError("Shard is not bound to this full V1 job")
            if base is None:
                base = metadata
                merged = np.lib.format.open_memmap(
                    output / "features.npy", mode="w+", dtype=np.float32, shape=(len(reader.keys), x.shape[1])
                )
            for key in ("backbone_sha256", "norm_sha256", "preprocessing_sha256", "model_spec", "batch_size"):
                if metadata[key] != base[key]:
                    raise ValueError("Shard VLA/preprocessing identities differ")
            if x.shape[1] != merged.shape[1]:
                raise ValueError("Shard embedding dimensions differ")
            merged[positions] = x
            merged.flush()
            coverage[positions] = True
            source = json.loads((Path(shard["cache"]) / "source_proof.json").read_text())
            for name, proof in source.items():
                if name in proofs and proofs[name] != proof:
                    raise ValueError("Shard source proofs disagree")
                proofs[name] = proof
            shard_proofs.append(
                {
                    "rank": shard["rank"],
                    "rows": len(x),
                    "metadata_sha256": digest(Path(shard["cache"]) / "metadata.json"),
                    "feature_sha256": metadata["feature_sha256"],
                }
            )
        if not coverage.all():
            raise ValueError("Full cache has omitted V1 rows")
        for path, proof in proofs.items():
            if digest(path) != proof["sha256"]:
                raise ValueError("Original source payload changed")
        if params and checkpoint_identity(params) != base["backbone_sha256"]:
            raise ValueError("Pretrained weights changed")
        np.save(output / "episode_uid.npy", np.asarray([u for u, _ in reader.keys], dtype=str))
        np.save(output / "source_frame_index.npy", np.asarray([f for _, f in reader.keys], dtype=np.int64))
        write_json(output / "source_proof.json", proofs)
        metadata = {k: v for k, v in base.items() if k not in ("files", "feature_sha256")}
        metadata.update(
            scope="full-v1",
            rows=len(reader.keys),
            total_v1_rows=len(reader.keys),
            selection_sha256=canonical_hash(reader.keys),
            extraction_shards=shard_proofs,
        )
        metadata["feature_sha256"] = digest(output / "features.npy")
        metadata["files"] = {
            f: digest(output / f)
            for f in ("features.npy", "episode_uid.npy", "source_frame_index.npy", "source_proof.json")
        }
        write_json(output / "metadata.json", metadata)
        write_json(output / "_SUCCESS", {"metadata_sha256": digest(output / "metadata.json")})
        report = verify(v1, output, expected_frames=job["frames"])
        report.update(
            source_files_unchanged=True,
            source_snapshot_files=len(source_snapshot(reader)),
            shards=shard_proofs,
            pretrained_weights_unchanged=bool(params),
        )
        write_json(output / "integrity-report.json", report)
        return report
    finally:
        reader.close()


def verify(v1, cache, *, expected_frames=626481):
    fingerprint = verify_v1(v1)
    reader = V1Reader(v1)
    try:
        x, uids, frames, metadata = load_features(cache)
        actual = list(zip(uids.tolist(), frames.tolist(), strict=True))
        if (
            len(x) != expected_frames
            or actual != reader.keys
            or metadata["scope"] != "full-v1"
            or metadata["source_manifest_sha256"] != fingerprint
        ):
            raise ValueError("Full cache coverage/order/scope is invalid")
        return {
            "status": "PASSED",
            "frames": len(x),
            "recordings": len(set(uids.tolist())),
            "feature_shape": list(x.shape),
            "dtype": str(x.dtype),
            "all_finite": True,
            "missing_frames": 0,
            "duplicate_frames": 0,
            "row_order_matches_v1": True,
            "source_manifest_sha256": fingerprint,
            "feature_sha256": metadata["feature_sha256"],
            "metadata_sha256": digest(Path(cache) / "metadata.json"),
            "preprocessing_sha256": metadata["preprocessing_sha256"],
            "backbone_sha256": metadata["backbone_sha256"],
            "norm_sha256": metadata["norm_sha256"],
            "scope": metadata["scope"],
            "formal_training_started": False,
        }
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "merge", "verify"])
    parser.add_argument("--v1", required=True)
    parser.add_argument("--work")
    parser.add_argument("--output")
    parser.add_argument("--params")
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--expected-frames", type=int, default=626481)
    args = parser.parse_args()
    if args.command == "prepare":
        if not args.work:
            parser.error("prepare requires --work")
        report = prepare(args.v1, args.work, shards=args.shards, expected_frames=args.expected_frames)
    elif args.command == "merge":
        if not args.work or not args.output:
            parser.error("merge requires --work and --output")
        report = merge(args.v1, args.work, args.output, params=args.params)
    else:
        if not args.output:
            parser.error("verify requires --output")
        report = verify(args.v1, args.output, expected_frames=args.expected_frames)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
