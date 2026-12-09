"""Read published scalar labels and bind immutable caches to Local LeRobot releases."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.training.recap import VALUE_INDEX
from openpi.training.recap import digest
from openpi.training.recap import published_tree
from openpi.training.recap import verify_v1

LOCAL_FORMAT = "local-recap-lerobot-v1"
DEFAULT_ROOT = "/mnt/data/train_platform/datasets/tomato_sharpa/normal/dagger/RECAP/local/2.0s/v1-20261209"


def local_rows(root):
    """Metadata/numeric audit only; observation loading stays with LeRobotDataset."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("local_recap_format") != LOCAL_FORMAT or info["fps"] != 30:
        raise ValueError("Expected standard 30Hz Local RECAP")
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    if len({e["source_episode_uid"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate Local RECAP UID")
    for ep in episodes:
        i = ep["episode_index"]
        path = root / info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
        yield ep, pq.read_table(path)


def scalar_feedback(root):
    """Consume stored scalar fields directly, without reaggregating source slots."""
    root = Path(root)
    tables = []
    for ep, table in local_rows(root):
        label = np.asarray(table["quality_label"], np.float32)
        known = np.asarray(table["quality_known"], bool)
        conflict = np.asarray(table["quality_conflict"], bool)
        n = len(table)
        if (
            n != ep["length"]
            or not np.isin(label[known], [0, 1]).all()
            or not np.isnan(label[~known]).all()
            or np.any(conflict & known)
        ):
            raise ValueError("Invalid published scalar quality supervision")
        tables.append(
            pa.table(
                {
                    "episode_uid": [ep["source_episode_uid"]] * n,
                    "source_frame_index": table["source_frame_index"],
                    "source_timestamp": table["source_timestamp_ns"],
                    "quality_label": pa.array(label, mask=~known),
                    "quality_known": known,
                    "quality_conflict": conflict,
                }
            )
        )
    table = pa.concat_tables(tables)
    keys = list(zip(table["episode_uid"].to_pylist(), table["source_frame_index"].to_pylist(), strict=True))
    lookup = {k: i for i, k in enumerate(keys)}
    index = pq.read_table(root / VALUE_INDEX, columns=["episode_uid", "source_frame_index"])
    order = list(zip(index["episode_uid"].to_pylist(), index["source_frame_index"].to_pylist(), strict=True))
    if len(lookup) != len(keys) or len(order) != len(keys) or set(order) != set(keys):
        raise ValueError("Local scalar feedback frame coverage differs")
    return table.take(pa.array([lookup[k] for k in order], type=pa.int64()))


def bind_features(root, cache, output):
    """New metadata view; never edit/copy original features or published data."""
    from openpi.training.recap_head import load_features
    from openpi.training.recap_inputs import CAMERAS

    root, cache, output = Path(root).resolve(), Path(cache).resolve(), Path(output).absolute()
    if output.exists() or (
        output.resolve().is_relative_to(published_tree(root)) or output.resolve().is_relative_to(cache)
    ):
        raise ValueError("Binding must be new and outside published data")
    fingerprint = verify_v1(root)
    x, uids, frames, metadata = load_features(cache)
    if metadata.get("scope") != "full-v1" or metadata.get("cache_binding_sha256"):
        raise ValueError("Bind an original full observation cache")
    cache_proof = json.loads((cache / "source_proof.json").read_text())
    keys = list(zip(uids.tolist(), frames.tolist(), strict=True))
    lookup = {key: i for i, key in enumerate(keys)}
    index = pq.read_table(root / VALUE_INDEX)
    index_keys = list(zip(index["episode_uid"].to_pylist(), index["source_frame_index"].to_pylist(), strict=True))
    if keys != index_keys:
        raise ValueError("Cache and release UID/frame order differ")
    lineage = json.loads((root / "lineage/source_mapping.json").read_text())["episodes"]
    tasks = {t["task_index"]: t["task"] for t in map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())}
    info = json.loads((root / "meta/info.json").read_text())
    seen, verified = set(), set()

    def source_file(path):
        path = Path(path)
        if str(path) not in cache_proof:
            raise ValueError("Release input was not part of the cached source proof")
        if path not in verified:
            if digest(path) != cache_proof[str(path)]["sha256"]:
                raise ValueError("Cached source input changed")
            verified.add(path)

    for ep, table in local_rows(root):
        uid, i = ep["source_episode_uid"], ep["episode_index"]
        source = lineage[uid]
        original_root = Path(source["dataset"])
        path = original_root / source["parquet"]
        source_file(path)
        original = pq.read_table(path)
        n = len(table)
        row_frames = table["source_frame_index"].to_pylist()
        if row_frames != list(range(n)) or n != source["frames"]:
            raise ValueError("Local source frame sequence changed")
        positions = [lookup[(uid, f)] for f in row_frames]
        for field in ("observation.state", "action", "source_timestamp_ns"):
            if not table[field].equals(original[field]):
                raise ValueError(f"Local source values changed: {field}")
        if table["source_timestamp_ns"].to_pylist() != index["source_timestamp"].take(positions).to_pylist():
            raise ValueError("Local source clocks changed")
        if [tasks[t] for t in table["task_index"].to_pylist()] != index["task_prompt"].take(positions).to_pylist():
            raise ValueError("Local task prompts changed")
        available = np.ones((n, 4), bool)
        for field in ("observation.interaction_available", "observation.interaction_valid"):
            if field in original.column_names:
                available[:, 3] = np.asarray(original[field])
                break
        if not np.array_equal(available, np.asarray(table["observation.image_available"].to_pylist())):
            raise ValueError("Local image masks changed")
        original_info = json.loads((original_root / "meta/info.json").read_text())
        for key in metadata["model_spec"]["model"]["image_keys"]:
            names = [name for name in CAMERAS[key] if name in original_info["features"]]
            if len(names) != 1:
                raise ValueError("Ambiguous original camera")
            name = names[0]
            original_video = original_root / original_info["video_path"].format(
                episode_chunk=source["episode_index"] // original_info.get("chunks_size", 1000),
                episode_index=source["episode_index"],
                video_key=name,
            )
            local_name = {
                "base_0_rgb": "head",
                "left_wrist_0_rgb": "wrist_left",
                "right_wrist_0_rgb": "wrist_right",
                "interaction_0_rgb": "interaction",
            }[key]
            local_video = root / info["video_path"].format(
                episode_chunk=i // info["chunks_size"], episode_index=i, video_key="observation.images." + local_name
            )
            if local_video.resolve() != original_video.resolve():
                raise ValueError("Local camera mapping changed")
            source_file(original_video)
        for f in row_frames:
            if (uid, f) in seen:
                raise ValueError("Duplicate Local frame")
            seen.add((uid, f))
    if seen != set(keys):
        raise ValueError("Local release omits cache rows")
    output.mkdir(parents=True)
    binding = {
        "schema": "recap-cache-binding-v1",
        "published_root": str(root),
        "source_manifest_sha256": fingerprint,
        "original_cache": str(cache),
        "original_metadata_sha256": digest(cache / "metadata.json"),
        "original_source_manifest_sha256": metadata["source_manifest_sha256"],
        "feature_sha256": metadata["feature_sha256"],
        "rows": len(x),
        "verified_source_files": len(verified),
        "observation_inputs_identical": True,
    }
    (output / "binding.json").write_text(json.dumps(binding, indent=2))
    view = {"schema": "recap-observation-features-view-v1", "binding_sha256": digest(output / "binding.json")}
    (output / "metadata.json").write_text(json.dumps(view, indent=2))
    (output / "_SUCCESS").write_text(json.dumps({"metadata_sha256": digest(output / "metadata.json")}))
    return binding
