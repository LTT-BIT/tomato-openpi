"""Explicit Sharpa demo/DAgger BC contract, canonical vectors and masked windows."""

from collections import OrderedDict
from dataclasses import dataclass
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import datasets
import numpy as np
import pyarrow.parquet as pq

from openpi import transforms
from openpi.policies.fr3_sharpa_multimodal_policy import SOURCE_ACTION_NAMES
from openpi.policies.fr3_sharpa_multimodal_policy import SOURCE_STATE_NAMES
from openpi.policies.fr3_sharpa_policy import Fr3SharpaInputs
from openpi.policies.fr3_sharpa_policy import _parse_image
from openpi.policies.fr3_sharpa_protocol import ORDER
from openpi.shared import normalize
from openpi.shared.local_storage import new_artifact_directory
from openpi.subtasks.rgb100 import IMAGE_KEYS
from openpi.training import config as cfg
from openpi.training import sampling
from openpi.training.dataset_collection import collection_layout

VERSION = "sharpa_demo_dagger_bc_v1"
PARTS = (7, 22, 7, 22)
CAMERAS = (
    "observation.images.cam0",
    "observation.images.cam2",
    "observation.images.cam1",
    "observation.images.interaction",
)
NAMED_CAMERAS = (
    "observation.images.head",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
    "observation.images.interaction",
)
MASK_KEYS = (
    "dagger.action_mask",
    "dagger.action_weight",
    "dagger.max_horizon",
    "dagger.clean_segment_id",
    "dagger.segment_id",
    "dagger.excluded",
    "source_timestamp_ns",
    "coarse_stage_index",
)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root, *, videos=False):
    folders = ("meta", "data", "annotations", "processing") + (("videos",) if videos else ())
    files = [p for folder in folders for p in (root / folder).rglob("*") if p.is_file()]
    files += [p for p in (root / "stage_annotations.json", root / "checksums.sha256") if p.is_file()]
    from openpi.training.frame_cache import source_video_sha256

    return {
        p.relative_to(root).as_posix(): (source_video_sha256(p) if p.is_relative_to(root / "videos") else digest(p))
        for p in sorted(set(files))
    }


def canonical_vectors(info, state, action):
    features = info["features"]
    sn, an = features["observation.state"].get("names"), features["action"].get("names")
    if sn == list(SOURCE_STATE_NAMES) and an == list(SOURCE_ACTION_NAMES):
        state = np.concatenate([state[..., :7], state[..., 28:50], state[..., 14:21], state[..., 72:94]], axis=-1)
        action = np.concatenate([action[..., :7], action[..., 14:36], action[..., 7:14], action[..., 36:58]], axis=-1)
    elif sn != list(ORDER) or an != list(ORDER):
        raise ValueError("BC sources require reviewed named converter116/58 or canonical58 joint layouts")
    if state.shape[-1] != 58 or action.shape[-1] != 58 or not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Expected finite canonical58 state and actual commanded actions")
    return state.astype(np.float32), action.astype(np.float32)


def episode_protocol(root, episode):
    path = root / f"processing/episode_{episode:06d}/platform_protocol.json"
    return read(path if path.exists() else root / "meta/platform_protocol.json")


def source_cameras(info, views):
    """Resolve one explicit camera naming scheme in model order; never infer left/right."""
    features = info["features"]
    schemes = [keys for keys in (CAMERAS, NAMED_CAMERAS) if all(k in features for k in keys[:3])]
    if len(schemes) != 1:
        raise ValueError("Missing or ambiguous RGB camera naming scheme")
    keys = schemes[0][:views]
    if any(features.get(k, {}).get("dtype") != "video" for k in keys):
        raise ValueError("Missing required RGB video stream")
    return keys


def verify_bc_package(root):
    lines = (root / "checksums.sha256").read_text().splitlines()
    listed = {}
    for line in lines:
        sha, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or name in listed or digest(path) != sha:
            raise ValueError("DAgger package checksum/path mismatch")
        listed[name] = sha
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "checksums.sha256"}
    if set(listed) != actual:
        raise ValueError("DAgger package checksum inventory is incomplete")


ALIGNED_PROFILE = "dagger_aligned_v1"
ALIGNED_KEYS = (
    "dagger.action_mask",
    "dagger.action_weight",
    "dagger.max_horizon",
    "dagger.excluded",
    "source_timestamp_ns",
    "dagger.boundary",
    "dagger.intervention_id",
    "dagger.reason_id",
    "dagger.ownership",
    "dagger.training_stage_id",
    "dagger.training_stage_known",
    "dagger.prompt_source",
)


def expand_bc_roots(roots):
    """Freeze selected BC delivery trees now; never rescan them during training."""
    result = []
    for value in roots:
        root = Path(value).expanduser().resolve(strict=True)
        candidates = (
            [root / "meta/info.json"] if (root / "meta/info.json").is_file() else sorted(root.rglob("meta/info.json"))
        )
        found = []
        for path in candidates:
            info = read(path)
            dataset_root = path.parent.parent
            if info.get("output_profile") == ALIGNED_PROFILE:
                if info.get("variant") != "BC":
                    continue
            else:
                protocols = list((dataset_root / "processing").glob("episode_*/platform_protocol.json"))
                if (dataset_root / "meta/platform_protocol.json").is_file():
                    protocols.append(dataset_root / "meta/platform_protocol.json")
                if not any(
                    read(p).get("schema") == "sharpa.dagger.export.v1" and read(p).get("purpose") == "bc"
                    for p in protocols
                ):
                    continue
            found.append(dataset_root.resolve())
        if not found:
            raise ValueError(f"No BC datasets in selected delivery: {root}")
        result.extend(found)
    if len(set(result)) != len(result):
        raise ValueError("Duplicate BC dataset selection")
    return result


def aligned_protocol(root, info):
    protocol = read(root / "meta/platform_protocol.json")
    if (
        info.get("variant") != "BC"
        or info.get("selection_profile") != "reason-recap-v2"
        or protocol.get("profile") != ALIGNED_PROFILE
        or protocol.get("variant") != "BC"
        or protocol.get("selection_profile") != "reason-recap-v2"
        or protocol.get("action_basis") != "absolute_joint_position"
        or protocol.get("body_parts") != list(PARTS)
    ):
        raise ValueError(
            "Expected reason-recap-v2 BC delivery with absolute canonical58 actions; normal/RECAP are separate"
        )
    lineage = read(root / "processing/lineage.json")
    if read(root / "_SUCCESS").get("lineage_sha256") != digest(root / "processing/lineage.json"):
        raise ValueError("BC completion/lineage proof changed")
    if lineage.get("variant") != "BC" or not lineage.get("parent_checksums_sha256"):
        raise ValueError("BC delivery lacks parent lineage")
    return protocol


def aligned_prompts(root, episode, table, tasks):
    provenance = read(root / f"processing/episode_{episode:06d}.json")
    rows = provenance.get("parent_rows", [])
    if (
        not provenance.get("source_episode_uid")
        or not provenance.get("correction_uid")
        or type(provenance.get("intervention_id")) is not int
        or provenance["intervention_id"] < 1
        or len(rows) != len(table["action"])
        or any(type(i) is not int or i < 0 for i in rows)
    ):
        raise ValueError("BC correction source mapping is missing or discontinuous")
    reason = provenance.get("reason_code")
    mapping = provenance.get("reason_stage_map", {})
    stage = mapping.get(reason)
    stages = {"harvest": 1, "pickup": 2, "adjust": 3, "return": 4}
    match = re.fullmatch(r"F([0-9]{2})_[A-Za-z0-9_]+", reason or "")
    if not match or int(match[1]) in (0, 4) or stage not in stages:
        raise ValueError("Unlabelled/F04/disabled corrections cannot be BC expert supervision")
    target = provenance.get("correction_subtask")
    if target not in (None, stage):
        raise ValueError("BC correction target disagrees with reason mapping")
    expected_source = 2 if target is None else 1
    if provenance.get("annotation_source") != ("task_goal" if target is None else "operator_reason_mapping"):
        raise ValueError("BC annotation source disagrees with correction target")
    ids = np.asarray(table["dagger.intervention_id"])
    reasons = np.asarray(table["dagger.reason_id"])
    owners = np.asarray(table["dagger.ownership"])
    mask = np.asarray(table["dagger.action_mask"], bool)
    if (
        ids.shape != (len(rows),)
        or np.any(ids != provenance["intervention_id"])
        or reasons.shape != ids.shape
        or np.any(reasons != int(match[1]))
        or owners.shape != (len(rows), 4)
        or np.any(mask & ~np.repeat(owners == 2, PARTS, axis=1))
    ):
        raise ValueError("BC supervision must belong to the labelled human intervention")
    for key, expected in (
        ("dagger.training_stage_id", stages[target] if target else 0),
        ("dagger.training_stage_known", target is not None),
        ("dagger.prompt_source", expected_source),
    ):
        values = np.asarray(table[key])
        if values.shape != ids.shape or np.any(values != expected):
            raise ValueError("BC training label provenance disagrees with correction target")
    prompts = np.asarray([tasks[int(i)] for i in table["task_index"]], dtype=object)
    if any(not isinstance(t, str) or not t.strip() or not t.isascii() for t in prompts):
        raise ValueError("Expected a nonempty English source Prompt for Pi0.5")
    if any(t != provenance.get("correction_prompt") for t in prompts):
        raise ValueError("BC effective task_index and correction Prompt disagree")
    return prompts, provenance


def correction_boundaries(table, provenance):
    """Validate source-piece coverage and return hard action-window boundaries."""
    count = len(table["action"])
    boundaries = np.zeros(count, dtype=bool)
    rows = provenance["parent_rows"]
    unit = provenance.get("bc_episode_unit")
    if unit is None:
        if "bc_source_segments" in provenance or np.any(np.diff(rows) != 1):
            raise ValueError("BC source mapping requires explicit complete-intervention segments")
        return boundaries
    if unit != "complete_intervention_v1":
        raise ValueError("Unknown BC episode unit")
    if provenance["correction_uid"] != f"{provenance['source_episode_uid']}:{provenance['intervention_id']}":
        raise ValueError("BC complete-intervention identity mismatch")
    segments = provenance.get("bc_source_segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("Missing BC complete-intervention segments")
    offset, parents = 0, []
    stamps = np.asarray(table["source_timestamp_ns"])
    for segment in segments:
        start, stop = segment.get("output_start"), segment.get("output_end")
        parent_rows = segment.get("parent_rows")
        if (
            type(start) is not int
            or type(stop) is not int
            or start != offset
            or not start < stop <= count
            or type(segment.get("parent_episode_index")) is not int
            or segment["parent_episode_index"] < 0
            or not isinstance(parent_rows, list)
            or len(parent_rows) != stop - start
            or any(type(i) is not int or i < 0 for i in parent_rows)
            or np.any(np.diff(parent_rows) != 1)
        ):
            raise ValueError("Invalid BC source segment coverage/mapping")
        for key in ("dagger.boundary", "dagger.normal_segment_id"):
            if key in table and len(set(table[key][start:stop])) != 1:
                raise ValueError("BC source segment crosses a control/normal boundary")
        if np.any(np.diff(stamps[start:stop]) > 50_000_000):
            raise ValueError("BC source segment crosses a source-clock gap")
        boundaries[stop - 1] = True
        parents.extend(parent_rows)
        offset = stop
    if offset != count or parents != rows:
        raise ValueError("Incomplete BC source segment coverage/mapping")
    return boundaries


def stage_prompts(root, episode, count, tasks, task_ids, role):
    paths = (
        root / f"annotations/subtasks/coarse/episode_{episode:06d}.json",
        root / f"annotations/episode_{episode:06d}.json",
        root / "stage_annotations.json",
    )
    path = next((p for p in paths if p.exists() and "segments" in read(p)), None)
    if path is None:
        raise ValueError("Stage-mode BC mixing requires explicit source coarse annotations")
    document = read(path)
    output = np.empty(count, dtype=object)
    cursor = 0
    for row in document["segments"]:
        start, stop, text = row["start_frame"], row["end_frame"], row["text"]
        if type(start) is not int or type(stop) is not int or start != cursor or not start < stop <= count:
            raise ValueError("Coarse stages must continuously cover the episode")
        if not isinstance(text, str) or not text.isascii() or not text.strip():
            raise ValueError("Expected a nonempty English source Prompt")
        if role == "demo" and row.get("reviewed") is not True:
            raise ValueError("Demonstration stages must be reviewed before publication")
        output[start:stop] = text
        cursor = stop
    if cursor != count:
        raise ValueError("Incomplete coarse-stage annotation")
    if role == "bc" and any(tasks[int(i)] != text for i, text in zip(task_ids, output, strict=True)):
        raise ValueError("DAgger effective coarse annotations and task_index disagree")
    return output


class BcDataset:
    """Select eligible starts; construct windows before canonical normalization and image transforms."""

    def __init__(self, data, horizon, *, verify=False):
        self.data, self.horizon = data, horizon
        self.layout = collection_layout([s.root for s in data.lerobot_datasets])
        self.roles = data.source_roles
        if len(self.roles) != len(self.layout) or set(self.roles) != {"demo", "bc"}:
            raise ValueError("Explicit demo and bc source roles required")
        self.episodes = []
        self._tables = OrderedDict()
        self._readers = {}
        self.cameras = []
        ids, positions = [], []
        self.report = []
        delivered_frames = set()
        for si, (item, role) in enumerate(zip(self.layout, self.roles, strict=True)):
            root, info = Path(item["root"]), item["info"]
            if info.get("codebase_version") != "v2.1" or info["fps"] != 30:
                raise ValueError("BC mixing requires LeRobot v2.1 at 30Hz")
            cameras = source_cameras(info, data.video_views)
            self.cameras.append(cameras)
            if role == "bc" and verify:
                verify_bc_package(root)
            has_masks = any(k.startswith("dagger.") for k in info["features"])
            if role == "demo" and has_masks:
                raise ValueError("Masked DAgger data cannot be relabeled as ordinary demonstration")
            tasks = {
                r["task_index"]: r["task"]
                for r in map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())
            }
            aligned = role == "bc" and info.get("output_profile") == ALIGNED_PROFILE
            if aligned:
                aligned_protocol(root, info)
            accepted = 0
            reasons, prompt_sources, source_uids, corrections = set(), set(), set(), set()
            for row in sorted(item["episodes"], key=lambda r: r["episode_index"]):
                ep = row["episode_index"]
                path = root / info["data_path"].format(
                    episode_chunk=ep // info.get("chunks_size", 1000), episode_index=ep
                )
                ei = len(self.episodes)
                self.episodes.append((si, ep, path, row["length"], role, tasks))
                for camera in cameras:
                    video = root / info["video_path"].format(
                        episode_chunk=ep // info.get("chunks_size", 1000), episode_index=ep, video_key=camera
                    )
                    if not video.is_file():
                        raise FileNotFoundError(f"Missing training RGB video: {video}")
                table = self._table(ei)
                eligible = np.flatnonzero(np.any(table["weights"] > 0, axis=1))
                if aligned:
                    provenance = table["provenance"]
                    reasons.add(provenance["reason_code"])
                    prompt_sources.add(provenance["annotation_source"])
                    source_uids.add(provenance["source_episode_uid"])
                    corrections.add(provenance["correction_uid"])
                    for stamp in table["stamps"][eligible]:
                        identity = (provenance["source_episode_uid"], int(stamp))
                        if identity in delivered_frames:
                            raise ValueError("Duplicate BC source frames across selected packages")
                        delivered_frames.add(identity)
                accepted += len(eligible)
                ids.extend((item["mapping"][ep], int(i)) for i in eligible)
                positions.extend((ei, int(i)) for i in eligible)
            if not accepted:
                raise ValueError("Every mixing source must contain eligible supervised starts")
            self.report.append(
                {
                    "root": str(root),
                    "role": role,
                    "episodes": len(item["episodes"]),
                    "eligible_starts": accepted,
                    "profile": ALIGNED_PROFILE if aligned else "legacy",
                    "fps": info["fps"],
                    "reasons": sorted(reasons),
                    "prompt_sources": sorted(prompt_sources),
                    "source_recordings": len(source_uids),
                    "corrections": len(corrections),
                    "source_cameras": list(cameras),
                }
            )
        self.positions = np.asarray(positions, dtype=np.int64)
        self.frame_ids = np.asarray(ids, dtype=np.int64)
        self.hf_dataset = datasets.Dataset.from_dict(
            {"episode_index": self.frame_ids[:, 0], "frame_index": self.frame_ids[:, 1]}
        )

    def _table(self, index):
        if index in self._tables:
            self._tables.move_to_end(index)
            return self._tables[index]
        si, episode, path, length, role, tasks = self.episodes[index]
        root, info = Path(self.layout[si]["root"]), self.layout[si]["info"]
        columns = ["observation.state", "action", "frame_index", "episode_index", "task_index"]
        aligned = role == "bc" and info.get("output_profile") == ALIGNED_PROFILE
        if aligned:
            aligned_protocol(root, info)
            columns += list(ALIGNED_KEYS)
            if "dagger.normal_segment_id" in info["features"]:
                columns.append("dagger.normal_segment_id")
        elif role == "bc":
            columns += list(MASK_KEYS)
            protocol = episode_protocol(root, episode)
            if (
                protocol.get("schema") != "sharpa.dagger.export.v1"
                or protocol.get("purpose") != "bc"
                or protocol.get("numeric_only") is not False
            ):
                raise ValueError("Only certified RGB DAgger BC exports are accepted; RECAP is separate")
            if protocol.get("group_dimensions") != list(PARTS) or protocol.get("group_order") != [
                "left_arm",
                "left_hand",
                "right_arm",
                "right_hand",
            ]:
                raise ValueError("DAgger body-part order differs from canonical58")
            if protocol.get("format_certification", {}).get("status") != "PASSED":
                raise ValueError("BC source lacks successful MCAP format certification")
            if protocol.get("action_basis") != {"arms": "gateway_validated_target", "hands": "sdk_submitted_target"}:
                raise ValueError("DAgger action targets must be absolute commanded positions")
        availability = ("observation.interaction_available", "observation.interaction_valid")
        columns += [key for key in availability if role == "bc" and key in info["features"]]
        table = pq.read_table(path, columns=columns).to_pydict()
        if (
            len(table["action"]) != length
            or table["frame_index"] != list(range(length))
            or set(table["episode_index"]) != {episode}
        ):
            raise ValueError("Episode metadata/frame identity mismatch")
        state, action = canonical_vectors(info, np.asarray(table["observation.state"]), np.asarray(table["action"]))
        provenance = None
        if aligned:
            prompts, provenance = aligned_prompts(root, episode, table, tasks)
        else:
            prompts = stage_prompts(root, episode, length, tasks, table["task_index"], role)
        weights = np.ones((length, 58), dtype=np.float32)
        limits = np.minimum(np.arange(length, 0, -1)[:, None], self.horizon) * np.ones((1, 58), dtype=np.int64)
        if role == "bc":
            mask = np.asarray(table["dagger.action_mask"])
            weights = np.asarray(table["dagger.action_weight"], dtype=np.float32)
            maximum = np.asarray(table["dagger.max_horizon"])
            excluded = np.asarray(table["dagger.excluded"])
            stamps = np.asarray(table["source_timestamp_ns"])
            if (
                mask.shape != (length, 58)
                or mask.dtype != bool
                or weights.shape != mask.shape
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
            ):
                raise ValueError("Invalid DAgger action mask/weights")
            if (
                maximum.shape != (length, 4)
                or maximum.dtype.kind not in "iu"
                or np.any(maximum < 0)
                or np.any(maximum > length)
                or excluded.dtype != bool
            ):
                raise ValueError("Invalid DAgger per-part horizon/excluded flags")
            if stamps.dtype.kind not in "iu":
                raise ValueError("DAgger source timestamps must be integer nanoseconds")
            if np.any((weights > 0) != mask) or np.any(excluded != ~mask.any(axis=1)) or np.any(np.diff(stamps) <= 0):
                raise ValueError("Inconsistent supervision masks or source clock")
            limits = np.minimum(limits, np.repeat(maximum, PARTS, axis=1))
            # Independently cap the supplied bound at cleaning, intervention, stage and clock boundaries.
            boundaries = np.zeros(length, dtype=bool)
            if aligned:
                boundaries |= correction_boundaries(table, provenance)
            boundaries[-1] = True
            for key in (
                ("dagger.boundary", "dagger.intervention_id", "dagger.training_stage_id", "task_index")
                + (("dagger.normal_segment_id",) if "dagger.normal_segment_id" in table else ())
                if aligned
                else ("dagger.clean_segment_id", "dagger.segment_id", "coarse_stage_index")
            ):
                values = np.asarray(table[key])
                boundaries[:-1] |= values[1:] != values[:-1]
            boundaries[:-1] |= np.diff(stamps) > 50_000_000
            remaining = np.zeros(58, dtype=np.int64)
            for i in range(length - 1, -1, -1):
                if boundaries[i]:
                    remaining[:] = 0
                remaining = np.where(mask[i], remaining + 1, 0)
                limits[i] = np.minimum(limits[i], remaining)
            if np.any(mask & (limits == 0)):
                raise ValueError("Positive supervision has zero valid horizon")
        result = {"state": state, "action": action, "weights": weights, "limits": limits, "prompt": prompts}
        for key in availability:
            if key in table:
                result[key] = table[key]
        if aligned:
            result.update(provenance=provenance, stamps=stamps)
        self._tables[index] = result
        if len(self._tables) > 32:
            self._tables.popitem(last=False)
        return result

    def __len__(self):
        return len(self.positions)

    def vectors(self, index):
        ei, start = map(int, self.positions[index])
        table = self._table(ei)
        count = min(self.horizon, len(table["state"]) - start)
        actions, weights = np.zeros((self.horizon, 58), np.float32), np.zeros((self.horizon, 58), np.float32)
        actions[:count] = table["action"][start : start + count]
        weights[:count] = table["weights"][start : start + count] * (np.arange(count)[:, None] < table["limits"][start])
        if self.data.delta_arms:
            for segment in (slice(0, 7), slice(29, 36)):
                actions[:, segment] -= table["state"][start, segment]
        actions[weights == 0] = 0
        return {
            "observation.state": table["state"][start].copy(),
            "action": actions,
            "bc_action_weight": weights,
            "prompt": self.data.global_prompt or table["prompt"][start],
        }

    def __getitem__(self, index):
        ei, start = map(int, self.positions[index])
        si, episode, _, _, role, _ = self.episodes[ei]
        info = self.layout[si]["info"]
        if role == "bc" and info.get("output_profile") == ALIGNED_PROFILE:
            # The BC adapter owns vectors/statistics. LeRobot's aggregate_stats guesses
            # image shapes from any key containing "image", including scalar DAgger flags.
            # Read original RGB with the identical PyAV path, without loading unused stats.
            from openpi.training.frame_cache import _PyAVReader

            if si not in self._readers:
                self._readers[si] = _PyAVReader()
            root = Path(self.layout[si]["root"])
            sample = self.vectors(index)
            for canonical, actual in zip(CAMERAS[: self.data.video_views], self.cameras[si], strict=True):
                path = root / info["video_path"].format(
                    episode_chunk=episode // info.get("chunks_size", 1000), episode_index=episode, video_key=actual
                )
                frames = self._readers[si].read(path, [float(np.float32(start / info["fps"]))], 1e-4)
                if frames is None:
                    raise ValueError(f"Cannot decode exact BC RGB frame {start}: {path}")
                sample[canonical] = frames.squeeze(0)
            table = self._table(ei)
            sample["observation.interaction_available"] = np.asarray(
                next(
                    (
                        table[k][start]
                        for k in ("observation.interaction_available", "observation.interaction_valid")
                        if k in table
                    ),
                    True,
                ),
                dtype=bool,
            ).reshape(())
            return sample
        if si not in self._readers:
            from openpi.training.frame_cache import CachedLeRobotDataset

            spec = self.data.lerobot_datasets[si]
            self._readers[si] = CachedLeRobotDataset(
                spec.repo_id,
                root=spec.root,
                video_backend="pyav",
                cache_root=os.environ.get("PI05_RGB_FRAME_CACHE"),
                reuse_pyav=True,
            )
            if self.data.video_views == 3:
                meta = self._readers[si].meta
                meta.info = {**meta.info, "features": {k: v for k, v in meta.features.items() if k != CAMERAS[3]}}
        offset = sum(row["length"] for row in self.layout[si]["episodes"] if row["episode_index"] < episode)
        sample = dict(self._readers[si][offset + start])
        for canonical, actual in zip(CAMERAS[: self.data.video_views], self.cameras[si], strict=True):
            if actual != canonical:
                sample[canonical] = sample.pop(actual)
        sample.update(self.vectors(index))
        # Exported ROI is present even when its localization quality is low.
        sample["observation.interaction_available"] = np.asarray(
            sample.get("observation.interaction_available", sample.get("observation.interaction_valid", True)),
            dtype=bool,
        ).reshape(())
        return sample

    def source_identity(self):
        return {
            "version": VERSION,
            "repo_id": self.data.repo_id,
            "sources": [{**r, "files": inventory(Path(r["root"]), videos=True)} for r in self.report],
        }, self.frame_ids


@dataclass(frozen=True)
class BcInputs:
    model_type: object
    video_views: int

    def __call__(self, data):
        result = Fr3SharpaInputs(self.model_type)(data)
        if self.video_views == 4:
            result["image"][IMAGE_KEYS[3]] = _parse_image(data["observation/interaction_image"])
            result["image_mask"][IMAGE_KEYS[3]] = np.asarray(data["observation/interaction_available"], dtype=bool)
        return result


@dataclass(frozen=True)
class BcView(cfg.DataConfig):
    dagger_bc: bool = True
    source_roles: tuple[str, ...] = ()
    video_views: int = 4
    delta_arms: bool = True
    global_prompt: str | None = None
    bc_asset_dir: str = ""
    bc_metadata_sha256: str = ""
    bc_initialization: str = ""
    bc_initialization_sha256: str = ""

    def save_extra_assets(self, destination):
        directory = Path(self.bc_asset_dir)
        if digest(directory / "norm_metadata.json") != self.bc_metadata_sha256:
            raise ValueError("BC statistics audit changed during training")
        if read(directory / "norm_metadata.json")["norm_sha256"] != digest(Path(destination) / "norm_stats.json"):
            raise ValueError("BC checkpoint statistics mismatch")
        shutil.copyfile(directory / "norm_metadata.json", Path(destination) / "bc_norm_metadata.json")
        if self.bc_initialization:
            if digest(self.bc_initialization) != self.bc_initialization_sha256:
                raise ValueError("专家初始化记录在训练期间改变")
            shutil.copyfile(self.bc_initialization, Path(destination) / "bc_initialization.json")


@dataclass(frozen=True)
class BcDataConfig(cfg.LeRobotFr3SharpaDataConfig):
    expected_demo_episodes: int = 209
    manifest_sha256: str = ""
    initialization: str = ""
    initialization_sha256: str = ""

    def create_vector_transforms(self, model_config):
        mapping = {
            "observation/state": "observation.state",
            "observation/image": CAMERAS[0],
            "observation/left_wrist_image": CAMERAS[1],
            "observation/right_wrist_image": CAMERAS[2],
            "actions": "action",
            "prompt": "prompt",
        }
        if self.base_config.video_views == 4:
            mapping["observation/interaction_image"] = CAMERAS[3]
            mapping["observation/interaction_available"] = "observation.interaction_available"
        return transforms.Group(inputs=[transforms.RepackTransform(mapping)]), transforms.Group(
            inputs=[BcInputs(model_config.model_type, self.base_config.video_views)],
            outputs=[transforms.AbsoluteActions(transforms.make_bool_mask(7, -22, 7, -22))]
            if self.base_config.delta_arms
            else [],
        )

    def create(self, assets_dirs, model_config):
        if type(model_config).__name__ != "Pi0Config" or not model_config.pi05 or model_config.action_dim != 58:
            raise ValueError("BC v1 requires native Pi0.5 canonical58; Paper/FLASH/RECAP need separate adapters")
        if self.extra_delta_transform != self.base_config.delta_arms:
            raise ValueError("BC action semantics must match its frozen manifest")
        if model_config.rtc_max_delay:
            raise ValueError("BC v1 requires RTC=0: partial expert prefixes need independent validation")
        base = super().create(assets_dirs, model_config)
        directory = Path(self.assets.assets_dir or assets_dirs) / self.assets.asset_id
        path = directory / "norm_metadata.json"
        return replace(
            base,
            bc_asset_dir=str(directory),
            bc_metadata_sha256=digest(path) if path.exists() else "",
            bc_initialization=self.initialization,
            bc_initialization_sha256=self.initialization_sha256,
        )

    def contract(self, config):
        return {
            "version": VERSION,
            "manifest_sha256": self.manifest_sha256,
            "horizon": config.model.action_horizon,
            "delta_arms": self.base_config.delta_arms,
            "video_views": self.base_config.video_views,
            "global_prompt": self.base_config.global_prompt,
            "adapter_sha256": digest(__file__),
            **({"expert_norm_sha256": self.expert_initialization()["norm_sha256"]} if self.initialization else {}),
            "sources": [
                {"role": role, "files": inventory(Path(spec.root))}
                for spec, role in zip(self.lerobot_datasets, self.base_config.source_roles, strict=True)
            ],
        }

    def expert_initialization(self):
        from openpi.training.bc_finetune import validate_audit

        return validate_audit(self.initialization, self.initialization_sha256)

    def preflight(self, config, *, require_norm=True):
        if config.model.rtc_max_delay or type(config.model).__name__ != "Pi0Config":
            raise ValueError("BC v1 supports native Pi0.5 with RTC=0")
        if self.initialization:
            from openpi.training.bc_finetune import ExpertBCWeightLoader

            loader = config.weight_loader
            if (
                not isinstance(loader, ExpertBCWeightLoader)
                or loader.audit_path != self.initialization
                or loader.audit_sha256 != self.initialization_sha256
            ):
                raise ValueError("专家权重加载器与归一化初始化记录不一致")
        data = self.create(config.assets_dirs, config.model)
        source = BcDataset(data, config.model.action_horizon, verify=True)
        demos = sum(row["episodes"] for row in source.report if row["role"] == "demo")
        if demos != self.expected_demo_episodes:
            raise ValueError(f"Expected {self.expected_demo_episodes} demonstration episodes, found {demos}")
        result = {"version": VERSION, "sources": source.report, "training_frames": len(source), "demo_episodes": demos}
        if config.sampling_mode not in sampling.GROUPED_MODES:
            raise ValueError("BC mixing requires explicit grouped sampling")
        probabilities, _ = sampling.group_partitions(source.frame_ids[:, 0], config.sampling_groups)
        result["sampling_probabilities"] = probabilities.tolist()
        if require_norm:
            self.validate_normalization(config, result)
        return result

    def validate_normalization(self, config, result):
        directory = Path(self.assets.assets_dir or config.assets_dirs) / self.assets.asset_id
        metadata = read(directory / "norm_metadata.json")
        if metadata["contract"] != self.contract(config) or metadata["norm_sha256"] != digest(
            directory / "norm_stats.json"
        ):
            raise ValueError("BC normalization contract changed; compute independent statistics")
        for stats in normalize.load(directory).values():
            for field in ("mean", "std", "q01", "q99"):
                if np.asarray(getattr(stats, field)).shape != (58,) or not np.isfinite(getattr(stats, field)).all():
                    raise ValueError("Invalid BC canonical58 normalization")
        result.update(norm_provenance="verified", norm_stats_path=str(directory / "norm_stats.json"))
        if self.initialization:
            audit = self.expert_initialization()
            if digest(directory / "norm_stats.json") != audit["norm_sha256"]:
                raise ValueError("继续加训必须保留专家权重的原归一化, 不能静默重算")
            result["expert_initialization"] = {
                k: audit[k]
                for k in (
                    "params_path",
                    "norm_path",
                    "norm_sha256",
                    "source_lora_merged",
                    "normalization",
                    "optimizer",
                    "global_step",
                )
            }

    def compute_normalization(self, config, *, batch_size=512):
        if batch_size <= 0:
            raise ValueError("Positive statistics batch size required")
        if self.initialization:
            audit = self.expert_initialization()
            source = Path(audit["norm_path"])
            if digest(source) != audit["norm_sha256"]:
                raise ValueError("专家归一化已改变")
            output = Path(self.assets.assets_dir or config.assets_dirs) / self.assets.asset_id
            with new_artifact_directory(output) as staging:
                shutil.copyfile(source, staging / "norm_stats.json")
                metadata = {
                    "contract": self.contract(config),
                    "norm_sha256": audit["norm_sha256"],
                    "statistics_weighting": "preserve expert checkpoint statistics; no recomputation",
                    "expert_initialization": self.initialization_sha256,
                }
                (staging / "norm_metadata.json").write_text(json.dumps(metadata, indent=2))
            return metadata
        source = BcDataset(self.create(config.assets_dirs, config.model), config.model.action_horizon, verify=True)
        stats = {"state": normalize.RunningStats(), "actions": [normalize.RunningStats() for _ in ORDER]}
        counts = np.zeros(58, dtype=np.int64)
        for start in range(0, len(source), batch_size):
            rows = [source.vectors(i) for i in range(start, min(start + batch_size, len(source)))]
            stats["state"].update(np.stack([r["observation.state"] for r in rows]).astype(np.float64))
            actions = np.stack([r["action"] for r in rows]).reshape(-1, 58).astype(np.float64)
            valid = np.stack([r["bc_action_weight"] for r in rows]).reshape(-1, 58) > 0
            for dim, running in enumerate(stats["actions"]):
                values = actions[valid[:, dim], dim : dim + 1]
                if len(values):
                    running.update(values)
                    counts[dim] += len(values)
        columns = [running.get_statistics() for running in stats["actions"]]
        result = {
            "state": stats["state"].get_statistics(),
            "actions": normalize.NormStats(
                **{
                    field: np.concatenate([getattr(column, field) for column in columns])
                    for field in ("mean", "std", "q01", "q99")
                }
            ),
        }
        output = Path(self.assets.assets_dir or config.assets_dirs) / self.assets.asset_id
        with new_artifact_directory(output) as staging:
            normalize.save(staging, result)
            metadata = {
                "contract": self.contract(config),
                "norm_sha256": digest(staging / "norm_stats.json"),
                "action_dimension_count": counts.tolist(),
                "state_count": len(source),
                "statistics_weighting": "each eligible start/window dimension once; sampling/loss weights do not reweight statistics",
            }
            (staging / "norm_metadata.json").write_text(json.dumps(metadata, indent=2))
        return metadata


@dataclass(frozen=True)
class PreserveSupervision:
    transform: object

    def __call__(self, data):
        weights = np.asarray(data["bc_action_weight"], dtype=np.float32)
        result = self.transform(data)
        if result["actions"].shape != weights.shape:
            raise ValueError("BC action weights must match transformed action slots")
        result["actions"] = np.where(weights > 0, result["actions"], 0.0)
        result["bc_action_weight"] = weights
        return result
