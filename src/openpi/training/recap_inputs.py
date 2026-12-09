"""Read published V1 references and native VLA inputs without rewriting datasets."""

from collections import OrderedDict
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq

from openpi import transforms
from openpi.models import model as model_lib
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies.fr3_sharpa_policy import _parse_image
from openpi.policies.fr3_sharpa_protocol import ORDER
from openpi.shared import normalize
from openpi.training.frame_cache import _PyAVReader
from openpi.training.recap import VALUE_INDEX
from openpi.training.recap import digest
from openpi.training.recap import verify_v1

CAMERAS = {
    "base_0_rgb": ("observation.images.head", "observation.images.cam0"),
    "left_wrist_0_rgb": ("observation.images.wrist_left", "observation.images.cam2"),
    "right_wrist_0_rgb": ("observation.images.wrist_right", "observation.images.cam1"),
    "interaction_0_rgb": ("observation.images.interaction",),
}
CONDITION_PREFIX = "Behavior quality: "


def condition_prompt(prompt, condition):
    """One scalar condition, shared by actor training and inference."""
    if not isinstance(prompt, str) or not prompt.strip() or CONDITION_PREFIX in prompt:
        raise ValueError("Expected a nonempty, unconditioned task prompt")
    if condition is None:
        return prompt
    if not isinstance(condition, int | np.integer | bool) or condition not in (0, 1):
        raise ValueError("Improvement condition must be a known scalar 0 or 1")
    return f"{CONDITION_PREFIX}{'positive' if condition else 'negative'}. {prompt}"


class V1Reader:
    """Source-mapped copies retain original row identities and checksum proofs."""

    def __init__(self, root, *, source_map=None):
        self.root = Path(root).resolve(strict=True)
        self.fingerprint = verify_v1(self.root)
        self.index = pq.read_table(self.root / VALUE_INDEX)
        self.sources = json.loads((self.root / "lineage/source_mapping.json").read_text())["episodes"]
        self.source_map = {Path(k): Path(v).resolve(strict=True) for k, v in (source_map or {}).items()}
        self._tables = OrderedDict()
        self._verified = {}
        self._hashes = {}
        self._video = _PyAVReader()
        self.keys = list(
            zip(self.index["episode_uid"].to_pylist(), self.index["source_frame_index"].to_pylist(), strict=True)
        )
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("Duplicate source UID/frame")
        self.row_by_key = {key: i for i, key in enumerate(self.keys)}

    def resolve(self, root):
        root = Path(root)
        matches = [(key, value) for key, value in self.source_map.items() if root.is_relative_to(key)]
        if len(matches) > 1:
            raise ValueError("Ambiguous source prefix mapping")
        if matches:
            key, value = matches[0]
            resolved = (value / root.relative_to(key)).resolve(strict=True)
            if not resolved.is_relative_to(value):
                raise ValueError("Source map escapes its root")
            return resolved
        return root.resolve(strict=True)

    def verified_path(self, root, relative):
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unsafe published source reference")
        st = path.stat()
        identity = (st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if path not in self._verified:
            checksums = dict(line.split("  ", 1)[::-1] for line in (root / "checksums.sha256").read_text().splitlines())
            actual_hash = digest(path)
            if actual_hash != checksums.get(relative):
                raise ValueError(f"Published input SHA mismatch: {path}")
            self._verified[path] = identity
            self._hashes[path] = actual_hash
        elif self._verified[path] != identity:
            raise ValueError(f"Published input changed while reading: {path}")
        return path

    def episode(self, uid):
        if uid not in self._tables:
            source = self.sources[uid]
            root = self.resolve(source["dataset"])
            manifest = root / "checksums.sha256"
            manifest_sha = digest(manifest)
            if manifest.is_symlink() or manifest_sha != source["source_manifest_sha256"]:
                raise ValueError("Source manifest no longer matches frozen V1 lineage")
            st = manifest.stat()
            self._verified[manifest] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            self._hashes[manifest] = manifest_sha
            info = json.loads(self.verified_path(root, "meta/info.json").read_text())
            if info["fps"] != 30:
                raise ValueError("V1 requires 30Hz sources")
            for key in ("observation.state", "action"):
                if info["features"][key].get("names") != list(ORDER):
                    raise ValueError("V1 source must retain canonical58 named joint order")
            table = pq.read_table(self.verified_path(root, source["parquet"])).to_pydict()
            n = len(table["frame_index"])
            if table["frame_index"] != list(range(n)) or n != source["frames"]:
                raise ValueError("Source frame ordering differs from frozen V1")
            # Full V1 normal payloads namespace existing supervision as recap.*;
            # older RECAP derivatives use dagger.*. Keep the exact stored masks.
            for suffix in ("action_mask", "action_weight", "max_horizon"):
                canonical = "dagger." + suffix
                if "recap." + suffix in table:
                    table[canonical] = table["recap." + suffix]
                elif canonical not in table:
                    raise ValueError("Published source lacks RECAP action supervision")
            for key in (
                "observation.state",
                "action",
                "dagger.action_mask",
                "dagger.action_weight",
                "dagger.max_horizon",
            ):
                table[key] = np.asarray(table[key])
            if any(
                table[k].shape != (n, 58) or not np.isfinite(table[k]).all() for k in ("observation.state", "action")
            ):
                raise ValueError("Invalid canonical58 state/action samples")
            masks, weights = table["dagger.action_mask"], table["dagger.action_weight"]
            if (
                masks.shape != (n, 58)
                or masks.dtype != bool
                or weights.shape != masks.shape
                or not np.isfinite(weights).all()
                or np.any(weights < 0)
                or np.any((weights > 0) != masks)
            ):
                raise ValueError("Invalid published action supervision")
            self._tables[uid] = (root, info, table)
            if len(self._tables) > 2:
                self._tables.popitem(last=False)
        self._tables.move_to_end(uid)
        return self._tables[uid]

    def observation(self, index, image_keys):
        return self.observations([index], image_keys)[0]

    def observations(self, indices, image_keys):
        """Decode each source stream once per batch using the same nearest-PTS rule."""
        grouped = {}
        for output_index, index in enumerate(indices):
            uid, frame = self.keys[index]
            grouped.setdefault(uid, []).append((output_index, index, frame))
        result = [None] * len(indices)
        for uid, rows in grouped.items():
            root, info, table = self.episode(uid)
            source = self.sources[uid]
            for output_index, index, frame in rows:
                if table["source_timestamp_ns"][frame] != self.index["source_timestamp"][index].as_py():
                    raise ValueError("V1 observation/source clock mismatch")
                result[output_index] = {
                    "state": np.array(table["observation.state"][frame], np.float32),
                    "image": {},
                    "image_mask": {},
                    "prompt": self.index["task_prompt"][index].as_py(),
                }
            timestamps = [table["timestamp"][frame] for _, _, frame in rows]
            for key in image_keys:
                available = [name for name in CAMERAS[key] if name in info["features"]]
                if len(available) != 1:
                    raise ValueError(f"Missing/ambiguous camera for {key}")
                name = info["video_path"].format(
                    episode_chunk=source["episode_index"] // info.get("chunks_size", 1000),
                    episode_index=source["episode_index"],
                    video_key=available[0],
                )
                path = self.verified_path(root, name)
                pixels = self._video.read(path, timestamps, tolerance=0.5 / info["fps"] + 1e-6)
                if pixels is None:
                    raise ValueError("Exact source video frames could not be decoded")
                for local_index, (output_index, _, frame) in enumerate(rows):
                    result[output_index]["image"][key] = _parse_image(pixels[local_index].numpy())
                    available_roi = next(
                        (
                            table[k][frame]
                            for k in ("observation.interaction_available", "observation.interaction_valid")
                            if k in table
                        ),
                        True,
                    )
                    result[output_index]["image_mask"][key] = (
                        bool(available_roi) if key == "interaction_0_rgb" else True
                    )
        return result

    def action_eligible(self, index):
        uid, frame = self.keys[index]
        _, _, table = self.episode(uid)
        return bool(np.any(table["dagger.action_mask"][frame]) and np.any(table["dagger.max_horizon"][frame] > 0))

    def action_window(self, index, horizon, *, delta_arms):
        """Keep existing dimension masks and confidence; cap at every real boundary."""
        uid, frame = self.keys[index]
        _, _, table = self.episode(uid)
        state = np.asarray(table["observation.state"][frame], np.float32)
        n = len(table["frame_index"])
        masks = np.asarray(table["dagger.action_mask"], bool)
        weight = np.asarray(table["dagger.action_weight"], np.float32)
        maximum = np.asarray(table["dagger.max_horizon"][frame], dtype=np.int64)
        if maximum.shape != (4,) or np.any(maximum < 0):
            raise ValueError("Invalid published action horizon")
        limit = np.minimum(np.repeat(maximum, (7, 22, 7, 22)), horizon)
        actions = np.zeros((horizon, 58), np.float32)
        weights = np.zeros_like(actions)
        # An invalid dimension never jumps over a masked hole into later targets.
        active = masks[frame].copy()
        for step in range(min(horizon, n - frame)):
            row = frame + step
            if step:
                if table["source_timestamp_ns"][row] - table["source_timestamp_ns"][row - 1] > 50_000_000:
                    break
                if any(
                    table[k][row] != table[k][row - 1]
                    for k in (
                        "dagger.boundary",
                        "dagger.intervention_id",
                        "dagger.training_stage_id",
                        "task_index",
                        "dagger.normal_segment_id",
                        "dagger.clean_segment_id",
                        "dagger.segment_id",
                    )
                    if k in table
                ):
                    break
            active &= masks[row]
            weights[step] = np.where(active & (step < limit), weight[row], 0)
            actions[step] = table["action"][row]
        if delta_arms:
            for block in (slice(0, 7), slice(29, 36)):
                actions[:, block] -= state[block]
        return np.where(weights > 0, actions, 0), weights

    @staticmethod
    def _check_unchanged(path, identity):
        st = path.stat()
        if (st.st_size, st.st_mtime_ns, st.st_ctime_ns) != identity:
            raise ValueError("Published input changed during extraction")
        return True

    def source_proof(self):
        return {
            str(path): {"sha256": self._hashes[path], "size": path.stat().st_size}
            for path, identity in self._verified.items()
            if self._check_unchanged(path, identity)
        }

    def close(self):
        for container in self._video._containers.values():  # noqa: SLF001 -- shared bounded reader owns streams
            container.close()
        self._video._containers.clear()  # noqa: SLF001


class ObservationTransform:
    def __init__(self, model_config, norm_file, *, use_quantiles, tokenizer=None):
        self.config = model_config
        self.norm_file = Path(norm_file)
        self.norm_stats = normalize.deserialize_json(self.norm_file.read_text())
        for key in ("state", "actions"):
            if key not in self.norm_stats or self.norm_stats[key].mean.shape != (58,):
                raise ValueError("Expected explicit canonical58 state/action statistics")
        self.normalize = transforms.Normalize(self.norm_stats, use_quantiles=use_quantiles)
        self.tokenizer = tokenizer or PaligemmaTokenizer(model_config.max_token_len)
        self.resize = transforms.ResizeImages(224, 224)

    def __call__(self, raw, *, condition=None, actions=None):
        data = {"state": raw["state"].copy(), "image": dict(raw["image"]), "image_mask": dict(raw["image_mask"])}
        if actions is not None:
            data["actions"] = actions.copy()
        data = self.resize(self.normalize(data))
        prompt = condition_prompt(raw["prompt"], condition)
        tokens, mask = self.tokenizer.tokenize(prompt, data["state"], reject_truncation=True)
        data.update(tokenized_prompt=tokens, tokenized_prompt_mask=mask)
        return data


def observation_batch(samples):
    batch = jax.tree.map(lambda *values: jnp.asarray(np.stack(values)), *samples)
    actions = batch.pop("actions", None)
    return model_lib.Observation.from_dict(batch), actions
