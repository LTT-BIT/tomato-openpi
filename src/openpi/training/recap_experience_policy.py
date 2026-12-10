"""Standard LeRobot sources, frozen checkpoint transforms, uniform v2 frames."""

import dataclasses
import importlib
import json
from pathlib import Path

import flax.traverse_util
import numpy as np
import pyarrow.parquet as pq

from openpi import transforms
from openpi.models import model
from openpi.shared import normalize
from openpi.training import config as cfg
from openpi.training.dagger_bc import canonical_vectors
from openpi.training.dagger_bc import source_cameras
from openpi.training.recap import digest
from openpi.training.recap_experience import advantage_prompt


def load_experience(root, expected_sha=None, *, require_conditions=False):
    root = Path(root)
    identity = digest(root / "manifest.json")
    if (root / "_SUCCESS").read_text().strip() != identity or (expected_sha and expected_sha != identity):
        raise ValueError("Experience manifest identity changed")
    meta = json.loads((root / "manifest.json").read_text())
    if meta["schema"] != "recap-experience-v2" or digest(root / "frames.parquet") != meta["frames_sha256"]:
        raise ValueError("Experience frames identity changed")
    if require_conditions and meta["status"] != "conditions_ready":
        raise ValueError("Policy requires published conditions from a trained MC Value")
    table = pq.read_table(root / "frames.parquet")
    if "stage_prompt" not in table.column_names or "stage_filled" not in table.column_names:
        raise ValueError("Rebuild experience with recorded-stage prompts; task_prompt fallback is forbidden")
    return meta, table


def checkpoint_config(plan, *, lora=False):
    base = importlib.import_module(plan["checkpoint_config_module"]).build_config()
    if not base.data.extra_delta_transform or base.data.interaction_mask_key != "observation.interaction_available":
        raise ValueError("Checkpoint delta_v3/crop contract changed")
    if lora:
        return dataclasses.replace(
            base,
            model=dataclasses.replace(
                base.model,
                paligemma_variant=plan["policy"]["lora_vlm"],
                action_expert_variant=plan["policy"]["lora_action_expert"],
                advantage_condition_dropout=plan["condition_dropout"],
            ),
        )
    return base


@dataclasses.dataclass(frozen=True)
class AdvantagePrompt:
    def __call__(self, sample):
        label = None if sample.get("recap.stage_filled", False) else sample.get("recap.condition", 1)
        return {**sample, "prompt": advantage_prompt(str(sample["prompt"]), label)}


def checkpoint_data(plan, model_config):
    """Reuse the original factory; only source aliases and canonical-vector marker differ."""
    base = checkpoint_config(plan)
    norm = Path(plan["norm_file"])
    if digest(norm) != plan["norm_sha256"]:
        raise ValueError("Checkpoint norm stats changed")
    factory = dataclasses.replace(
        base.data, assets=cfg.AssetsConfig(assets_dir=str(norm.parent.parent), asset_id=norm.parent.name)
    )
    data = factory.create(norm.parent.parent, model_config)
    first, *rest = data.repack_transforms.inputs
    repack = dataclasses.replace(first, structure={**first.structure, "observation/canonical58": "recap.canonical58"})
    model_inputs = tuple(
        dataclasses.replace(t, reject_truncation=True) if isinstance(t, transforms.TokenizePrompt) else t
        for t in data.model_transforms.inputs
    )
    return dataclasses.replace(
        data,
        norm_stats=normalize.deserialize_json(norm.read_text()),
        repack_transforms=dataclasses.replace(data.repack_transforms, inputs=[AdvantagePrompt(), repack, *rest]),
        model_transforms=dataclasses.replace(data.model_transforms, inputs=model_inputs),
    )


@dataclasses.dataclass(frozen=True)
class ExperienceDataConfig(cfg.LeRobotFr3SharpaCropDataConfig):
    experience_root: str = ""
    manifest_sha256: str = ""

    def preflight(self, config, *, require_norm=True):
        meta, table = load_experience(self.experience_root, self.manifest_sha256, require_conditions=True)
        plan = meta["config"]
        if config.sampling_mode != "epoch_shuffle" or config.sampling_groups:
            raise ValueError("Experience requires uniform frame sampling")
        if require_norm and digest(plan["norm_file"]) != plan["norm_sha256"]:
            raise ValueError("Checkpoint-owned normalization changed")
        if str(config.weight_loader.params_path) != str(Path(plan["checkpoint"]) / "params"):
            raise ValueError("Policy starting checkpoint changed")
        for e in meta["episodes"]:
            if (
                digest(e["data_path"]) != e["numeric_sha256"]
                or digest(Path(e["root"]) / "meta/info.json") != e["info_sha256"]
            ):
                raise ValueError("Read-only source identity changed")
        return {
            "experience_manifest_sha256": digest(Path(self.experience_root) / "manifest.json"),
            "episodes": len(meta["episodes"]),
            "frames": len(table),
            "uniform_frames": True,
            "source_data_readonly": True,
            "training_started": False,
        }

    def create(self, assets_dirs, model_config):
        meta, _ = load_experience(self.experience_root, self.manifest_sha256, require_conditions=True)
        data = checkpoint_data(meta["config"], model_config)
        return dataclasses.replace(
            data,
            repo_id="franka_sharpa/recap-v2",
            lerobot_datasets=self.lerobot_datasets,
            recap_experience_root=self.experience_root,
            recap_experience_manifest_sha256=digest(Path(self.experience_root) / "manifest.json"),
        )


class ExperienceDataset:
    """No label/role sampling weights. Every retained frame has one index."""

    def __init__(self, data, model_config, *, features_only=False):
        self.data = data
        self.meta, self.table = load_experience(
            data.recap_experience_root, data.recap_experience_manifest_sha256, require_conditions=not features_only
        )
        self.features_only = features_only
        self.model_config = model_config
        self.episodes = self.meta["episodes"]
        self.ends = np.cumsum([e["frames"] for e in self.episodes])
        self.frame_ids = np.column_stack(
            (np.asarray(self.table["episode_index"]), np.asarray(self.table["source_frame_index"]))
        )
        if len(self.table) != self.ends[-1] or len({e["episode_uid"] for e in self.episodes}) != len(self.episodes):
            raise ValueError("Experience episode coverage differs")
        self.readers = {}
        self.pipeline = transforms.compose(
            [
                *data.repack_transforms.inputs,
                *data.data_transforms.inputs,
                transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
                *data.model_transforms.inputs,
            ]
        )

    def __len__(self):
        return len(self.table)

    def raw(self, index):
        from openpi.training.data_loader import create_torch_dataset

        si = int(np.searchsorted(self.ends, index, side="right"))
        ep = self.episodes[si]
        root = Path(ep["root"])
        if ep["root"] not in self.readers:
            info = json.loads((root / "meta/info.json").read_text())
            specs = list(map(json.loads, (root / "meta/episodes.jsonl").read_text().splitlines()))
            if digest(root / "meta/info.json") != ep["info_sha256"]:
                raise ValueError("Source metadata changed")
            inner = dataclasses.replace(
                self.data,
                recap_experience_root="",
                recap_local=ep["role"] == "dagger",
                lerobot_datasets=(cfg.LeRobotDatasetSpec(repo_id=f"recap/source{si}", root=str(root)),),
                prompt_from_task=False,
                action_hz=30,
            )
            reader = create_torch_dataset(
                inner, self.meta["config"]["action_horizon"], self.model_config, sampling_mode="epoch_shuffle"
            )
            offsets = {}
            offset = 0
            for e in specs:
                offsets[e["episode_index"]] = offset
                offset += e["length"]
            self.readers[ep["root"]] = (reader, info, offsets)
        reader, info, offsets = self.readers[ep["root"]]
        if not getattr(self, "_checked", None):
            self._checked = set()
        if si not in self._checked:
            if digest(ep["data_path"]) != ep["numeric_sha256"]:
                raise ValueError("Source numeric data changed")
            self._checked.add(si)
        frame = int(self.frame_ids[index, 1])
        sample = dict(reader[offsets[ep["source_episode_index"]] + frame])
        if int(np.asarray(sample["source_timestamp_ns"])) != self.table["source_timestamp_ns"][index].as_py():
            raise ValueError("LeRobot row/source clock differs from experience frame identity")
        state, action = canonical_vectors(info, np.asarray(sample["observation.state"]), np.asarray(sample["action"]))
        sample["observation.state"], sample["action"] = state, action
        for target, actual in zip(("cam0", "cam2", "cam1", "interaction"), source_cameras(info, 4), strict=True):
            sample["observation.images." + target] = sample[actual]
        # Same availability convention as the existing demo/DAgger BC adapter:
        # an exported interaction video is available; localization quality is separate.
        if "observation.interaction_available" in sample:
            available = sample["observation.interaction_available"]
        elif "observation.image_available" in sample:
            available = np.asarray(sample["observation.image_available"])[3]
        else:
            available = True
        sample["observation.interaction_available"] = np.asarray(available, bool).reshape(())
        sample["recap.canonical58"] = True
        sample["prompt"] = self.table["stage_prompt"][index].as_py()
        sample["recap.stage_filled"] = self.table["stage_filled"][index].as_py()
        return sample, ep

    def __getitem__(self, index):
        sample, ep = self.raw(index)
        label = (
            None
            if self.features_only or self.table["stage_filled"][index].as_py()
            else self.table["condition"][index].as_py()
        )
        sample["recap.condition"] = label
        result = self.pipeline(dict(sample))
        if self.features_only:
            return result
        plain = self.pipeline({**sample, "recap.condition": None})
        for key in ("tokenized_prompt", "tokenized_prompt_mask"):
            result["unconditioned_" + key] = plain[key]
        h = self.meta["config"]["action_horizon"]
        if ep["role"] == "demo":
            mask = np.ones(58, bool)
            caps = np.full(4, min(h, ep["frames"] - int(self.frame_ids[index, 1])))
        else:
            mask = np.asarray(sample["source_recap.action_mask"], bool)
            caps = np.asarray(sample["source_recap.max_horizon"], int)
        weight = mask[None] & (np.arange(h)[:, None] < np.repeat(caps, [7, 22, 7, 22])[None])
        if "action_is_pad" in sample:
            weight &= ~np.asarray(sample["action_is_pad"], bool)[:, None]
        result["bc_action_weight"] = weight.astype(np.float32)
        result["actions"] = np.where(weight, result["actions"], 0).astype(np.float32)
        return result

    def source_identity(self):
        return {
            "version": "recap-experience-v2",
            "manifest_sha256": digest(Path(self.data.recap_experience_root) / "manifest.json"),
            "episodes": self.episodes,
        }, self.frame_ids


def strict_fullft_to_lora(loaded, reference):
    """No missing base leaf may use initialization. New adapters have zero delta."""

    def flatten(tree):
        return flax.traverse_util.flatten_dict(tree, sep="/")

    old, ref = flatten(loaded), flatten(reference)
    if any("lora" in key for key in old):
        raise ValueError("Expected a full-FT base checkpoint without adapters")
    if set(old) - set(ref):
        raise ValueError("Checkpoint contains unexpected weights: " + str(sorted(set(old) - set(ref))))
    result = {}
    for key, target in ref.items():
        if key in old:
            if old[key].shape != target.shape or not np.isfinite(old[key]).all():
                raise ValueError("Checkpoint shape/finite mismatch: " + key)
            result[key] = old[key].astype(target.dtype)
        elif key.endswith("lora_a") and key[:-1] + "b" in ref:
            # Explicit deterministic adapter initialization, never random base completion.
            rows, rank = target.shape[-2:]
            grid = (np.arange(rows, dtype=np.float64)[:, None] + 0.5) * np.arange(1, rank + 1)[None, :]
            a = 0.01 * np.sqrt(2.0) * np.cos(np.pi * grid / rows)
            result[key] = np.broadcast_to(a, target.shape).astype(target.dtype)
        elif key.endswith("lora_b") and key[:-1] + "a" in ref:
            result[key] = np.zeros(target.shape, target.dtype)
        else:
            raise ValueError("Missing checkpoint base weight: " + key)
    return flax.traverse_util.unflatten_dict(result, sep="/")


@dataclasses.dataclass(frozen=True)
class StrictFullftLoRALoader:
    params_path: str
    expected_sha256: str

    def load(self, params):
        from openpi.training.recap_features import checkpoint_identity

        if checkpoint_identity(self.params_path) != self.expected_sha256:
            raise ValueError("Policy base differs from the Value feature backbone")
        loaded = model.restore_params(self.params_path, restore_type=np.ndarray)
        return strict_fullft_to_lora(loaded, params)
