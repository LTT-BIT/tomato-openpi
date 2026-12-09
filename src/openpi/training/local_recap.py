"""Field adaptation only: standard LeRobotDataset -> existing OpenPI transforms."""

import dataclasses
import json
from pathlib import Path

import jax
import numpy as np
import pyarrow.parquet as pq

from openpi import transforms
from openpi.policies.fr3_sharpa_policy import Fr3SharpaInputs
from openpi.policies.fr3_sharpa_policy import Fr3SharpaOutputs
from openpi.policies.fr3_sharpa_policy import _parse_image
from openpi.training import config

PARTS = (7, 22, 7, 22)


@jax.tree_util.register_pytree_node_class
class LocalRecapBatch(tuple):
    """The existing four training items, with separate scalar supervision."""

    def __new__(cls, observation, actions, loss_weight, action_weight, supervision):
        out = super().__new__(cls, (observation, actions, loss_weight, action_weight))
        out.recap_supervision = supervision
        return out

    def tree_flatten(self):
        return (*tuple(self), self.recap_supervision), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@dataclasses.dataclass(frozen=True)
class PreserveLocalSupervision:
    transform: object
    conditioner: object = None

    def __call__(self, data):
        condition = np.asarray(data["recap.local01_condition"], np.int8)
        known = np.asarray(data["recap.local01_known"], bool)
        horizon = np.asarray(data["recap.max_horizon"], np.int64)
        mask = np.asarray(data["recap.action_mask"], bool)
        action_weight = np.asarray(data.get("recap.action_weight", mask), np.float32)
        if action_weight.shape != (58,) or not np.isfinite(action_weight).all() or np.any(action_weight < 0):
            raise ValueError("Invalid published action weights")
        actions = np.asarray(data["action"])
        h = actions.shape[0]
        if condition.shape != (4,) or known.shape != (4,) or horizon.shape != (4,) or mask.shape != (58,):
            raise ValueError("Invalid Local RECAP supervision shapes")
        if (
            np.any(condition[~known] != -1)
            or not np.isin(condition[known], [0, 1]).all()
            or np.any(horizon[~known])
            or np.any(horizon < 0)
        ):
            raise ValueError("Unknown must remain unsupervised, not negative")
        weight = (
            (np.arange(h)[:, None] < np.repeat(horizon, PARTS)[None, :])
            & mask[None, :]
            & np.repeat(known, PARTS)[None, :]
        )
        if "action_is_pad" in data:
            weight &= ~np.asarray(data["action_is_pad"], bool)[:, None]
        condition_valid = True
        if self.conditioner is not None:
            data, condition_valid = self.conditioner(data)
            if not condition_valid:
                weight[:] = False
        result = self.transform(data)
        result["bc_action_weight"] = weight.astype(np.float32) * action_weight[None, :]
        result["actions"] = np.where(weight, result["actions"], 0).astype(np.float32)
        result["recap_supervision"] = {
            "quality_label": np.asarray(data["quality_label"], np.float32),
            "quality_known": np.asarray(data["quality_known"], bool),
            "quality_conflict": np.asarray(data["quality_conflict"], bool),
            "condition_valid": np.asarray(condition_valid),
            "action_mask": mask,
            "max_horizon": horizon.astype(np.int32),
            "episode_index": np.asarray(data["episode_index"], np.int32),
            "source_frame_index": np.asarray(data["source_frame_index"], np.int32),
        }
        return result


@dataclasses.dataclass(frozen=True)
class LocalInputs:
    model_type: object

    def __call__(self, data):
        out = Fr3SharpaInputs(self.model_type)(data)
        keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb", "interaction_0_rgb")
        available = np.asarray(data["observation/images_available"], bool)
        out["image"][keys[3]] = _parse_image(data["observation/interaction_image"])
        out["image_mask"] = {k: available[i] for i, k in enumerate(keys)}
        return out


@dataclasses.dataclass(frozen=True)
class LocalRecapDataConfig(config.LeRobotFr3SharpaDataConfig):
    """Use the ordinary LeRobot/OpenPI loader, not V1Reader/RecapPolicyDataset."""

    advantage_root: str = ""
    advantage_metadata_sha256: str = ""
    norm_file: str = ""
    norm_sha256: str = ""
    use_quantiles: bool = True

    def create(self, assets_dirs, model_config):
        from openpi.shared import normalize
        from openpi.training.recap import digest

        result = super().create(assets_dirs, model_config)
        model_inputs = tuple(
            dataclasses.replace(t, reject_truncation=True) if isinstance(t, transforms.TokenizePrompt) else t
            for t in result.model_transforms.inputs
        )
        if self.norm_file:
            if digest(self.norm_file) != self.norm_sha256:
                raise ValueError("Local RECAP normalization identity changed")
            stats = normalize.deserialize_json(Path(self.norm_file).read_text())
            if any(k not in stats or stats[k].mean.shape != (58,) for k in ("state", "actions")):
                raise ValueError("Expected checkpoint-owned canonical58 normalization")
            result = dataclasses.replace(result, norm_stats=stats)
        if self.advantage_root:
            if len(self.lerobot_datasets) != 1 or not self.lerobot_datasets[0].root:
                raise ValueError("Advantage requires one explicit standard LeRobot root")
            AdvantageCondition(self.lerobot_datasets[0].root, self.advantage_root, self.advantage_metadata_sha256)
        return dataclasses.replace(
            result,
            recap_local=True,
            use_quantile_norm=self.use_quantiles,
            prompt_from_task=True,
            model_transforms=dataclasses.replace(result.model_transforms, inputs=model_inputs),
            recap_advantage_root=self.advantage_root,
            recap_advantage_metadata_sha256=self.advantage_metadata_sha256,
        )

    def preflight(self, config, *, require_norm=True):
        from openpi.training.recap import digest
        from openpi.training.recap import verify_v1

        if len(self.lerobot_datasets) != 1 or not self.lerobot_datasets[0].root:
            raise ValueError("Local RECAP requires one standard explicit dataset")
        root = Path(self.lerobot_datasets[0].root)
        fingerprint = verify_v1(root)
        info = json.loads((root / "meta/info.json").read_text())
        if self.action_hz != 30 or info.get("local_recap_format") != "local-recap-lerobot-v1":
            raise ValueError("Expected standard 30Hz Local RECAP")
        if require_norm and (not self.norm_file or digest(self.norm_file) != self.norm_sha256):
            raise ValueError("Explicit checkpoint-owned normalization required")
        condition = None
        if self.advantage_root:
            generation = json.loads((root / "meta/generation.json").read_text())
            if generation["config"]["negative_window_s"] != 2.0:
                raise ValueError("Formal RECAP policy requires the new two-second release")
            condition = AdvantageCondition(root, self.advantage_root, self.advantage_metadata_sha256)
        return {
            "dataset_root": str(root),
            "source_manifest_sha256": fingerprint,
            "frames": info["total_frames"],
            "episodes": info["total_episodes"],
            "condition_source": "advantage" if condition else None,
            "training_started": False,
        }

    def create_vector_transforms(self, model_config):
        if model_config.action_dim != 58:
            raise ValueError("Local RECAP requires canonical58")
        repack = transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "observation/state": "observation.state",
                        "observation/image": "observation.images.head",
                        "observation/left_wrist_image": "observation.images.wrist_left",
                        "observation/right_wrist_image": "observation.images.wrist_right",
                        "observation/interaction_image": "observation.images.interaction",
                        "observation/images_available": "observation.image_available",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        vectors = transforms.Group(inputs=[LocalInputs(model_config.model_type)], outputs=[Fr3SharpaOutputs()])
        if self.extra_delta_transform:
            mask = transforms.make_bool_mask(7, -22, 7, -22)
            vectors = vectors.push(inputs=[transforms.DeltaActions(mask)], outputs=[transforms.AbsoluteActions(mask)])
        return repack, vectors


class AdvantageCondition:
    """Join model-derived conditions to standard samples; never use quality labels."""

    def __init__(self, dataset_root, advantage_root, expected_metadata_sha256, *, allow_diagnostic=False):
        from openpi.training.recap import digest
        from openpi.training.recap import verify_v1

        dataset_root, root = Path(dataset_root), Path(advantage_root)
        if not expected_metadata_sha256 or digest(root / "metadata.json") != expected_metadata_sha256:
            raise ValueError("Advantage metadata identity changed")
        meta = json.loads((root / "metadata.json").read_text())
        if (
            meta.get("schema") != "recap-scalar-advantage-v1"
            or meta["source_manifest_sha256"] != verify_v1(dataset_root)
            or digest(root / "advantage.parquet") != meta["advantage_sha256"]
        ):
            raise ValueError("Expected matching model-derived Advantage")
        if meta.get("diagnostic_only", False) and not allow_diagnostic:
            raise ValueError("Diagnostic Advantage cannot enter formal policy training")
        episodes = [json.loads(line) for line in (dataset_root / "meta/episodes.jsonl").read_text().splitlines()]
        self.episodes = {e["episode_index"]: e["source_episode_uid"] for e in episodes}
        expected = {(e["source_episode_uid"], f) for e in episodes for f in range(e["length"])}
        table = pq.read_table(root / "advantage.parquet").to_pydict()
        self.conditions = {}
        for uid, frame, value, label, valid in zip(
            table["episode_uid"],
            table["source_frame_index"],
            table["advantage"],
            table["improvement_condition"],
            table["advantage_valid"],
            strict=True,
        ):
            key = (uid, frame)
            if key in self.conditions or key not in expected:
                raise ValueError("Duplicate or foreign Advantage frame")
            if valid and (value is None or not np.isfinite(value) or label != int(value > 0)):
                raise ValueError("Advantage condition is not its scalar sign")
            if not valid and label is not None:
                raise ValueError("Unknown Advantage must remain unconditioned")
            self.conditions[key] = int(label) if valid else None
        if set(self.conditions) != expected:
            raise ValueError("Advantage must cover the complete release")

    def __call__(self, data):
        from openpi.training.recap_inputs import condition_prompt

        key = (self.episodes[int(data["episode_index"])], int(data["source_frame_index"]))
        label = self.conditions[key]
        prompt = data["prompt"]
        if not isinstance(prompt, str):
            prompt = prompt.item()
        return {**data, "prompt": condition_prompt(prompt, label)}, label is not None
