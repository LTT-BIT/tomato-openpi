"""Single global improvement condition in native masked flow-matching training."""

from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import flax.nnx as nnx
import flax.traverse_util
import jax
import numpy as np
import pyarrow.parquet as pq

from openpi import transforms
from openpi.models import model as model_lib
from openpi.shared import normalize
from openpi.training import config as cfg
from openpi.training.recap import digest
from openpi.training.recap_features import checkpoint_identity
from openpi.training.recap_inputs import ObservationTransform
from openpi.training.recap_inputs import V1Reader
from openpi.training.recap_inputs import observation_batch


class RecapPolicyDataset:
    def __init__(self, data, model_config):
        self.data, self.model_config = data, model_config
        source_map = json.loads(Path(data.source_map_file).read_text()) if data.source_map_file else None
        self.reader = V1Reader(data.v1_root, source_map=source_map)
        root = Path(data.condition_root)
        meta = json.loads((root / "metadata.json").read_text())
        if meta.get("source_manifest_sha256") != self.reader.fingerprint:
            raise ValueError("Policy condition/V1 identity mismatch")
        if data.condition_source == "advantage":
            if meta.get("schema") != "recap-scalar-advantage-v1":
                raise ValueError("Expected genuine trained Advantage artifact")
            file, field, mask, hash_key = (
                "advantage.parquet",
                "improvement_condition",
                "advantage_valid",
                "advantage_sha256",
            )
        elif data.condition_source == "local-feedback":
            if meta.get("schema") != "recap-global-feedback-v1":
                raise ValueError("Expected explicit local-feedback diagnostic conditions")
            file, field, mask, hash_key = "feedback.parquet", "quality_label", "quality_known", "feedback_sha256"
        else:
            raise ValueError("condition_source must be advantage or local-feedback")
        if digest(root / file) != meta[hash_key]:
            raise ValueError("Policy condition payload changed")
        table = pq.read_table(root / file)
        self.conditions = []
        seen = set()
        for uid, frame, label, known in zip(
            table["episode_uid"].to_pylist(),
            table["source_frame_index"].to_pylist(),
            table[field].to_pylist(),
            table[mask].to_pylist(),
            strict=True,
        ):
            key = (uid, frame)
            if key in seen or key not in self.reader.row_by_key:
                raise ValueError("Duplicate or foreign policy frame")
            seen.add(key)
            if not known:
                continue
            if label not in (0, 1):
                raise ValueError("Known policy condition must be 0 or 1")
            index = self.reader.row_by_key[key]
            if self.reader.action_eligible(index):
                self.conditions.append((index, int(label)))
        if not self.conditions:
            raise ValueError("No valid condition/action supervised starts")
        self.transform = None  # Metadata preflight does not load/download tokenizers.
        episode_ids = {uid: i for i, uid in enumerate(sorted(self.reader.sources))}
        self.frame_ids = np.array(
            [(episode_ids[self.reader.keys[i][0]], self.reader.keys[i][1]) for i, _ in self.conditions], np.int64
        )
        self.artifact_identity = {
            "schema": "recap-policy-v1",
            "v1_sha256": self.reader.fingerprint,
            "condition_source": data.condition_source,
            "condition_sha256": meta[hash_key],
            "norm_sha256": digest(data.norm_file),
            "delta_arms": data.delta_arms,
            "image_keys": list(model_config.image_keys),
        }

    def __len__(self):
        return len(self.conditions)

    def __getitem__(self, index):
        position, condition = self.conditions[index]
        raw = self.reader.observation(position, self.model_config.image_keys)
        actions, weights = self.reader.action_window(
            position, self.model_config.action_horizon, delta_arms=self.data.delta_arms
        )
        if self.transform is None:
            self.transform = ObservationTransform(
                self.model_config, self.data.norm_file, use_quantiles=self.data.use_quantile_norm
            )
        result = self.transform(raw, condition=condition, actions=actions)
        result["actions"] = np.where(weights > 0, result["actions"], 0).astype(np.float32)
        result["bc_action_weight"] = weights
        return result

    def source_identity(self):
        roots = {
            self.reader.resolve(self.reader.sources[self.reader.keys[i][0]]["dataset"]) for i, _ in self.conditions
        }
        return {
            **self.artifact_identity,
            "source_checksums": {str(root): digest(root / "checksums.sha256") for root in sorted(roots)},
        }, self.frame_ids

    def close(self):
        self.reader.close()


@dataclass(frozen=True)
class RecapPolicyView(cfg.DataConfig):
    recap_policy: bool = True
    v1_root: str = ""
    condition_root: str = ""
    norm_file: str = ""
    condition_source: str = "advantage"
    source_map_file: str = ""
    delta_arms: bool = True
    recap_model: object = None
    norm_sha256: str = ""

    def save_extra_assets(self, destination):
        if self.norm_sha256 and digest(self.norm_file) != self.norm_sha256:
            raise ValueError("Policy normalization changed before checkpoint save")
        shutil.copyfile(self.norm_file, Path(destination) / "norm_stats.json")
        metadata = {
            "schema": "recap-policy-conditioning-v1",
            "inference_condition": 1,
            "prompt_prefix": "Behavior quality: positive. ",
            "condition_source": self.condition_source,
            "norm_sha256": digest(self.norm_file),
            "model": self.recap_model.__dict__,
        }
        (Path(destination) / "recap_policy.json").write_text(json.dumps(metadata, indent=2))


@dataclass(frozen=True)
class RecapPolicyData(cfg.DataConfigFactory):
    v1_root: str = ""
    condition_root: str = ""
    norm_file: str = ""
    condition_source: str = "advantage"
    source_map_file: str = ""
    delta_arms: bool = True
    use_quantiles: bool = True
    lerobot_datasets: tuple[cfg.LeRobotDatasetSpec, ...] = ()
    condition_metadata_sha256: str = ""
    norm_sha256: str = ""

    def create(self, assets_dirs, model_config):
        if not model_config.pi05 or model_config.action_dim != 58 or model_config.rtc_max_delay:
            raise ValueError("Native canonical58 Pi0.5/RTC0 required")
        if digest(Path(self.condition_root) / "metadata.json") != self.condition_metadata_sha256:
            raise ValueError("RECAP policy release condition manifest changed")
        if digest(self.norm_file) != self.norm_sha256:
            raise ValueError("RECAP release normalization changed")
        return RecapPolicyView(
            prompt_from_task=True,
            action_hz=30,
            action_sequence_keys=("action",),
            repo_id=self.repo_id,
            asset_id=self.assets.asset_id,
            norm_stats=normalize.deserialize_json(Path(self.norm_file).read_text()),
            use_quantile_norm=self.use_quantiles,
            v1_root=self.v1_root,
            condition_root=self.condition_root,
            norm_file=self.norm_file,
            norm_sha256=self.norm_sha256,
            condition_source=self.condition_source,
            source_map_file=self.source_map_file,
            delta_arms=self.delta_arms,
            recap_model=model_config,
            lerobot_datasets=self.lerobot_datasets,
        )

    def preflight(self, config, *, require_norm=True):
        if self.condition_source != "advantage":
            raise ValueError("Formal policy training requires model-derived Advantage, not diagnostic labels")
        if config.sampling_mode != "epoch_shuffle":
            raise ValueError("RECAP policy v1 uses explicit epoch_shuffle sampling")
        if config.num_workers:
            raise ValueError("RECAP v1 currently uses num_workers=0 for safe source reader ownership")
        source = RecapPolicyDataset(self.create(config.assets_dirs, config.model), config.model)
        try:
            return {
                "training_frames": len(source),
                "condition_source": self.condition_source,
                "identity": source.artifact_identity,
                "training_started": False,
            }
        finally:
            source.close()


@nnx.jit(static_argnames=("num_steps",))
def _sample_conditioned(backbone, observation, rng, noise, *, num_steps):
    return backbone.sample_actions(rng, observation, noise=noise, num_steps=num_steps)


def conditioned_actions(backbone, transform, raw, rng, *, condition=1, noise=None, delta_arms=True, num_steps=10):
    """Offline inference; returns canonical58 targets and never sends commands."""
    observation, _ = observation_batch([transform(raw, condition=condition)])
    output = _sample_conditioned(backbone, observation, rng, noise, num_steps=num_steps)
    unnormalize = transforms.Unnormalize(
        {"actions": transform.norm_stats["actions"]}, use_quantiles=transform.normalize.use_quantiles
    )
    actions = np.asarray(unnormalize({"actions": np.asarray(output[0])})["actions"])
    if delta_arms:
        for block in (slice(0, 7), slice(29, 36)):
            actions[:, block] += raw["state"][block]
    if actions.shape != (backbone.action_horizon, 58) or not np.isfinite(actions).all():
        raise ValueError("Invalid conditional policy actions")
    return actions


def policy_loss(backbone, observation, actions, weights, rng, *, train=False):
    # The scalar condition has already entered the prompt. Existing masks retain
    # their 58D provenance; no global condition manufactures missing expert labels.
    return jax.numpy.mean(backbone.compute_loss(rng, observation, actions, train=train, action_weights=weights))


@dataclass(frozen=True)
class RecapCheckpointWeightLoader:
    params_path: str
    expected_sha256: str

    def load(self, params):
        if checkpoint_identity(self.params_path) != self.expected_sha256:
            raise ValueError("RECAP pretrained checkpoint content changed")
        loaded = model_lib.restore_params(self.params_path, restore_type=np.ndarray)
        expected = flax.traverse_util.flatten_dict(params)
        actual = flax.traverse_util.flatten_dict(loaded)
        if set(expected) != set(actual) or any(expected[k].shape != actual[k].shape for k in expected):
            raise ValueError("RECAP model/checkpoint leaves differ; no missing or discarded LoRA weights allowed")
        return flax.traverse_util.unflatten_dict({k: actual[k].astype(expected[k].dtype) for k in expected})
