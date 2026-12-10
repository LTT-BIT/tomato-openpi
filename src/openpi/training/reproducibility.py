"""Local sampling artifacts and resume guards for opt-in reproducible training.

The plan records observation-frame coverage. Action windows can overlap and are
not counted as additional distinct observations. Dataset files are hashed once
at each launch; paths are relative so relocating identical data is supported.
"""

from __future__ import annotations

import csv
import dataclasses
import enum
import hashlib
import importlib
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np

from openpi.training import sampling

if TYPE_CHECKING:
    from openpi.training import config as _config


def _json_default(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {field.name: getattr(value, field.name) for field in dataclasses.fields(value)},
        }
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, re.Pattern):
        return {"pattern": value.pattern, "flags": value.flags}
    if isinstance(value, type) or (callable(value) and hasattr(value, "__qualname__")):
        return f"{value.__module__}.{value.__qualname__}"
    if hasattr(value, "serialized_model_proto"):
        return {"sentencepiece_sha256": hashlib.sha256(value.serialized_model_proto()).hexdigest()}
    if hasattr(value, "__dict__"):
        return {"type": f"{type(value).__module__}.{type(value).__qualname__}", "state": vars(value)}
    raise TypeError(f"Cannot fingerprint {type(value).__qualname__}; add an explicit stable serialization")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, default=_json_default, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8")


def serialize_config(value: Any) -> bytes:
    """Serialize an effective configuration without building model/tokenizer assets."""
    return _json_bytes(value)


def file_sha256(path: pathlib.Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inventory(root: pathlib.Path, files: list[pathlib.Path], *, digest=file_sha256) -> dict[str, str]:
    result = {}
    for index, path in enumerate(sorted(files)):
        result[path.relative_to(root).as_posix()] = digest(path)
        if (index + 1) % 100 == 0:
            logging.info("Fingerprinting %s: %d/%d files", root, index + 1, len(files))
    return result


def _code_inventory(config, *, root: pathlib.Path | None = None) -> dict[str, str]:
    root = root or pathlib.Path(__file__).resolve().parents[3]
    module = (config.policy_metadata or {}).get("experiment_module")
    experiment_path = pathlib.Path(importlib.import_module(module).__file__).resolve() if module else None
    files = [root / "uv.lock", root / "pyproject.toml"]
    for directory in (root / "src/openpi", root / "training_configs", root / "scripts"):
        for path in directory.rglob("*.py"):
            if path.resolve() != experiment_path and (path.name.endswith("_test.py") or path.name.startswith("test_")):
                continue
            relative = path.relative_to(root)
            personal = relative.parts[:2] == ("training_configs", "experiments") and "template" in relative.parts[3:4]
            if personal and path.resolve() != experiment_path:
                continue
            files.append(path)
    return _inventory(root, files)


def _source_identity(data_config: _config.DataConfig, source: Any) -> tuple[dict, np.ndarray]:
    if data_config.recap_experience_root or getattr(data_config, "dagger_bc", False) or getattr(data_config, "recap_policy", False):
        return source.source_identity()
    if data_config.repo_id == "fake":
        size = len(source)
        return {"repo_id": "fake", "frames": size}, np.column_stack((np.zeros(size, dtype=np.int64), np.arange(size)))

    if len(data_config.lerobot_datasets) > 1:
        identities = []
        for spec, child, layout in zip(data_config.lerobot_datasets, source.sources, source.layout, strict=True):
            identity, _ = _source_identity(dataclasses.replace(data_config, lerobot_datasets=(spec,)), child)
            identity["episode_mapping"] = [[local, global_id] for local, global_id in layout["mapping"].items()]
            identities.append(identity)
        frame_ids = source.frame_ids
        return {
            "repo_id": data_config.repo_id,
            "frames": len(source),
            "sources": identities,
            "episodes": sum(item["episodes"] for item in identities),
            "frame_ids_sha256": hashlib.sha256(frame_ids.astype("<i8").tobytes()).hexdigest(),
        }, frame_ids

    spec = data_config.lerobot_datasets[0]
    root = pathlib.Path(spec.root)
    required = [root / "meta" / name for name in ("info.json", "episodes.jsonl", "tasks.jsonl")]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Sampling audit requires {path}")
    files = [path for folder in ("meta", "data", "videos") for path in (root / folder).rglob("*") if path.is_file()]
    logging.info("Hashing %d dataset files (including videos) under %s", len(files), root)
    # Read IDs from the loaded table, rather than assuming metadata/file ordering.
    columns = source.hf_dataset.select_columns(["episode_index", "frame_index"]).with_format("numpy")[:]
    frame_ids = np.column_stack((columns["episode_index"], columns["frame_index"])).astype(np.int64)
    if len(frame_ids) != len(source):
        raise ValueError("Loaded frame IDs do not match dataset length")
    info = json.loads(required[0].read_text())
    if info["total_frames"] != getattr(source, "source_total_frames", len(source)):
        raise ValueError("Dataset metadata total_frames does not match the loaded table")
    view_identity = getattr(source, "view_identity", None)

    def dataset_digest(path):
        if path.is_relative_to(root / "videos"):
            from openpi.training.frame_cache import source_video_sha256

            return source_video_sha256(path)
        return file_sha256(path)

    return {
        **({"task_view": view_identity} if view_identity is not None else {}),
        **(
            {
                "recap_advantage_metadata_sha256": data_config.recap_advantage_metadata_sha256,
                "recap_advantage_payload_sha256": file_sha256(
                    pathlib.Path(data_config.recap_advantage_root) / "advantage.parquet"
                ),
            }
            if data_config.recap_advantage_root
            else {}
        ),
        "repo_id": spec.repo_id,
        "frames": len(source),
        "episodes": info["total_episodes"],
        "files": _inventory(root, files, digest=dataset_digest),
        "tasks": [json.loads(line) for line in required[2].read_text().splitlines() if line.strip()],
        "frame_ids_sha256": hashlib.sha256(frame_ids.astype("<i8").tobytes()).hexdigest(),
    }, frame_ids


def _training_contract(config: _config.TrainConfig, data_config: _config.DataConfig) -> dict:
    # Destination paths and logging do not define the training trajectory. Data
    # and normalization identity are checked separately by content, not by path.
    values = {field.name: getattr(config, field.name) for field in dataclasses.fields(config)}
    for key in (
        "name",
        "project_name",
        "exp_name",
        "assets_base_dir",
        "checkpoint_base_dir",
        "resume",
        "overwrite",
        "wandb_enabled",
        "log_interval",
        "save_interval",
        "keep_period",
        "policy_metadata",
        "data",
    ):
        values.pop(key, None)
    values["data_transforms"] = {
        "repack": data_config.repack_transforms,
        "data": data_config.data_transforms,
        "model": data_config.model_transforms,
        "action_hz": data_config.action_hz,
        "action_sequence_keys": data_config.action_sequence_keys,
        "prompt_from_task": data_config.prompt_from_task,
        "use_quantile_norm": data_config.use_quantile_norm,
        "video_backend": data_config.video_backend,
    }
    if getattr(data_config, "dagger_bc", False):
        values["data_transforms"]["bc_supervision"] = {
            "version": "sharpa_demo_dagger_bc_v1",
            "roles": data_config.source_roles,
            "delta_arms": data_config.delta_arms,
            "video_views": data_config.video_views,
        }
    if global_prompt := getattr(data_config, "global_prompt", None):
        values["data_transforms"]["global_prompt"] = global_prompt
    if getattr(data_config, "paper_bundle_sha256", None):
        values["paper_bundle_sha256"] = data_config.paper_bundle_sha256
    return json.loads(_json_bytes(values))


def prepare_run(
    config: _config.TrainConfig,
    data_config: _config.DataConfig,
    source: Any,
    indices: np.ndarray,
    *,
    resuming: bool,
) -> dict:
    """Persist or validate the exact finite plan before creating any iterator.

    A resumed run must retain its original budget, seeds, data, transforms, code
    and normalization. A changed experiment gets a new experiment directory.
    """
    dataset, frame_ids = _source_identity(data_config, source)
    norm_bytes = _json_bytes(data_config.norm_stats)
    dataset_bytes = _json_bytes(dataset)
    sampler_ver = sampling.sampler_version(config.sampling_mode)
    contract = {
        "sampler_version": sampler_ver,
        "training": _training_contract(config, data_config),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "norm_sha256": hashlib.sha256(norm_bytes).hexdigest(),
        "plan_indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
        "code": _code_inventory(config),
    }
    unique = len(np.unique(indices))
    summary = {
        "sampler_version": sampler_ver,
        "total_samples": len(indices),
        "dataset_frames": len(source),
        "planned_unique_frames": unique,
        "planned_coverage": unique / len(source),
        "steps_for_first_pass": (
            (len(source) + config.batch_size - 1) // config.batch_size
            if config.sampling_mode == "epoch_shuffle"
            else None
        ),
        "dataset_sha256": contract["dataset_sha256"],
        "norm_sha256": contract["norm_sha256"],
        "plan_indices_sha256": contract["plan_indices_sha256"],
    }
    if config.sampling_mode in sampling.GROUPED_MODES:
        probabilities, _ = sampling.group_partitions(
            frame_ids[:, 0],
            config.sampling_groups,
            source_episode_ids=getattr(source, "sampling_source_episode_ids", None),
        )
        summary["group_samples"] = {
            group.name: int(np.isin(frame_ids[indices, 0], group.episodes).sum()) for group in config.sampling_groups
        }
        if sampling.has_nonuniform_loss_weights(config.sampling_groups):
            summary["group_loss_weights"] = {group.name: group.loss_weight for group in config.sampling_groups}
        if config.sampling_mode in sampling.STRATIFIED_MODES:
            quotas = sampling.stratified_batch_quotas(
                probabilities, batch_size=config.batch_size, num_steps=config.num_train_steps
            )
            summary["group_batch_quota_range"] = {
                group.name: [int(quotas[:, i].min()), int(quotas[:, i].max())]
                for i, group in enumerate(config.sampling_groups)
            }
    directory = pathlib.Path(config.checkpoint_dir) / "reproducibility"
    if directory.exists():
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["contract"] != contract:
            changed = [key for key in contract if manifest["contract"].get(key) != contract[key]]
            migration_path = os.environ.get("PI05_INPUT_EXECUTION_MIGRATION")
            if not resuming or not migration_path:
                raise ValueError(
                    f"Reproducibility contract changed: {changed}. Use a new exp_name for a changed experiment."
                )
            from openpi.training.input_migration import validate_migration

            migration = validate_migration(manifest["contract"], contract, migration_path)
            migration_dir = directory / "input_execution_migrations"
            migration_dir.mkdir(exist_ok=True)
            migration_file = migration_dir / (hashlib.sha256(_json_bytes(migration)).hexdigest() + ".json")
            if not migration_file.exists():
                migration_file.write_bytes(_json_bytes(migration))
            logging.info("Verified pixel-equivalent input execution migration: %s", migration_file)
        for name, expected in manifest["artifacts"].items():
            if file_sha256(directory / name) != expected:
                raise ValueError(f"Reproducibility artifact changed: {name}")
        logging.info("Verified existing sampling plan: %s", directory)
        return summary
    if resuming:
        raise ValueError("Missing reproducibility artifacts: cannot resume a legacy run with epoch_shuffle")

    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = pathlib.Path(tempfile.mkdtemp(prefix=".reproducibility-", dir=directory.parent))
    try:
        (staging / "dataset_manifest.json").write_bytes(dataset_bytes)
        (staging / "norm_stats.json").write_bytes(norm_bytes)
        (staging / "effective_config.json").write_bytes(_json_bytes(config))
        (staging / "summary.json").write_bytes(_json_bytes(summary))
        np.save(staging / "sample_indices.npy", indices, allow_pickle=False)
        with (staging / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("position", "step", "batch_offset", "dataset_id", "dataset_index", "episode_index", "frame_index")
            )
            for position, index in enumerate(indices):
                episode, frame = frame_ids[index]
                writer.writerow(
                    (
                        position,
                        position // config.batch_size,
                        position % config.batch_size,
                        dataset["repo_id"],
                        int(index),
                        int(episode),
                        int(frame),
                    )
                )
        repo_root = pathlib.Path(__file__).resolve().parents[3]
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=False
        ).stdout.strip()
        manifest = {
            "contract": contract,
            "git_commit": revision,
            "artifacts": _inventory(staging, list(staging.iterdir())),
        }
        (staging / "manifest.json").write_bytes(_json_bytes(manifest))
        staging.rename(directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    logging.info("Saved sampling audit to %s: %s", directory, summary)
    if unique < len(source):
        logging.warning(
            "Training budget covers only %d/%d observation frames; increase num_train_steps", unique, len(source)
        )
    return summary
