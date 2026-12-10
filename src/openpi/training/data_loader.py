from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextlib import nullcontext
import dataclasses
import importlib.util
import logging
import multiprocessing
import os
import pathlib
import sys
import typing
from typing import Any, Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training.dataset_collection import collection_layout
from openpi.training.dataset_collection import validate_collection_features
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.training.sampling as _sampling
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def seek(self, completed_steps: int) -> None:
        """Position an opt-in deterministic loader before creating its iterator."""

    def prepare_reproducibility(self, config: _config.TrainConfig, *, resuming: bool) -> dict:
        """Save or verify the deterministic sampling contract."""

    def sampling_progress(self, completed_steps: int) -> dict:
        """Report actual consumed sample coverage from a deterministic plan."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class WeightedConcatDataset(torch.utils.data.ConcatDataset):
    """Concatenate datasets and expose per-frame weights for random sampling.

    Each source dataset constructs its own action windows before concatenation,
    so a future action window cannot cross a dataset boundary.
    """

    def __init__(self, datasets: Sequence[Dataset], weights: Sequence[float]):
        if len(datasets) != len(weights) or not datasets:
            raise ValueError("datasets and weights must have the same non-zero length")
        super().__init__(typing.cast(Sequence[torch.utils.data.Dataset], datasets))
        if any(len(dataset) == 0 for dataset in datasets):
            raise ValueError("Weighted LeRobot datasets must not be empty")
        normalized = np.asarray(weights, dtype=np.float64)
        normalized /= normalized.sum()
        self.sample_weights = np.concatenate(
            [
                np.full(len(dataset), weight / len(dataset), dtype=np.float64)
                for dataset, weight in zip(datasets, normalized, strict=True)
            ]
        )
        self.dataset_probabilities = tuple(float(weight) for weight in normalized)


class CollectionDataset(torch.utils.data.ConcatDataset):
    """Concatenate independent windows, with collision-free IDs for sampling/audit."""

    def __init__(self, datasets, specs, *, complete_horizon=1):
        super().__init__(datasets)
        self.sources = []
        ids = []
        self.layout = collection_layout([spec.root for spec in specs])
        validate_collection_features([item["info"] for item in self.layout])
        for dataset, layout in zip(datasets, self.layout, strict=True):
            source = dataset
            while isinstance(source, TransformedDataset):
                source = source._dataset  # noqa: SLF001
            self.sources.append(source)
            columns = source.hf_dataset.select_columns(["episode_index", "frame_index"]).with_format("numpy")[:]
            episodes = np.asarray(columns["episode_index"], dtype=np.int64)
            unique, counts = np.unique(episodes, return_counts=True)
            expected = {
                row["episode_index"]: count
                for row in layout["episodes"]
                if (count := _sampling.complete_window_count(row["length"], complete_horizon))
            }
            if (
                dict(zip(unique.tolist(), counts.tolist(), strict=True)) != expected
                or len(episodes) != len(source)
                or getattr(source, "source_total_frames", len(source)) != layout["info"]["total_frames"]
            ):
                raise ValueError("Loaded collection windows differ from episode metadata")
            ids.append(np.column_stack(([layout["mapping"][int(e)] for e in episodes], columns["frame_index"])))
        self.frame_ids = np.concatenate(ids).astype(np.int64)
        if not len(self.frame_ids):
            raise ValueError("Dataset collection contains no complete action windows")


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


@dataclasses.dataclass(frozen=True)
class _PromptFromTask:
    def __call__(self, data: dict) -> dict:
        if "task" not in data:
            raise ValueError('Cannot extract prompt without "task"')
        return {**data, "prompt": data["task"]}


def _load_local_dataset_module(module_path: pathlib.Path) -> Any:
    # Use a stable, path-derived module name so repeated loads in the same process reuse it.
    module_name = f"_openpi_local_dataset_{abs(hash(module_path.resolve()))}"
    if (existing := sys.modules.get(module_name)) is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local dataset module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class LocalLeRobotDataset(Dataset):
    """Adapter around a dataset's bundled ``dataloader.py`` (legacy LeRobot layout).

    The bundled loader module is imported dynamically, which is not importable by
    name in ``spawn``-based worker processes. To stay picklable, the inner dataset
    is dropped in ``__getstate__`` and rebuilt in each worker via ``__setstate__``.
    """

    def __init__(
        self,
        root: pathlib.Path,
        loader_filename: str,
        vector_keys: Sequence[str],
        video_keys: Sequence[str],
        action_horizon: int,
    ):
        self._root = pathlib.Path(root)
        self._loader_filename = loader_filename
        self._vector_keys = tuple(vector_keys)
        self._video_keys = tuple(video_keys)
        self._action_horizon = action_horizon
        self._inner = None
        self._ensure_inner()

    def _ensure_inner(self) -> None:
        if self._inner is None:
            module = _load_local_dataset_module(self._root / self._loader_filename)
            self._inner = module.LeRobotEpisodeDataset(
                root=self._root,
                vector_keys=self._vector_keys,
                video_keys=self._video_keys,
                action_horizon=self._action_horizon,
            )

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # The inner dataset holds an un-picklable module reference / video handles.
        state["_inner"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._ensure_inner()

    def __getitem__(self, index: SupportsIndex) -> dict:
        self._ensure_inner()
        return self._inner[index]

    def __len__(self) -> int:
        self._ensure_inner()
        return len(self._inner)


def _create_local_dataset(data_config: _config.DataConfig, action_horizon: int) -> Dataset:
    root = pathlib.Path(typing.cast(str, data_config.repo_id))
    dataset: Dataset = LocalLeRobotDataset(
        root=root,
        loader_filename=typing.cast(str, data_config.local_dataset_loader),
        vector_keys=("observation.state", "action"),
        video_keys=data_config.local_dataset_video_keys,
        action_horizon=action_horizon,
    )
    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_PromptFromTask()])
    return dataset


def create_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    *,
    sampling_mode: str = "legacy",
) -> Dataset:
    """Create a dataset for training."""
    if data_config.recap_experience_root:
        from openpi.training.recap_experience_policy import ExperienceDataset

        return ExperienceDataset(data_config, model_config)
    if getattr(data_config, "recap_policy", False):
        from openpi.training.recap_policy import RecapPolicyDataset

        return RecapPolicyDataset(data_config, model_config)
    if getattr(data_config, "dagger_bc", False):
        from openpi.training.dagger_bc import BcDataset

        return BcDataset(data_config, action_horizon)
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)
    if sampling_mode in _sampling.PLAN_MODES and (
        data_config.local_dataset_loader is not None
        or not data_config.lerobot_datasets
        or any(spec.root is None for spec in data_config.lerobot_datasets)
    ):
        raise ValueError("Deterministic sampling requires standard LeRobot datasets with explicit local roots")
    if data_config.local_dataset_loader is not None and data_config.lerobot_datasets:
        raise ValueError("Weighted LeRobot datasets do not support local_dataset_loader")
    if data_config.local_dataset_loader is not None:
        return _create_local_dataset(data_config, action_horizon)

    complete_windows = getattr(data_config, "paper_complete_windows", False)

    def create_one(
        dataset_repo_id: str, dataset_root: str | None = None
    ) -> tuple[Dataset, lerobot_dataset.LeRobotDatasetMetadata]:
        dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(dataset_repo_id, root=dataset_root)
        local_recap = "recap.local01_known" in dataset_meta.features
        if local_recap != data_config.recap_local:
            raise ValueError("Local RECAP requires recap_local=True and standard local-recap-lerobot-v1 data")
        if local_recap and dataset_meta.info.get("local_recap_format") != "local-recap-lerobot-v1":
            raise ValueError("Unsupported Local RECAP LeRobot protocol")
        if "dagger.action_mask" in dataset_meta.features:
            raise ValueError("DAgger data requires the mask-aware Sharpa BC adapter")
        action_hz = data_config.action_hz or dataset_meta.fps
        if not np.isfinite(action_hz) or action_hz <= 0 or action_hz > dataset_meta.fps:
            raise ValueError(
                f"Action rate must be finite and in (0, {dataset_meta.fps}], got {action_hz} for {dataset_repo_id}"
            )
        # LeRobot v2 action windows are indexed on the source FPS grid. Pick the
        # nearest representable source timestamp for every requested action tick.
        action_delta_timestamps = [
            round(t * dataset_meta.fps / action_hz) / dataset_meta.fps for t in range(action_horizon)
        ]
        video_views = getattr(data_config, "video_views", None)
        cache_root = os.environ.get("PI05_RGB_FRAME_CACHE")
        reuse_pyav = video_views is not None and data_config.video_backend == "pyav"
        dataset_type = lerobot_dataset.LeRobotDataset
        cache_options = {}
        if cache_root or reuse_pyav:
            from openpi.training.frame_cache import CachedLeRobotDataset

            dataset_type = CachedLeRobotDataset
            cache_options = {"cache_root": cache_root, "reuse_pyav": reuse_pyav}
        dataset: Dataset = dataset_type(
            dataset_repo_id,
            root=dataset_root,
            delta_timestamps=dict.fromkeys(data_config.action_sequence_keys, action_delta_timestamps),
            video_backend=data_config.video_backend,
            **cache_options,
        )
        if video_views == 3:
            # This metadata instance is private to the loader. Skip the ROI stream entirely.
            features = {
                key: spec for key, spec in dataset.meta.features.items() if key != "observation.images.interaction"
            }
            dataset.meta.info = {**dataset.meta.info, "features": features}
        if complete_windows:
            from openpi.training.delta_paper import CompleteWindows

            if action_hz != dataset_meta.fps:
                raise ValueError("Paper windows require source-rate action sampling")
            dataset = CompleteWindows(dataset, action_horizon, allow_empty=len(data_config.lerobot_datasets) > 1)
        view = getattr(data_config, "task_view", None)
        if view is not None:
            from openpi.training.task_view import TaskViewDataset

            if len(data_config.lerobot_datasets) != 1 or action_hz != dataset_meta.fps:
                raise ValueError("Task views require one dataset with action_hz equal to source FPS")
            dataset = TaskViewDataset(dataset, view, action_horizon)
        elif global_prompt := getattr(data_config, "global_prompt", None):
            from openpi.training.current_rgb import FixedGlobalPrompt

            dataset = TransformedDataset(dataset, [FixedGlobalPrompt(global_prompt)])
        elif data_config.prompt_from_task:
            dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])
        return dataset, dataset_meta

    if not data_config.lerobot_datasets:
        return create_one(repo_id)[0]

    datasets_and_meta = [create_one(spec.repo_id, spec.root) for spec in data_config.lerobot_datasets]
    datasets = [item[0] for item in datasets_and_meta]
    if sampling_mode in _sampling.PLAN_MODES and len(datasets) == 1:
        return datasets[0]
    metas = [item[1] for item in datasets_and_meta]
    reference = metas[0]
    required_keys = {"observation.state", *data_config.action_sequence_keys, *reference.camera_keys}
    for spec, meta in zip(data_config.lerobot_datasets[1:], metas[1:], strict=True):
        if meta.fps != reference.fps:
            raise ValueError(f"{spec.repo_id}: fps {meta.fps} does not match {reference.fps}")
        if set(meta.camera_keys) != set(reference.camera_keys):
            raise ValueError(f"{spec.repo_id}: camera keys do not match the first dataset")
        for key in required_keys:
            if key not in meta.features or key not in reference.features:
                raise ValueError(f"{spec.repo_id}: required feature {key!r} is missing")
            expected = reference.features[key]
            actual = meta.features[key]
            if actual["dtype"] != expected["dtype"] or tuple(actual["shape"]) != tuple(expected["shape"]):
                raise ValueError(f"{spec.repo_id}: feature {key!r} is incompatible with the first dataset")
    logging.info(
        "Weighted LeRobot mixture: %s",
        ", ".join(
            f"{spec.repo_id}={spec.weight:g} ({len(dataset)} frames)"
            for spec, dataset in zip(data_config.lerobot_datasets, datasets, strict=True)
        ),
    )
    if sampling_mode in _sampling.PLAN_MODES:
        return CollectionDataset(
            datasets, data_config.lerobot_datasets, complete_horizon=action_horizon if complete_windows else 1
        )
    return WeightedConcatDataset(datasets, [spec.weight for spec in data_config.lerobot_datasets])


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    if data_config.recap_experience_root:
        if skip_norm_stats:
            raise ValueError("Experience uses checkpoint-owned norm stats")
        return dataset
    if getattr(data_config, "recap_policy", False):
        if skip_norm_stats:
            raise ValueError("RECAP policy batches bind explicit normalization")
        return dataset  # Owns shared strict tokenization, normalization and masks.
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    pipeline = [
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]
    if data_config.recap_local:
        from openpi.training.local_recap import AdvantageCondition
        from openpi.training.local_recap import PreserveLocalSupervision

        conditioner = None
        if data_config.recap_advantage_root:
            conditioner = AdvantageCondition(
                data_config.lerobot_datasets[0].root,
                data_config.recap_advantage_root,
                data_config.recap_advantage_metadata_sha256,
            )
        return TransformedDataset(dataset, [PreserveLocalSupervision(_transforms.compose(pipeline), conditioner)])
    if getattr(data_config, "dagger_bc", False):
        from openpi.training.dagger_bc import PreserveSupervision

        return TransformedDataset(dataset, [PreserveSupervision(_transforms.compose(pipeline))])
    return TransformedDataset(dataset, pipeline)


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if config.sampling_mode in _sampling.PLAN_MODES and (framework != "jax" or data_config.rlds_data_dir is not None):
        raise ValueError(
            "Deterministic sampling currently supports the JAX training entry point with a LeRobot dataset"
        )
    if framework != "jax" and (config.model_seed is not None or config.augmentation_seed is not None):
        raise ValueError("Independent model/augmentation seeds currently require the JAX training entry point")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed if config.data_seed is None else config.data_seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
        sampling_mode=config.sampling_mode,
        sampling_groups=config.sampling_groups,
        num_train_steps=config.num_train_steps,
    )


class _AttachLossWeightDataset(Dataset[T_co]):
    """Attach per-frame loss weights after transforms without modifying source data."""

    def __init__(self, dataset: Dataset, loss_weights: np.ndarray):
        self._dataset = dataset
        self._loss_weights = np.asarray(loss_weights, dtype=np.float32)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        sample = dict(self._dataset[index])
        sample["loss_weight"] = self._loss_weights[int(index)]
        return sample

    def __len__(self) -> int:
        return len(self._dataset)


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    sampling_mode: str = "legacy",
    sampling_groups: tuple[_sampling.SamplingGroup, ...] = (),
    num_train_steps: int | None = None,
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
        sampling_mode: Legacy sampling or a finite stream of shuffled epochs with no dropped tail.
        num_train_steps: Total plan budget; required for epoch_shuffle, independent of num_batches.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config, sampling_mode=sampling_mode)
    source_dataset = dataset
    sample_weights = getattr(dataset, "sample_weights", None)
    stratified_spec = None
    frame_loss_weights = None
    if sampling_mode in _sampling.GROUPED_MODES:
        source = source_dataset
        while isinstance(source, TransformedDataset):
            source = source._dataset  # noqa: SLF001
        episode_ids = (
            source.frame_ids[:, 0]
            if isinstance(source, CollectionDataset)
            else source.hf_dataset.select_columns(["episode_index"]).with_format("numpy")[:]["episode_index"]
        )
        source_episode_ids = getattr(source, "sampling_source_episode_ids", None)
        if sampling_mode == "weighted_replacement":
            sample_weights = _sampling.group_frame_weights(
                episode_ids, sampling_groups, source_episode_ids=source_episode_ids
            )
        else:
            stratified_spec = _sampling.group_partitions(
                episode_ids, sampling_groups, source_episode_ids=source_episode_ids
            )
        frame_loss_weights = _sampling.group_frame_loss_weights(
            episode_ids, sampling_groups, source_episode_ids=source_episode_ids
        )
    elif sampling_groups:
        raise ValueError(f"sampling_groups requires a grouped sampling mode ({', '.join(_sampling.GROUPED_MODES)})")
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)
    if frame_loss_weights is not None:
        dataset = _AttachLossWeightDataset(dataset, frame_loss_weights)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        sample_weights=sample_weights,
        stratified_spec=stratified_spec,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
        sampling_mode=sampling_mode,
        num_train_steps=num_train_steps,
        split_worker_batches=framework == "jax" and getattr(data_config, "video_views", None) is not None,
    )

    return DataLoaderImpl(data_config, data_loader, source_dataset=source_dataset)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class _WorkerBatchSampler:
    """Split each complete training batch into ordered, nearly equal worker tasks."""

    def __init__(self, batches: torch.utils.data.BatchSampler, chunks: int, batch_size: int):
        self._batches = batches
        self._ranges = [(i * batch_size // chunks, (i + 1) * batch_size // chunks) for i in range(chunks)]

    def __iter__(self) -> Iterator[list[int]]:
        for batch in self._batches:
            for start, end in self._ranges:
                yield batch[start:end]

    def __len__(self) -> int:
        return len(self._batches) * len(self._ranges)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        sample_weights: np.ndarray | None = None,
        stratified_spec: tuple[np.ndarray, tuple[np.ndarray, ...]] | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
        sampling_mode: str = "legacy",
        num_train_steps: int | None = None,
        split_worker_batches: bool = False,
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
            sampling_mode: epoch_shuffle builds a finite plan and supports seeking by completed steps.
            num_train_steps: Total batch budget of that plan, including already completed steps on resume.
            split_worker_batches: Distribute a training batch across CPU-only worker processes.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size and sampling_mode == "legacy":
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches
        self._local_batch_size = local_batch_size
        self._cpu_workers = split_worker_batches and num_workers > 0
        self._worker_chunks = max(1, min(num_workers, local_batch_size)) if self._cpu_workers else 1
        self.plan_sampler = None

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        if sampling_mode in _sampling.PLAN_MODES:
            if sampler is not None or num_train_steps is None:
                raise ValueError("Deterministic sampling requires num_train_steps and no external sampler")
            if sampling_mode == "epoch_shuffle" and sample_weights is not None:
                raise ValueError("epoch_shuffle requires num_train_steps and cannot be combined with weighted sampling")
            budget = num_train_steps * local_batch_size
            if sampling_mode == "weighted_replacement":
                if sample_weights is None or len(sample_weights) != len(dataset):
                    raise ValueError("weighted_replacement requires one weight per loaded frame")
                plan = _sampling.weighted_replacement_indices(sample_weights, seed=seed, num_samples=budget)
            elif sampling_mode in _sampling.STRATIFIED_MODES:
                if stratified_spec is None:
                    raise ValueError(f"{sampling_mode} requires stratified group partitions")
                probabilities, group_indices = stratified_spec
                if any(
                    len(members) == 0 or int(members.min()) < 0 or int(members.max()) >= len(dataset)
                    for members in group_indices
                ):
                    raise ValueError(f"{sampling_mode} group indices outside dataset bounds")
                plan = _sampling.stratified_batch_indices(
                    probabilities,
                    group_indices,
                    batch_size=local_batch_size,
                    num_steps=num_train_steps,
                    seed=seed,
                    replacement=(sampling_mode == "stratified_batch_replacement"),
                )
            else:
                plan = _sampling.epoch_shuffle_indices(len(dataset), seed=seed, num_samples=budget)
            self.plan_sampler = _sampling.PlanSampler(plan)
            sampler = self.plan_sampler
        elif sampling_mode != "legacy":
            raise ValueError(f"Unknown sampling mode: {sampling_mode}")
        elif sample_weights is not None:
            if sampler is not None:
                raise NotImplementedError("Weighted LeRobot sampling with distributed PyTorch is not supported")
            sampler = torch.utils.data.WeightedRandomSampler(
                torch.as_tensor(sample_weights, dtype=torch.double),
                num_samples=len(dataset),
                replacement=True,
                generator=generator,
            )
        if self._worker_chunks > 1:
            if sampler is None:
                sampler = (
                    torch.utils.data.RandomSampler(dataset, generator=generator)
                    if shuffle
                    else torch.utils.data.SequentialSampler(dataset)
                )
            batches = torch.utils.data.BatchSampler(sampler, local_batch_size, drop_last=True)
            batch_options = {"batch_sampler": _WorkerBatchSampler(batches, self._worker_chunks, local_batch_size)}
            logging.info(
                "Ordered prefetch: %d worker tasks per batch with %d CPU workers",
                self._worker_chunks,
                num_workers,
            )
        else:
            batch_options = {
                "batch_size": local_batch_size,
                "shuffle": sampler is None and shuffle,
                "sampler": sampler,
                "drop_last": self.plan_sampler is None,
            }
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            generator=generator,
            **batch_options,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            with _cpu_worker_environment() if self._cpu_workers else nullcontext():
                data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                if self._worker_chunks > 1:
                    chunks = [batch] + [next(data_iter) for _ in range(self._worker_chunks - 1)]
                    batch = jax.tree.map(lambda *leaves: np.concatenate(leaves, axis=0), *chunks)
                    del chunks
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)
            if self.plan_sampler is not None:
                return

    def seek(self, completed_steps: int) -> None:
        if self.plan_sampler is None:
            raise ValueError("Exact sample-position resume requires deterministic sampling")
        self.plan_sampler.seek(completed_steps * self._local_batch_size)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


@contextmanager
def _cpu_worker_environment():
    """Set the backend before spawned children import JAX, then restore the trainer environment."""
    values = {"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(
        self,
        data_config: _config.DataConfig,
        data_loader: TorchDataLoader | RLDSDataLoader,
        *,
        source_dataset: Dataset | None = None,
    ):
        self._data_config = data_config
        self._data_loader = data_loader
        self._source_dataset = source_dataset

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            if self._data_config.recap_local:
                from openpi.training.local_recap import LocalRecapBatch

                yield LocalRecapBatch(
                    _model.Observation.from_dict(batch),
                    batch["actions"],
                    batch.get("loss_weight", np.ones(batch["actions"].shape[0], np.float32)),
                    batch["bc_action_weight"],
                    batch["recap_supervision"],
                )
                continue
            if "bc_action_weight" in batch:
                yield (
                    _model.Observation.from_dict(batch),
                    batch["actions"],
                    batch.get("loss_weight", np.ones(batch["actions"].shape[0], np.float32)),
                    batch["bc_action_weight"],
                )
            elif "loss_weight" in batch:
                yield _model.Observation.from_dict(batch), batch["actions"], batch["loss_weight"]
            else:
                yield _model.Observation.from_dict(batch), batch["actions"]

    def seek(self, completed_steps: int) -> None:
        if not isinstance(self._data_loader, TorchDataLoader):
            raise ValueError("Exact sample-position resume requires TorchDataLoader")
        self._data_loader.seek(completed_steps)

    def sampling_progress(self, completed_steps: int) -> dict:
        loader = self._data_loader
        if not isinstance(loader, TorchDataLoader) or loader.plan_sampler is None:
            raise ValueError("Sampling progress requires deterministic sampling")
        consumed = completed_steps * loader._local_batch_size  # noqa: SLF001
        unique = loader.plan_sampler.unique_count(consumed)
        return {
            "sampling/consumed_samples": consumed,
            "sampling/consumed_unique_frames": unique,
            "sampling/consumed_coverage": unique / len(self._source_dataset),
        }

    def prepare_reproducibility(self, config: _config.TrainConfig, *, resuming: bool) -> dict:
        from openpi.training import reproducibility

        loader = self._data_loader
        if not isinstance(loader, TorchDataLoader) or loader.plan_sampler is None:
            raise ValueError("Sampling audit requires deterministic sampling")
        source = self._source_dataset
        while isinstance(source, TransformedDataset):
            source = source._dataset  # noqa: SLF001 -- unwrap our length-preserving transforms
        return reproducibility.prepare_run(
            config, self._data_config, source, loader.plan_sampler.indices, resuming=resuming
        )
