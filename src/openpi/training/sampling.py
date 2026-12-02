"""Versioned, finite sampling plans independent of worker state and prefetching.

Indices describe observation/action-window start frames, not every action target
inside a window. Consecutive shuffled epochs form one stream; batches may span
epoch boundaries, so no tail frames are dropped.
"""

from collections.abc import Iterator
from dataclasses import dataclass
import math

import numpy as np
import torch

SAMPLER_VERSION = "epoch_shuffle_pcg64_v1"
WEIGHTED_SAMPLER_VERSION = "weighted_replacement_pcg64_v1"
STRATIFIED_SHUFFLE_SAMPLER_VERSION = "stratified_batch_shuffle_pcg64_v1"
STRATIFIED_REPLACEMENT_SAMPLER_VERSION = "stratified_batch_replacement_pcg64_v1"

STRATIFIED_MODES = ("stratified_batch_shuffle", "stratified_batch_replacement")
GROUPED_MODES = ("weighted_replacement", *STRATIFIED_MODES)
PLAN_MODES = ("epoch_shuffle", *GROUPED_MODES)

SAMPLER_VERSIONS = {
    "epoch_shuffle": SAMPLER_VERSION,
    "weighted_replacement": WEIGHTED_SAMPLER_VERSION,
    "stratified_batch_shuffle": STRATIFIED_SHUFFLE_SAMPLER_VERSION,
    "stratified_batch_replacement": STRATIFIED_REPLACEMENT_SAMPLER_VERSION,
}


def sampler_version(mode: str) -> str:
    if mode not in SAMPLER_VERSIONS:
        raise ValueError(f"Unknown deterministic sampling mode: {mode}")
    return SAMPLER_VERSIONS[mode]


def complete_window_count(length: int, horizon: int) -> int:
    return max(0, length - horizon + 1)


@dataclass(frozen=True)
class SamplingGroup:
    """One disjoint episode group; weight controls its total sampling probability."""

    name: str
    episodes: tuple[int, ...]
    weight: float
    loss_weight: float = 1.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Sampling group name must be nonempty")
        if not self.episodes or any(type(i) is not int or i < 0 for i in self.episodes):
            raise ValueError("Sampling group episodes must be nonempty nonnegative integer IDs")
        if len(set(self.episodes)) != len(self.episodes):
            raise ValueError("Duplicate episodes in sampling group")
        if isinstance(self.weight, bool) or not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Sampling group weight must be finite and positive")
        if isinstance(self.loss_weight, bool) or not math.isfinite(self.loss_weight) or self.loss_weight <= 0:
            raise ValueError("Sampling group loss_weight must be finite and positive")


def has_nonuniform_loss_weights(groups: tuple[SamplingGroup, ...]) -> bool:
    return any(group.loss_weight != 1.0 for group in groups)


def validate_groups(groups: tuple[SamplingGroup, ...]) -> None:
    if not groups:
        raise ValueError("Grouped sampling requires sampling_groups")
    names, episodes = set(), set()
    for group in groups:
        if not isinstance(group, SamplingGroup):
            raise ValueError("sampling_groups must contain SamplingGroup objects")
        if group.name in names:
            raise ValueError("Duplicate sampling group name")
        if episodes.intersection(group.episodes):
            raise ValueError("Sampling group episodes overlap")
        names.add(group.name)
        episodes.update(group.episodes)


def group_probabilities(groups: tuple[SamplingGroup, ...]) -> np.ndarray:
    validate_groups(groups)
    probabilities = np.asarray([group.weight for group in groups], dtype=np.float64)
    probabilities /= probabilities.max()
    probabilities /= probabilities.sum()
    if np.any(probabilities <= 0):
        raise ValueError("Sampling group weights have an unsupported dynamic range")
    return probabilities


def group_partitions(
    episode_ids, groups: tuple[SamplingGroup, ...], *, source_episode_ids=None
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Validate full episode coverage and return normalized probabilities and frame indices per group."""
    validate_groups(groups)
    episode_ids = np.asarray(episode_ids)
    if episode_ids.ndim != 1 or episode_ids.dtype.kind not in "iu" or not len(episode_ids):
        raise ValueError("Sampling requires a nonempty integer episode ID vector")
    expected = {episode for group in groups for episode in group.episodes}
    actual = set(map(int, episode_ids))
    original = actual
    if source_episode_ids is not None:
        source_episode_ids = np.asarray(source_episode_ids)
        if source_episode_ids.ndim != 1 or source_episode_ids.dtype.kind not in "iu" or not len(source_episode_ids):
            raise ValueError("Sampling source episodes must be a nonempty integer ID vector")
        original = set(map(int, source_episode_ids))
        if not actual <= original:
            raise ValueError("Loaded sampling episodes are absent from the original source")
    if expected != original:
        coverage = "loaded" if source_episode_ids is None else "original source"
        raise ValueError(
            f"Sampling groups must cover exactly the {coverage} episodes; "
            f"missing from groups={sorted(original - expected)}, absent from data={sorted(expected - original)}"
        )
    probabilities = np.asarray([group.weight for group in groups], dtype=np.float64)
    probabilities /= probabilities.max()
    probabilities /= probabilities.sum()
    if np.any(probabilities <= 0):
        raise ValueError("Sampling group weights have an unsupported dynamic range")
    partitions = []
    for group in groups:
        indices = np.flatnonzero(np.isin(episode_ids, group.episodes)).astype(np.int64)
        if not len(indices):
            raise ValueError(f"Sampling group {group.name!r} contains no training frames after stage selection")
        partitions.append(indices)
    return probabilities, tuple(partitions)


def group_frame_weights(episode_ids, groups: tuple[SamplingGroup, ...], *, source_episode_ids=None) -> np.ndarray:
    """Divide each group probability uniformly across its loaded start frames.

    All loaded episodes must belong to exactly one group. Stage-filtered readers
    can provide the original IDs so full group coverage is validated before
    excluding empty episodes. Group probabilities still use the supplied weights.
    """
    probabilities, partitions = group_partitions(episode_ids, groups, source_episode_ids=source_episode_ids)
    weights = np.zeros(len(episode_ids), dtype=np.float64)
    for indices, probability in zip(partitions, probabilities, strict=True):
        weights[indices] = probability / len(indices)
    return weights


def group_frame_loss_weights(
    episode_ids, groups: tuple[SamplingGroup, ...], *, source_episode_ids=None
) -> np.ndarray | None:
    """Return per-frame loss weights when any group sets a non-unit loss_weight."""
    _, partitions = group_partitions(episode_ids, groups, source_episode_ids=source_episode_ids)
    if not has_nonuniform_loss_weights(groups):
        return None
    weights = np.empty(len(episode_ids), dtype=np.float32)
    for group, indices in zip(groups, partitions, strict=True):
        weights[indices] = np.float32(group.loss_weight)
    return weights


def stratified_batch_quotas(probabilities, *, batch_size: int, num_steps: int) -> np.ndarray:
    """Allocate exact per-step integer group quotas with deterministic error diffusion.

    Every step sums to batch_size, every group stays within [floor(B*p), ceil(B*p)]
    at each step and within 1 sample of its cumulative target, and extending
    num_steps preserves the prefix identically.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (
        probabilities.ndim != 1
        or not len(probabilities)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities <= 0)
        or batch_size <= 0
        or num_steps <= 0
    ):
        raise ValueError("Require positive finite probabilities, batch_size > 0 and num_steps > 0")
    probabilities = probabilities / probabilities.max()
    probabilities = probabilities / probabilities.sum()
    if np.any(probabilities <= 0):
        raise ValueError("Sampling group probabilities have an unsupported dynamic range")

    ideal = batch_size * probabilities
    base = np.floor(ideal).astype(np.int64)
    if int(base.sum()) > batch_size:
        # Only possible under floating-point rounding when every ideal share is near-integer.
        excess = int(base.sum()) - batch_size
        order = np.argsort(ideal - base, kind="stable")[:excess]
        base[order] -= 1
    rem_budget = int(batch_size - base.sum())
    frac = np.maximum(ideal - base, 0.0)

    quotas = np.broadcast_to(base, (num_steps, len(probabilities))).copy()
    if rem_budget == 0:
        return quotas

    extra = np.zeros(len(probabilities), dtype=np.int64)
    for step in range(num_steps):
        credit = (step + 1) * frac - extra
        chosen = np.argsort(-credit, kind="stable")[:rem_budget]
        quotas[step, chosen] += 1
        extra[chosen] += 1
    return quotas


def _epoch_shuffle_stream(size: int, *, seed_components: tuple[int, ...], num_samples: int) -> np.ndarray:
    indices = np.empty(num_samples, dtype=np.int64)
    for epoch, start in enumerate(range(0, num_samples, size)):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*seed_components, epoch])))
        count = min(size, num_samples - start)
        indices[start : start + count] = rng.permutation(size)[:count]
    return indices


def stratified_batch_indices(
    probabilities,
    group_indices: tuple[np.ndarray, ...],
    *,
    batch_size: int,
    num_steps: int,
    seed: int,
    replacement: bool = False,
) -> np.ndarray:
    """Build a deterministic per-batch stratified plan with within-batch shuffling.

    Extending num_steps preserves the exact prefix of the plan. When replacement=False,
    each group cycles through full shuffled epochs without replacement; when
    replacement=True, each group draws independently with replacement.
    """
    if not 0 <= seed < 2**32:
        raise ValueError("Require a uint32 seed")
    if len(group_indices) != len(probabilities) or not group_indices:
        raise ValueError("group_indices must match probabilities and be nonempty")
    validated_groups = []
    for members in group_indices:
        arr = np.asarray(members, dtype=np.int64)
        if arr.ndim != 1 or not len(arr) or np.any(arr < 0):
            raise ValueError("Each sampling group must contain nonempty nonnegative frame indices")
        validated_groups.append(arr)

    quotas = stratified_batch_quotas(probabilities, batch_size=batch_size, num_steps=num_steps)
    mode_tag = 1 if replacement else 0
    streams = []
    for group_idx, members in enumerate(validated_groups):
        total = int(quotas[:, group_idx].sum())
        if total == 0:
            streams.append(np.empty(0, dtype=np.int64))
        elif replacement:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, mode_tag, group_idx])))
            draws = rng.integers(0, len(members), size=total, dtype=np.int64)
            streams.append(members[draws])
        else:
            draws = _epoch_shuffle_stream(len(members), seed_components=(seed, mode_tag, group_idx), num_samples=total)
            streams.append(members[draws])

    plan = np.empty(num_steps * batch_size, dtype=np.int64)
    offsets = np.zeros(len(validated_groups), dtype=np.int64)
    batch_buf = np.empty(batch_size, dtype=np.int64)
    for step in range(num_steps):
        cursor = 0
        for group_idx, count in enumerate(quotas[step]):
            count_int = int(count)
            if count_int:
                start = int(offsets[group_idx])
                batch_buf[cursor : cursor + count_int] = streams[group_idx][start : start + count_int]
                offsets[group_idx] = start + count_int
                cursor += count_int
        step_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 2, step])))
        step_rng.shuffle(batch_buf)
        plan[step * batch_size : (step + 1) * batch_size] = batch_buf
    plan.flags.writeable = False
    return plan


def weighted_replacement_indices(weights, *, seed: int, num_samples: int) -> np.ndarray:
    """Fixed-seed, with-replacement frame plan with a budget-independent prefix."""
    weights = np.asarray(weights, dtype=np.float64)
    if (
        weights.ndim != 1
        or not len(weights)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or num_samples <= 0
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Require positive finite frame weights, budget and a uint32 seed")
    weights = weights / weights.max()
    cdf = np.cumsum(weights / weights.sum())
    cdf[-1] = 1.0
    rng = np.random.Generator(np.random.PCG64(seed))
    indices = np.searchsorted(cdf, rng.random(num_samples), side="right").astype(np.int64)
    indices.flags.writeable = False
    return indices


def epoch_shuffle_indices(size: int, *, seed: int, num_samples: int) -> np.ndarray:
    """Build a reproducible plan; extending the budget preserves its prefix."""
    if size <= 0 or num_samples <= 0 or not 0 <= seed < 2**32:
        raise ValueError("Require size > 0, num_samples > 0 and a uint32 seed")
    indices = np.empty(num_samples, dtype=np.int64)
    for epoch, start in enumerate(range(0, num_samples, size)):
        # Use an explicit generator and seed composition, not Python's salted hash.
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch])))
        count = min(size, num_samples - start)
        indices[start : start + count] = rng.permutation(size)[:count]
    indices.flags.writeable = False
    return indices


class PlanSampler(torch.utils.data.Sampler[int]):
    """Seek by consumed samples, never by the worker's prefetched cursor.

    Call seek only before creating the training iterator. Each iterator captures
    its own start offset so a previous iterator cannot move the new cursor.
    """

    def __init__(self, indices: np.ndarray):
        self.indices = indices
        self._start = 0
        self._first_visits = None

    def unique_count(self, consumed: int) -> int:
        """Actual distinct start frames in a consumed prefix, including replacement draws."""
        if not 0 <= consumed <= len(self.indices):
            raise ValueError("Consumed sample count outside plan")
        if self._first_visits is None:
            self._first_visits = np.sort(np.unique(self.indices, return_index=True)[1])
        return int(np.searchsorted(self._first_visits, consumed))

    def seek(self, start: int) -> None:
        if not 0 <= start <= len(self.indices):
            raise ValueError(f"Sample offset {start} outside [0, {len(self.indices)}]")
        self._start = start

    def __iter__(self) -> Iterator[int]:
        return (int(index) for index in self.indices[self._start :])

    def __len__(self) -> int:
        return len(self.indices) - self._start
