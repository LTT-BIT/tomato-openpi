import dataclasses

import numpy as np
import pytest

from openpi.training import config
from openpi.training import data_loader
from openpi.training import sampling


@pytest.mark.parametrize("size", [1, 3, 8, 11])
def test_full_epochs_and_budget_prefix(size):
    indices = sampling.epoch_shuffle_indices(size, seed=42001, num_samples=size * 3 + 2)
    for epoch in range(3):
        np.testing.assert_array_equal(np.sort(indices[epoch * size : (epoch + 1) * size]), np.arange(size))
    np.testing.assert_array_equal(
        indices[: size + 1], sampling.epoch_shuffle_indices(size, seed=42001, num_samples=size + 1)
    )


def test_seed_and_seek():
    plan = sampling.epoch_shuffle_indices(101, seed=42, num_samples=400)
    np.testing.assert_array_equal(plan, sampling.epoch_shuffle_indices(101, seed=42, num_samples=400))
    assert not np.array_equal(plan, sampling.epoch_shuffle_indices(101, seed=43, num_samples=400))
    sampler = sampling.PlanSampler(plan)
    sampler.seek(104)
    np.testing.assert_array_equal(list(sampler), plan[104:])
    sampler.seek(400)
    assert list(sampler) == []
    with pytest.raises(ValueError, match="offset"):
        sampler.seek(401)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("mode", sampling.PLAN_MODES)
def test_worker_prefetch_resume_and_tail(workers, mode):
    stratified = (
        (np.array([0.5, 0.5]), (np.arange(0, 5, dtype=np.int64), np.arange(5, 11, dtype=np.int64)))
        if mode in sampling.STRATIFIED_MODES
        else None
    )

    def make_loader():
        return data_loader.TorchDataLoader(
            list(range(11)),
            local_batch_size=4,
            num_workers=workers,
            sampling_mode=mode,
            sample_weights=np.arange(1, 12) if mode == "weighted_replacement" else None,
            stratified_spec=stratified,
            num_train_steps=7,
            seed=42,
            framework="pytorch",
        )

    full = np.stack([batch.numpy() for batch in make_loader()])
    assert full.shape == (7, 4)
    if mode == "epoch_shuffle":
        np.testing.assert_array_equal(np.sort(full.ravel()[:11]), np.arange(11))
    if mode in sampling.STRATIFIED_MODES:
        for batch in full:
            assert int(np.sum(batch < 5)) == 2
            assert int(np.sum(batch >= 5)) == 2
    loader = make_loader()
    iterator = iter(loader)
    prefix = np.stack([next(iterator).numpy() for _ in range(3)])
    # Workers may have already fetched the rest. Resume in a fresh loader anyway.
    resumed = make_loader()
    resumed.seek(3)
    suffix = np.stack([batch.numpy() for batch in resumed])
    np.testing.assert_array_equal(np.concatenate((prefix, suffix)), full)


def test_smaller_than_batch_is_still_complete():
    loader = data_loader.TorchDataLoader(
        [0, 1, 2], local_batch_size=8, sampling_mode="epoch_shuffle", num_train_steps=2, framework="pytorch"
    )
    assert [batch.shape for batch in loader] == [(8,), (8,)]


@pytest.mark.parametrize("mode", sampling.PLAN_MODES)
def test_split_worker_batches_preserve_order_and_resume(mode):
    options = {
        "local_batch_size": 5,
        "sampling_mode": mode,
        "sample_weights": np.arange(1, 12) if mode == "weighted_replacement" else None,
        "num_train_steps": 7,
        "seed": 42,
    }
    if mode in sampling.STRATIFIED_MODES:
        options["stratified_spec"] = (np.array([0.7, 0.3]), (np.arange(6), np.arange(6, 11)))
    dataset = list(range(11))
    expected = np.stack(list(data_loader.TorchDataLoader(dataset, **options)))
    loader = data_loader.TorchDataLoader(dataset, num_workers=2, split_worker_batches=True, **options)
    iterator = iter(loader)
    prefix = [next(iterator) for _ in range(3)]
    iterator.close()
    loader.seek(3)
    np.testing.assert_array_equal(np.stack([*prefix, *loader]), expected)


def test_legacy_weighted_behavior_unchanged():
    loader = data_loader.TorchDataLoader(
        list(range(11)), local_batch_size=4, sample_weights=np.ones(11), num_batches=3, framework="pytorch"
    )
    assert loader.torch_loader.sampler.replacement is True
    assert loader.torch_loader.drop_last is True
    assert len(list(loader)) == 3


def test_independent_data_seed():
    cfg = dataclasses.replace(
        config.get_config("debug"),
        sampling_mode="epoch_shuffle",
        seed=42,
        data_seed=42001,
        num_workers=0,
        num_train_steps=3,
    )
    first = data_loader.create_data_loader(cfg, skip_norm_stats=True)
    second = data_loader.create_data_loader(dataclasses.replace(cfg, seed=99, model_seed=8), skip_norm_stats=True)
    for (_, a), (_, b) in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_epoch_shuffle_rejects_missing_local_roots_and_other_frameworks():
    cfg = dataclasses.replace(config.get_config("debug"), sampling_mode="epoch_shuffle")
    with pytest.raises(ValueError, match="JAX"):
        data_loader.create_data_loader(cfg, framework="pytorch")
    data = config.DataConfig(
        repo_id="mixture",
        lerobot_datasets=(
            config.LeRobotDatasetSpec(repo_id="a", root="/unused/a"),
            config.LeRobotDatasetSpec(repo_id="b"),
        ),
    )
    with pytest.raises(ValueError, match="explicit local roots"):
        data_loader.create_torch_dataset(data, 2, cfg.model, sampling_mode="epoch_shuffle")


def test_group_probability_is_independent_of_group_frame_count():
    # A has 2 frames, B has 18; weights describe group mass, not per-frame mass.
    episodes = np.array([5, 5] + [9] * 18)
    groups = (sampling.SamplingGroup("A", (5,), 7), sampling.SamplingGroup("B", (9,), 3))
    weights = sampling.group_frame_weights(episodes, groups)
    assert weights[:2].sum() == pytest.approx(0.7)
    assert weights[2:].sum() == pytest.approx(0.3)
    plan = sampling.weighted_replacement_indices(weights, seed=42001, num_samples=100_000)
    assert np.mean(episodes[plan] == 5) == pytest.approx(0.7, abs=0.005)
    assert np.mean(plan == 0) == pytest.approx(0.35, abs=0.005)
    assert len(np.unique(plan)) < len(plan)  # with replacement
    np.testing.assert_array_equal(
        plan[:100], sampling.weighted_replacement_indices(weights, seed=42001, num_samples=100)
    )
    assert not np.array_equal(plan[:100], sampling.weighted_replacement_indices(weights, seed=42, num_samples=100))


@pytest.mark.parametrize("episodes", [(0, 0), (), (-1,), (True,), (1.5,)])
def test_invalid_group_episode_ids(episodes):
    with pytest.raises(ValueError, match="episodes"):
        sampling.SamplingGroup("A", episodes, 7)


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), True])
def test_invalid_group_weights(weight):
    with pytest.raises(ValueError, match="weight"):
        sampling.SamplingGroup("A", (0,), weight)


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        ((), "requires sampling_groups"),
        ((sampling.SamplingGroup("A", (0,), 7), sampling.SamplingGroup("A", (1,), 3)), "name"),
        ((sampling.SamplingGroup("A", (0,), 7), sampling.SamplingGroup("B", (0, 1), 3)), "overlap"),
        ((sampling.SamplingGroup("A", (0,), 7),), "cover exactly"),
        ((sampling.SamplingGroup("A", (0, 1, 2), 7),), "cover exactly"),
    ],
)
def test_invalid_group_partitions(groups, match):
    with pytest.raises(ValueError, match=match):
        sampling.group_frame_weights([0, 1, 1], groups)


@pytest.mark.parametrize("loss_weight", [0, -1, float("nan"), float("inf"), True])
def test_invalid_group_loss_weights(loss_weight):
    with pytest.raises(ValueError, match="loss_weight"):
        sampling.SamplingGroup("A", (0,), 1, loss_weight=loss_weight)


def test_group_frame_loss_weights_default_none_and_custom_values():
    episodes = np.array([5, 5, 9, 9, 9])
    default_groups = (sampling.SamplingGroup("A", (5,), 7), sampling.SamplingGroup("B", (9,), 3))
    assert sampling.group_frame_loss_weights(episodes, default_groups) is None
    weighted_groups = (
        sampling.SamplingGroup("A", (5,), 7, loss_weight=1.0),
        sampling.SamplingGroup("B", (9,), 3, loss_weight=1.5),
    )
    frame_lw = sampling.group_frame_loss_weights(episodes, weighted_groups)
    assert frame_lw is not None
    assert frame_lw.dtype == np.float32
    np.testing.assert_allclose(frame_lw, [1.0, 1.0, 1.5, 1.5, 1.5])


def test_stratified_batch_quotas_exact_error_diffusion_and_prefix():
    exact = sampling.stratified_batch_quotas([50, 50], batch_size=32, num_steps=10)
    assert exact.shape == (10, 2)
    assert np.all(exact == 16)

    # 3-pool recency weighting 40:30:30 with batch_size=32 -> ideal (12.8, 9.6, 9.6)
    three = sampling.stratified_batch_quotas([40, 30, 30], batch_size=32, num_steps=15)
    assert np.all(three.sum(axis=1) == 32)
    assert np.all((three[:, 0] >= 12) & (three[:, 0] <= 13))
    assert np.all((three[:, 1] >= 9) & (three[:, 1] <= 10))
    assert np.all((three[:, 2] >= 9) & (three[:, 2] <= 10))
    np.testing.assert_array_equal(three[:5].sum(axis=0), [64, 48, 48])
    cumulative = np.cumsum(three, axis=0)
    targets = (np.arange(1, 16)[:, None] * 32) * np.array([[0.4, 0.3, 0.3]])
    assert np.max(np.abs(cumulative - targets)) < 1.0
    np.testing.assert_array_equal(three[:7], sampling.stratified_batch_quotas([40, 30, 30], batch_size=32, num_steps=7))

    # batch_size smaller than group count must remain nonnegative and exact over 10 steps
    tiny = sampling.stratified_batch_quotas([40, 30, 30], batch_size=1, num_steps=10)
    assert np.all(tiny >= 0)
    assert np.all(tiny.sum(axis=1) == 1)
    np.testing.assert_array_equal(tiny.sum(axis=0), [4, 3, 3])


def test_stratified_batch_shuffle_per_pool_epochs_within_batch_shuffle_and_prefix():
    episodes = np.array([0] * 10 + [1] * 6 + [2] * 4)
    groups = (
        sampling.SamplingGroup("demo", (0,), 40),
        sampling.SamplingGroup("dagger_old", (1,), 30),
        sampling.SamplingGroup("dagger_new", (2,), 30),
    )
    probabilities, partitions = sampling.group_partitions(episodes, groups)
    plan = sampling.stratified_batch_indices(
        probabilities, partitions, batch_size=10, num_steps=12, seed=42001, replacement=False
    )
    assert plan.shape == (120,)
    batches = plan.reshape(12, 10)
    for batch in batches:
        assert int(np.sum(episodes[batch] == 0)) == 4
        assert int(np.sum(episodes[batch] == 1)) == 3
        assert int(np.sum(episodes[batch] == 2)) == 3
    # Within-batch order must be shuffled (not all group 0 in first 4 slots).
    assert any(not np.all(episodes[batch[:4]] == 0) for batch in batches)
    # Per-group without-replacement epoch coverage:
    # group 2 has 4 frames and gets 3 draws/batch -> across 4 batches (12 draws = 3 full epochs),
    # every frame in group 2 appears exactly 3 times even after within-batch shuffling.
    group2_draws = plan[episodes[plan] == 2]
    vals, counts = np.unique(group2_draws[:12], return_counts=True)
    np.testing.assert_array_equal(vals, np.array([16, 17, 18, 19]))
    np.testing.assert_array_equal(counts, np.array([3, 3, 3, 3]))
    # And the first 2 batches (6 draws) already cover all 4 distinct frames of group 2.
    assert set(group2_draws[:6].tolist()) == {16, 17, 18, 19}
    # Prefix-budget independence and seed sensitivity.
    shorter = sampling.stratified_batch_indices(
        probabilities, partitions, batch_size=10, num_steps=5, seed=42001, replacement=False
    )
    np.testing.assert_array_equal(plan[:50], shorter)
    other_seed = sampling.stratified_batch_indices(
        probabilities, partitions, batch_size=10, num_steps=5, seed=42, replacement=False
    )
    assert not np.array_equal(shorter, other_seed)


def test_stratified_batch_replacement_exact_quotas_and_prefix():
    episodes = np.array([0] * 20 + [1] * 4)
    groups = (sampling.SamplingGroup("demo", (0,), 70), sampling.SamplingGroup("dagger", (1,), 30))
    probabilities, partitions = sampling.group_partitions(episodes, groups)
    plan = sampling.stratified_batch_indices(
        probabilities, partitions, batch_size=10, num_steps=20, seed=77, replacement=True
    )
    batches = plan.reshape(20, 10)
    for batch in batches:
        assert int(np.sum(episodes[batch] == 0)) == 7
        assert int(np.sum(episodes[batch] == 1)) == 3
    shorter = sampling.stratified_batch_indices(
        probabilities, partitions, batch_size=10, num_steps=6, seed=77, replacement=True
    )
    np.testing.assert_array_equal(plan[:60], shorter)


def test_group_mode_must_be_explicit():
    cfg = config.get_config("debug")
    for mode in sampling.GROUPED_MODES:
        with pytest.raises(ValueError, match="requires sampling_groups"):
            dataclasses.replace(cfg, sampling_mode=mode)
    with pytest.raises(ValueError, match="requires a grouped sampling mode"):
        dataclasses.replace(cfg, sampling_groups=(sampling.SamplingGroup("A", (0,), 1),))


def test_replacement_coverage_counts_distinct_frames():
    sampler = sampling.PlanSampler(np.array([2, 2, 0, 2, 1, 0]))
    assert [sampler.unique_count(i) for i in range(7)] == [0, 1, 1, 2, 2, 3, 3]
    sampler.seek(3)
    assert sampler.unique_count(4) == 2
