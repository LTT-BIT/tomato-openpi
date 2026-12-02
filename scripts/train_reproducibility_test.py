"""Exercise the real JAX loop and Orbax resume with a small CPU-only model."""

from contextlib import contextmanager
import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as model_lib
from openpi.training import checkpoints
from openpi.training import config
from openpi.training import data_loader
from openpi.training import optimizer
from openpi.training import sampling
from openpi.training import utils
from scripts import train


class TinyModel(model_lib.BaseModel):
    def __init__(self, rng):
        super().__init__(action_dim=2, action_horizon=2, max_token_len=8)
        self.weight = nnx.Param(jax.random.normal(rng, (1, 1)))

    def compute_loss(self, rng, observation, actions, *, train=False, augmentation_rng=None):
        del train
        inputs = observation.state[..., 0, None]
        if augmentation_rng is not None:
            inputs = inputs + jax.random.normal(augmentation_rng, inputs.shape)
        targets = actions[..., 0] + jax.random.normal(rng, actions.shape[:-1])
        return jnp.square(self.weight.value[0, 0] * inputs - targets)

    def sample_actions(self, rng, observation, **kwargs):
        del rng, kwargs
        return jnp.zeros((*observation.state.shape[:-1], 2, 2))


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("mode", sampling.PLAN_MODES)
def test_interrupted_training_matches_uninterrupted(tmp_path, monkeypatch, scheduled, mode):
    states = {}
    real_save = checkpoints.save_state
    real_session = train.tracking.session
    session_starts = []

    @contextmanager
    def capture_session(cfg, *, resuming, start_step):
        session_starts.append((resuming, start_step))
        with real_session(cfg, resuming=resuming, start_step=start_step) as record:
            yield record

    def tiny_init(cfg, init_rng, mesh, *, resume):
        del mesh, resume
        model = TinyModel(init_rng)
        params = nnx.state(model)
        tx = optimizer.create_optimizer(cfg.optimizer, cfg.lr_schedule)
        state = utils.TrainState(
            step=jnp.array(0),
            params=params,
            model_def=nnx.graphdef(model),
            opt_state=tx.init(params),
            tx=tx,
            ema_decay=None,
            ema_params=None,
        )
        # None permits the tiny state to use default replicated JIT placement.
        return state, None

    def capture_save(manager, state, loader, step):
        real_save(manager, state, loader, step)
        states[step] = jax.device_get(state)

    monkeypatch.setattr(train, "init_train_state", tiny_init)
    monkeypatch.setattr(train.tracking, "session", capture_session)
    monkeypatch.setattr(checkpoints, "save_state", capture_save)
    cfg = dataclasses.replace(
        config.get_config("debug"),
        checkpoint_base_dir=str(tmp_path),
        exp_name="continuous",
        overwrite=False,
        sampling_mode="epoch_shuffle",
        model_seed=42,
        data_seed=42001,
        augmentation_seed=42002,
        model=dataclasses.replace(config.get_config("debug").model, action_dim=2, action_horizon=2, max_token_len=8),
        num_train_steps=4,
        num_workers=0,
        batch_size=2,
        save_interval=1,
        log_interval=1,
    )
    if mode in sampling.GROUPED_MODES:
        import datasets

        create_source = data_loader.create_torch_dataset

        def fake_source(*args, **kwargs):
            source = create_source(*args, **kwargs)
            source.hf_dataset = datasets.Dataset.from_dict({"episode_index": [0] * len(source)})
            return source

        monkeypatch.setattr(data_loader, "create_torch_dataset", fake_source)
        cfg = dataclasses.replace(cfg, sampling_mode=mode, sampling_groups=(sampling.SamplingGroup("all", (0,), 1),))
    if scheduled:
        cfg = config.ScheduledTrainConfig(
            **{field.name: getattr(cfg, field.name) for field in dataclasses.fields(cfg)},
            save_before_step=2,
            save_steps_before=(1,),
            save_interval_after=1,
        )
    train.main(cfg)
    expected = states[4 if scheduled else 3]

    class SimulatedInterruptionError(Exception):
        pass

    def interrupt_after_checkpoint(manager, state, loader, step):
        capture_save(manager, state, loader, step)
        if step == (2 if scheduled else 1):
            manager.wait_until_finished()
            manager.close()
            raise SimulatedInterruptionError

    interrupted_cfg = dataclasses.replace(cfg, exp_name="interrupted")
    monkeypatch.setattr(checkpoints, "save_state", interrupt_after_checkpoint)
    with pytest.raises(SimulatedInterruptionError):
        train.main(interrupted_cfg)
    monkeypatch.setattr(checkpoints, "save_state", capture_save)
    train.main(dataclasses.replace(interrupted_cfg, resume=True))
    assert session_starts == [(False, 0), (False, 0), (True, 2)]
    actual = states[4 if scheduled else 3]
    for a, b in zip(jax.tree.leaves(actual.params), jax.tree.leaves(expected.params), strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(jax.tree.leaves(actual.opt_state), jax.tree.leaves(expected.opt_state), strict=True):
        np.testing.assert_array_equal(a, b)
    assert int(actual.step) == int(expected.step) == 4
    # A completed finite plan must not attempt to fetch a fifth batch.
    train.main(dataclasses.replace(interrupted_cfg, resume=True))
    assert session_starts == [(False, 0), (False, 0), (True, 2)]


def test_stratified_multi_group_loss_weighting_and_resume(tmp_path, monkeypatch):
    import datasets

    from openpi.training import reproducibility

    episode_ids = np.array([0] * 16 + [1] * 8, dtype=np.int64)
    frame_ids = np.column_stack((episode_ids, np.arange(len(episode_ids), dtype=np.int64)))

    class DeterministicMultiEpisodeDataset:
        def __init__(self, num_samples: int):
            self._num_samples = num_samples
            self.hf_dataset = datasets.Dataset.from_dict({"episode_index": episode_ids.tolist()})

        def __len__(self):
            return self._num_samples

        def __getitem__(self, index: int):
            ep = int(episode_ids[index])
            return {
                "image": {
                    "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                    "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                    "right_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                },
                "image_mask": {
                    "base_0_rgb": np.True_,
                    "left_wrist_0_rgb": np.True_,
                    "right_wrist_0_rgb": np.True_,
                },
                "state": np.full((2,), 1.0, dtype=np.float32),
                "actions": np.full((2, 2), -10.0 if ep == 0 else 10.0, dtype=np.float32),
                "tokenized_prompt": np.zeros((8,), dtype=np.int32),
                "tokenized_prompt_mask": np.ones((8,), dtype=bool),
            }

    def tiny_init(cfg, init_rng, mesh, *, resume):
        del mesh, resume
        model = TinyModel(init_rng)
        params = nnx.state(model)
        tx = optimizer.create_optimizer(cfg.optimizer, cfg.lr_schedule)
        return (
            utils.TrainState(
                step=jnp.array(0),
                params=params,
                model_def=nnx.graphdef(model),
                opt_state=tx.init(params),
                tx=tx,
                ema_decay=None,
                ema_params=None,
            ),
            None,
        )

    def make_source(*args, **kwargs):
        del args, kwargs
        return DeterministicMultiEpisodeDataset(len(episode_ids))

    monkeypatch.setattr(train, "init_train_state", tiny_init)
    monkeypatch.setattr(data_loader, "create_torch_dataset", make_source)
    monkeypatch.setattr(data_loader, "transform_dataset", lambda ds, *a, **kw: ds)
    monkeypatch.setattr(
        reproducibility,
        "_source_identity",
        lambda data_config, source: ({"repo_id": "fake_multi", "frames": len(source)}, frame_ids),
    )

    def run_for(groups, exp_name):
        captured = {}
        real_save = checkpoints.save_state

        def capture_save(manager, state, loader, step):
            real_save(manager, state, loader, step)
            captured[step] = jax.device_get(state)

        monkeypatch.setattr(checkpoints, "save_state", capture_save)
        cfg = dataclasses.replace(
            config.get_config("debug"),
            checkpoint_base_dir=str(tmp_path),
            exp_name=exp_name,
            overwrite=False,
            sampling_mode="stratified_batch_shuffle",
            sampling_groups=groups,
            model_seed=42,
            data_seed=42001,
            augmentation_seed=42002,
            model=dataclasses.replace(
                config.get_config("debug").model, action_dim=2, action_horizon=2, max_token_len=8
            ),
            lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=1, peak_lr=0.1, decay_steps=10, decay_lr=0.01),
            num_train_steps=4,
            num_workers=0,
            batch_size=4,
            save_interval=2,
            log_interval=1,
        )
        train.main(cfg)
        return cfg, captured[3]

    _, unit = run_for(
        (sampling.SamplingGroup("demo", (0,), 50), sampling.SamplingGroup("dagger", (1,), 50)),
        "unit_lw",
    )
    _, scaled = run_for(
        (
            sampling.SamplingGroup("demo", (0,), 50, loss_weight=3.0),
            sampling.SamplingGroup("dagger", (1,), 50, loss_weight=3.0),
        ),
        "scaled_lw",
    )
    weighted_cfg, weighted = run_for(
        (
            sampling.SamplingGroup("demo", (0,), 50, loss_weight=1.0),
            sampling.SamplingGroup("dagger", (1,), 50, loss_weight=10.0),
        ),
        "weighted_lw",
    )
    _, reversed_weighted = run_for(
        (
            sampling.SamplingGroup("demo", (0,), 50, loss_weight=10.0),
            sampling.SamplingGroup("dagger", (1,), 50, loss_weight=1.0),
        ),
        "reversed_lw",
    )
    # Uniform scaling of loss_weight keeps normalized weighted mean invariant.
    for a, b in zip(jax.tree.leaves(unit.params), jax.tree.leaves(scaled.params), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
    # Non-uniform loss_weight pulls parameters toward the higher-weighted group's target.
    w_pos = float(np.asarray(jax.tree.leaves(weighted.params)[0]).item())
    w_neg = float(np.asarray(jax.tree.leaves(reversed_weighted.params)[0]).item())
    assert w_pos > w_neg + 0.1
    # Interrupted resume with non-uniform loss_weight reproduces bit-for-bit.
    resumed_states = {}
    real_save = checkpoints.save_state

    class StopAfterOneError(Exception):
        pass

    def interrupt(manager, state, loader, step):
        real_save(manager, state, loader, step)
        resumed_states[step] = jax.device_get(state)
        if step == 1:
            manager.wait_until_finished()
            manager.close()
            raise StopAfterOneError

    def capture(manager, state, loader, step):
        real_save(manager, state, loader, step)
        resumed_states[step] = jax.device_get(state)

    interrupted = dataclasses.replace(weighted_cfg, exp_name="weighted_interrupted", save_interval=1)
    monkeypatch.setattr(checkpoints, "save_state", interrupt)
    with pytest.raises(StopAfterOneError):
        train.main(interrupted)
    monkeypatch.setattr(checkpoints, "save_state", capture)
    train.main(dataclasses.replace(interrupted, resume=True))
    for a, b in zip(jax.tree.leaves(resumed_states[3].params), jax.tree.leaves(weighted.params), strict=True):
        np.testing.assert_array_equal(a, b)
