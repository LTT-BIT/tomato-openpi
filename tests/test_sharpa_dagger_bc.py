"""Real LeRobot RGB inputs, masked canonical windows, normalization and JAX training."""

from dataclasses import replace
import functools
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi import transforms
from openpi.models import model as model_lib
from openpi.models import pi0_config
from openpi.models import siglip
from openpi.policies.fr3_sharpa_multimodal_policy import SOURCE_ACTION_NAMES
from openpi.policies.fr3_sharpa_multimodal_policy import SOURCE_STATE_NAMES
from openpi.policies.fr3_sharpa_protocol import ORDER
from openpi.subtasks.tomato_in_hand import TASKS
from openpi.training import checkpoints
from openpi.training import config as cfg
from openpi.training import data_loader
from openpi.training import optimizer
from openpi.training import utils
from openpi.training.dagger_bc import CAMERAS
from openpi.training.dagger_bc import BcDataset
from openpi.training.dagger_bc import digest
from scripts import run_training
from scripts import train
from scripts import training_ui_config as ui
from scripts.prepare_sharpa_bc import prepare
from training_configs import common
from training_configs.experiments.tomato_sharpa.subtasks.sharpa_dagger_bc import build_config


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def checksums(root):
    paths = [p for p in sorted(root.rglob("*")) if p.is_file() and p.name != "checksums.sha256"]
    (root / "checksums.sha256").write_text(
        "".join(digest(p) + "  " + p.relative_to(root).as_posix() + "\n" for p in paths)
    )


def package(root, role, views=4, episodes=1):
    from lerobot.common.datasets import lerobot_dataset

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (116 if role == "demo" else 58,),
            "names": list(SOURCE_STATE_NAMES if role == "demo" else ORDER),
        },
        "action": {"dtype": "float32", "shape": (58,), "names": list(SOURCE_ACTION_NAMES if role == "demo" else ORDER)},
        **{
            key: {"dtype": "video", "shape": (48, 64, 3), "names": ["height", "width", "channel"]}
            for key in CAMERAS[:views]
        },
    }
    ds = lerobot_dataset.LeRobotDataset.create(
        f"test/{role}", root=root, fps=30, features=features, video_backend="pyav"
    )
    for _ep in range(episodes):
        for i in range(8):
            ds.add_frame(
                {
                    "observation.state": np.arange(116 if role == "demo" else 58, dtype=np.float32) / 100 + i / 100,
                    "action": np.arange(58, dtype=np.float32) / 100 + i / 20,
                    "task": TASKS[0 if i < 4 else 1],
                    **{key: np.full((48, 64, 3), 30 + i, np.uint8) for key in CAMERAS[:views]},
                }
            )
        ds.save_episode()
    ds.stop_image_writer()
    info = json.loads((root / "meta/info.json").read_text())
    if role == "demo":
        # Ordinary reviewed exports may also carry stage indices; they are not DAgger masks.
        info["features"]["coarse_stage_index"] = {"dtype": "int64", "shape": [1], "names": None}
    for ep in range(episodes):
        args = {"episode_chunk": ep // 1000, "episode_index": ep}
        path = root / info["data_path"].format(**args)
        table = pq.read_table(path)
        if role == "demo":
            table = table.append_column("coarse_stage_index", pa.array([1, 1, 1, 1, 2, 2, 2, 2], type=pa.int64()))
            pq.write_table(table, path)
        if role == "bc":
            weights = np.zeros((8, 58), np.float32)
            weights[:3, :29] = 1
            weights[4:6, 29:] = 0.3
            weights[6:, :29] = 1
            # A discontinuity between 4 and 5 caps even a stale oversized supplied horizon.
            stamps = np.arange(8, dtype=np.int64) * 33_333_333 + 1_000_000_000
            stamps[5:] += 100_000_000
            extra = {
                "dagger.action_mask": weights > 0,
                "dagger.action_weight": weights,
                "dagger.max_horizon": np.repeat(np.array([[8, 8, 8, 8]], np.int64), 8, axis=0),
                "dagger.clean_segment_id": np.array([0, 0, 0, 0, 1, 1, 1, 1], np.int64),
                "dagger.segment_id": np.array([1, 1, 1, 1, 2, 2, 3, 3], np.int64),
                "dagger.excluded": ~np.any(weights > 0, axis=1),
                "source_timestamp_ns": stamps,
                "coarse_stage_index": np.array([1, 1, 1, 1, 2, 2, 2, 2], np.int64),
            }
            for key, value in extra.items():
                table = table.append_column(key, pa.array(value.tolist()))
                info["features"][key] = {
                    "dtype": str(value.dtype),
                    "shape": [value.shape[1] if value.ndim == 2 else 1],
                    "names": None,
                }
            pq.write_table(table, path)
            json_write(
                root / f"processing/episode_{ep:06d}/platform_protocol.json",
                {
                    "schema": "sharpa.dagger.export.v1",
                    "purpose": "bc",
                    "numeric_only": False,
                    "format_certification": {"status": "PASSED"},
                    "group_dimensions": [7, 22, 7, 22],
                    "group_order": ["left_arm", "left_hand", "right_arm", "right_hand"],
                    "action_basis": {"arms": "gateway_validated_target", "hands": "sdk_submitted_target"},
                },
            )
        json_write(
            root / f"annotations/subtasks/coarse/episode_{ep:06d}.json",
            {
                "annotation_source": "executed_control_context" if role == "bc" else "reviewed",
                "segments": [
                    {"start_frame": start, "end_frame": end, "text": TASKS[n], "reviewed": role == "demo"}
                    for start, end, n in [(0, 4, 0), (4, 8, 1)]
                ],
            },
        )
    json_write(root / "meta/info.json", info)
    if role == "bc":
        checksums(root)
    return root


def tokenize(data):
    return {
        **{k: v for k, v in data.items() if k != "prompt"},
        "tokenized_prompt": np.ones(4, np.int32),
        "tokenized_prompt_mask": np.ones(4, bool),
    }


@pytest.fixture
def mixture(tmp_path, monkeypatch):
    from lerobot.common.datasets import lerobot_dataset

    monkeypatch.setattr(
        lerobot_dataset, "encode_video_frames", functools.partial(lerobot_dataset.encode_video_frames, vcodec="h264")
    )
    monkeypatch.setattr(common, "repository_root", lambda: tmp_path)
    monkeypatch.setenv("PI05_SHARPA_CHECKPOINT_ROOT", str(tmp_path / "checkpoints"))
    monkeypatch.setattr(cfg.ModelTransformFactory, "__call__", lambda *args: transforms.Group(inputs=[tokenize]))
    demo = package(tmp_path / "demo", "demo")
    bc = package(tmp_path / "bc", "bc", episodes=2)
    result = prepare(
        demo=[demo],
        bc=[bc],
        output=tmp_path / "mix.json",
        owner="tester",
        experiment="bc_test",
        expected_demo_episodes=1,
        batch_size=2,
        steps=4,
        horizon=3,
    )
    config = build_config(result["manifest"])
    return replace(config, fsdp_devices=1, num_workers=0, save_interval=1), result


def test_masked_windows_vectors_stats_and_real_rgb(mixture):
    config, _ = mixture
    data = config.data.create(config.assets_dirs, config.model)
    source = BcDataset(data, 3, verify=True)
    assert len(source) == 8 + 7 * 2
    np.testing.assert_array_equal(source.frame_ids[8:15], np.array([[1, i] for i in [0, 1, 2, 4, 5, 6, 7]]))
    demo = source.vectors(0)
    np.testing.assert_allclose(demo["observation.state"][:8], np.r_[np.arange(7), 28] / 100)
    # Right hold is unlabelled, even though it has finite recorded targets.
    correction = source.vectors(8)
    assert correction["bc_action_weight"][:, :29].all()
    assert not correction["bc_action_weight"][:, 29:].any()
    np.testing.assert_array_equal(correction["action"][:, 29:], 0)
    assert np.count_nonzero(source.vectors(11)["bc_action_weight"]) == 29  # source frame 4, before gap
    assert np.count_nonzero(source.vectors(12)["bc_action_weight"]) == 29  # frame 5, before intervention change
    assert source.vectors(11)["bc_action_weight"][0, 29] == pytest.approx(0.3)
    assert not source.vectors(7)["bc_action_weight"][1:].any()  # tail never supervises repeated padding
    config.data.preflight(config, require_norm=False)
    audit = config.data.compute_normalization(config, batch_size=4)
    assert min(audit["action_dimension_count"]) > 0
    assert audit["action_dimension_count"][0] != audit["action_dimension_count"][35]
    assert run_training.preflight(config)["norm_provenance"] == "verified"
    loader = data_loader.create_data_loader(config)
    batch = next(iter(loader))
    assert len(batch) == 4
    observation, actions, loss_weights, action_weights = batch
    assert set(observation.images) == set(config.model.image_keys)
    assert actions.shape == action_weights.shape == (2, 3, 58)
    assert np.isfinite(actions).all()
    np.testing.assert_array_equal(np.asarray(actions)[np.asarray(action_weights) == 0], 0)
    assert loss_weights.shape == (2,)
    summary = loader.prepare_reproducibility(config, resuming=False)
    assert set(summary["group_samples"]) == {"demo", "bc"}
    expected = list(loader)
    loader.seek(2)
    for actual, wanted in zip(list(loader), expected[2:], strict=True):
        for a, b in zip(actual[1:], wanted[1:], strict=True):
            np.testing.assert_array_equal(a, b)
    assert loader.prepare_reproducibility(config, resuming=True) == summary
    # Independent masked statistics reference uses the same units but no sampling weights.
    rows = [source.vectors(i) for i in range(len(source))]
    from openpi.shared import normalize

    norms = normalize.load(Path(config.data.assets.assets_dir) / config.data.assets.asset_id)
    for dim in range(58):
        values = np.concatenate([r["action"][:, dim][r["bc_action_weight"][:, dim] > 0] for r in rows])
        assert norms["actions"].mean[dim] == pytest.approx(values.astype(np.float64).mean(), abs=1e-8)
    changed = replace(config, sampling_groups=tuple(replace(g, weight=g.weight * 2) for g in config.sampling_groups))
    assert changed.data.contract(changed) == config.data.contract(config)
    values = ui.config_values(config)
    assert ui.apply_overrides(config, values).sampling_groups == config.sampling_groups
    with pytest.raises(ValueError, match="冻结"):
        ui.apply_overrides(config, {**values, "dataset_roots": list(reversed(values["dataset_roots"]))})


def test_reject_wrong_masks_recap_changed_manifest_and_unreviewed_demo(mixture):
    config, files = mixture
    path = Path(config.data.lerobot_datasets[1].root) / "processing/episode_000000/platform_protocol.json"
    protocol = json.loads(path.read_text())
    json_write(path, {**protocol, "purpose": "recap"})
    with pytest.raises(ValueError, match="RECAP"):
        BcDataset(config.data.create(config.assets_dirs, config.model), 3)
    with pytest.raises(ValueError, match="changed"):
        build_config(files["manifest"])
    json_write(path, protocol)
    demo = Path(config.data.lerobot_datasets[0].root) / "annotations/subtasks/coarse/episode_000000.json"
    document = json.loads(demo.read_text())
    document["segments"][0]["reviewed"] = False
    json_write(demo, document)
    with pytest.raises(ValueError, match="reviewed"):
        BcDataset(config.data.create(config.assets_dirs, config.model), 3)


def test_pi05_loss_masks_invalid_targets_and_preserves_confidence(monkeypatch):
    original = siglip.Module
    monkeypatch.setattr(siglip, "Module", lambda **kw: original(**{**kw, "variant": "mu/56"}))
    monkeypatch.setattr(model_lib, "preprocess_observation", lambda rng, obs, **kw: obs)
    config = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_dim=58,
        action_horizon=3,
        max_token_len=4,
        dtype="float32",
    )
    model = config.create(jax.random.key(0))
    obs = config.fake_obs(batch_size=1)
    obs = replace(obs, images={k: jnp.ones((1, 224, 224, 3)) for k in obs.images})
    action = jnp.ones((1, 3, 58))
    weights = jnp.zeros_like(action).at[:, :2, :7].set(1)

    def loss(a, w):
        return model.compute_loss(jax.random.key(3), obs, a, action_weights=w)

    expected = loss(action, weights)
    changed = jnp.where(weights > 0, action, 9000.0)
    np.testing.assert_array_equal(loss(changed, weights), expected)
    np.testing.assert_allclose(loss(action, weights * 0.3), expected * 0.3, rtol=1e-6)
    np.testing.assert_array_equal(loss(action, weights * 0), 0)
    gradient = jax.grad(lambda value: jnp.sum(loss(value, weights)))(action)
    np.testing.assert_array_equal(np.asarray(gradient)[np.asarray(weights) == 0], 0)
    # Exercise the actual Pi0 masked loss inside the shared optimizer step.
    definition, params = nnx.split(model)
    tx = optimizer.create_optimizer(
        optimizer.AdamW(), optimizer.CosineDecaySchedule(warmup_steps=1, peak_lr=1e-3, decay_steps=10, decay_lr=1e-4)
    )
    state = utils.TrainState(
        step=jnp.array(0),
        params=params,
        model_def=definition,
        opt_state=tx.init(params),
        tx=tx,
        ema_decay=None,
        ema_params=None,
    )
    training_config = replace(cfg.get_config("debug"), model=config)
    updated, metrics = jax.jit(
        lambda s: train.train_step(training_config, jax.random.key(4), s, (obs, action, jnp.ones(1), weights))
    )(state)
    assert int(updated.step) == 1
    assert all(np.isfinite(value) for value in metrics.values())
    assert any(
        not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(updated.params), strict=True)
    )


class MaskedTiny(model_lib.BaseModel):
    def __init__(self, rng):
        super().__init__(action_dim=58, action_horizon=3, max_token_len=4)
        self.weight = nnx.Param(jax.random.normal(rng, (58,)))

    def compute_loss(self, rng, observation, actions, *, train=False, augmentation_rng=None, action_weights=None):
        del train, augmentation_rng
        inputs = observation.state[:, None, :]
        error = (self.weight.value * inputs - actions + jax.random.normal(rng, actions.shape) * 0.01) ** 2
        return jnp.sum(error * action_weights, axis=(-2, -1)) / jnp.maximum(
            jnp.sum(action_weights > 0, axis=(-2, -1)), 1
        )

    def sample_actions(self, rng, observation, **kwargs):
        del rng, kwargs
        return jnp.zeros((observation.state.shape[0], 3, 58))


def test_real_masked_batches_train_checkpoint_and_exact_resume(mixture, monkeypatch):
    config, _ = mixture
    config.data.compute_normalization(config, batch_size=4)
    states = {}
    real_save = checkpoints.save_state

    def init(config, rng, mesh, *, resume):
        del mesh, resume
        model = MaskedTiny(rng)
        params = nnx.state(model)
        tx = optimizer.create_optimizer(config.optimizer, config.lr_schedule)
        return utils.TrainState(
            step=jnp.array(0),
            params=params,
            model_def=nnx.graphdef(model),
            opt_state=tx.init(params),
            tx=tx,
            ema_decay=None,
            ema_params=None,
        ), None

    def capture(manager, state, loader, step):
        real_save(manager, state, loader, step)
        states[step] = jax.device_get(state)

    monkeypatch.setattr(train, "init_train_state", init)
    monkeypatch.setattr(checkpoints, "save_state", capture)
    config = replace(config, exp_name="bc_continuous", log_interval=1)
    train.main(config)
    wanted = states[3]
    states.clear()

    class StopForTestError(Exception):
        pass

    def interrupt(manager, state, loader, step):
        capture(manager, state, loader, step)
        if step == 1:
            manager.wait_until_finished()
            raise StopForTestError

    interrupted = replace(config, exp_name="bc_interrupted")
    monkeypatch.setattr(checkpoints, "save_state", interrupt)
    with pytest.raises(StopForTestError):
        train.main(interrupted)
    monkeypatch.setattr(checkpoints, "save_state", capture)
    train.main(replace(interrupted, resume=True))
    for actual, expected in zip(jax.tree.leaves(states[3]), jax.tree.leaves(wanted), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mode", ["stratified_batch_shuffle", "stratified_batch_replacement"])
def test_bc_cpu_worker_batches_preserve_masks_and_resume(mixture, mode):
    config, _ = mixture
    config = replace(
        config,
        sampling_mode=mode,
        sampling_groups=tuple(replace(g, loss_weight=1.5 if g.name == "bc" else 1.0) for g in config.sampling_groups),
    )
    config.data.compute_normalization(config, batch_size=4)
    expected = list(data_loader.create_data_loader(config))
    worker_config = replace(config, num_workers=2)
    loader = data_loader.create_data_loader(worker_config)
    first = next(iter(loader))
    for actual, wanted in zip(first[1:], expected[0][1:], strict=True):
        np.testing.assert_array_equal(actual, wanted)
    loader.seek(2)
    for actual, wanted in zip(list(loader), expected[2:], strict=True):
        for a, b in zip(actual[1:], wanted[1:], strict=True):
            np.testing.assert_array_equal(a, b)


def test_plain_loader_cannot_silently_ignore_dagger_masks(mixture):
    config, _ = mixture
    spec = config.data.lerobot_datasets[1]
    plain = cfg.DataConfig(
        repo_id=spec.repo_id,
        lerobot_datasets=(spec,),
        prompt_from_task=True,
        action_hz=30,
        action_sequence_keys=("action",),
    )
    with pytest.raises(ValueError, match="mask-aware"):
        data_loader.create_torch_dataset(plain, 3, config.model, sampling_mode="epoch_shuffle")


def test_prepare_requires_demo_count_and_preserves_read_only_sources(mixture, tmp_path):
    config, _ = mixture
    demo, bc = [spec.root for spec in config.data.lerobot_datasets]
    kwargs = {"demo": [demo], "bc": [bc], "owner": "tester", "experiment": "must_not_publish", "video_views": 4}
    with pytest.raises(ValueError, match="expected episode count"):
        prepare(**kwargs, output=tmp_path / "not_ready.json")  # Default requires the real 209-demo pool.
    assert not (tmp_path / "not_ready.json").exists()
    forbidden = Path(demo) / "must_not_write.json"
    with pytest.raises(ValueError, match="read-only"):
        prepare(**kwargs, output=forbidden, expected_demo_episodes=1)
    assert not forbidden.exists()


def aligned_package(root, *, goal=False):
    """Current processing-main training delivery contract, with real encoded RGB."""
    import shutil

    shutil.rmtree(root / "annotations")
    shutil.rmtree(root / "processing")
    info = json.loads((root / "meta/info.json").read_text())
    info.update(output_profile="dagger_aligned_v1", variant="BC", selection_profile="reason-recap-v2")
    for key in ("dagger.clean_segment_id", "dagger.segment_id", "coarse_stage_index"):
        info["features"].pop(key, None)
    for ep in range(info["total_episodes"]):
        path = root / f"data/chunk-000/episode_{ep:06d}.parquet"
        table = pq.read_table(path).drop(["dagger.clean_segment_id", "dagger.segment_id", "coarse_stage_index"])
        owners = np.zeros((8, 4), np.int8)
        owners[:3, :2] = 2
        owners[4:6, 2:] = 2
        owners[6:, :2] = 2
        extra = {
            "dagger.boundary": [0, 0, 0, 0, 1, 1, 2, 2],
            "dagger.intervention_id": [ep + 1] * 8,
            "dagger.reason_id": [1] * 8,
            "dagger.ownership": owners.tolist(),
            "dagger.training_stage_id": [0 if goal else 1] * 8,
            "dagger.training_stage_known": [not goal] * 8,
            "dagger.prompt_source": [2 if goal else 1] * 8,
        }
        task = json.loads((root / "meta/tasks.jsonl").read_text().splitlines()[0])["task"]
        table = table.set_column(table.schema.get_field_index("task_index"), "task_index", pa.array([0] * 8))
        for key, values in extra.items():
            table = table.append_column(key, pa.array(values))
            info["features"][key] = {
                "dtype": str(np.asarray(values).dtype),
                "shape": [4 if key.endswith("ownership") else 1],
            }
        pq.write_table(table, path)
        json_write(
            root / f"processing/episode_{ep:06d}.json",
            {
                "source_episode_uid": f"recording-{ep}",
                "correction_uid": f"recording-{ep}:{ep + 1}",
                "intervention_id": ep + 1,
                "parent_rows": list(range(8)),
                "reason_code": "F01_early",
                "reason_stage_map": {"F01_early": "harvest", "F04_other": None},
                "correction_subtask": None if goal else "harvest",
                "correction_prompt": task,
                "annotation_source": "task_goal" if goal else "operator_reason_mapping",
            },
        )
    json_write(root / "meta/info.json", info)
    json_write(
        root / "meta/platform_protocol.json",
        {
            "profile": "dagger_aligned_v1",
            "variant": "BC",
            "selection_profile": "reason-recap-v2",
            "action_basis": "absolute_joint_position",
            "body_parts": [7, 22, 7, 22],
        },
    )
    json_write(root / "processing/lineage.json", {"variant": "BC", "parent_checksums_sha256": "a" * 64})
    json_write(root / "_SUCCESS", {"lineage_sha256": digest(root / "processing/lineage.json")})
    checksums(root)


@pytest.mark.parametrize("goal", [False, True])
def test_aligned_bc_delivery_prompts_windows_ui_and_frozen_pool(mixture, tmp_path, goal):
    from openpi.training.dagger_bc import expand_bc_roots

    config, _ = mixture
    bc = Path(config.data.lerobot_datasets[1].root)
    aligned_package(bc, goal=goal)
    data = config.data.create(config.assets_dirs, config.model)
    source = BcDataset(data, 3, verify=True)
    assert len(source) == 22
    assert source.report[1]["corrections"] == 2
    assert source.report[1]["reasons"] == ["F01_early"]
    # Clock gap and boundary changes still truncate independently of supplied horizon.
    assert np.count_nonzero(source.vectors(11)["bc_action_weight"]) == 29
    assert np.count_nonzero(source.vectors(12)["bc_action_weight"]) == 29
    assert (
        source.vectors(12)["prompt"]
        == json.loads((bc / "processing/episode_000000.json").read_text())["correction_prompt"]
    )
    config.data.compute_normalization(config, batch_size=4)
    batch = next(iter(data_loader.create_data_loader(config)))
    assert batch[1].shape == batch[3].shape == (2, 3, 58)
    assert expand_bc_roots([tmp_path]) == [bc]
    with pytest.raises(ValueError, match="Duplicate"):
        expand_bc_roots([bc, tmp_path])
    # Publish a new immutable personal config and expose actual source details to UI.
    result = prepare(
        demo=[config.data.lerobot_datasets[0].root],
        bc=[bc],
        output=tmp_path / "aligned.json",
        owner="tester",
        experiment="aligned",
        expected_demo_episodes=1,
        batch_size=10,
        horizon=3,
    )
    new_config = build_config(result["manifest"])
    assert [g.weight for g in new_config.sampling_groups] == [7, 3]
    assert new_config.data.action_hz == 30
    payload = ui.config_values(new_config)
    assert payload["sampling_groups"][1]["weight"] == 3
    assert new_config.policy_metadata["bc_sources"][1]["prompt_sources"] == [
        "task_goal" if goal else "operator_reason_mapping"
    ]
    changed = {
        **ui.config_values(new_config),
        "exp_name": "aligned_55",
        "sampling_groups": [{**g, "weight": 5} for g in ui.config_values(new_config)["sampling_groups"]],
    }
    assert [g.weight for g in ui.apply_overrides(new_config, changed).sampling_groups] == [5, 5]


@pytest.mark.parametrize(
    "bad", ["f04", "unknown", "disabled", "owner", "prompt", "rate", "proof", "recap", "duplicate"]
)
def test_aligned_bc_rejects_invalid_deliveries(mixture, tmp_path, bad):
    import shutil

    config, _ = mixture
    bc = Path(config.data.lerobot_datasets[1].root)
    aligned_package(bc)
    path = bc / "processing/episode_000000.json"
    provenance = json.loads(path.read_text())
    if bad in ("f04", "unknown", "disabled", "prompt"):
        if bad == "f04":
            provenance["reason_code"] = "F04_other"
        if bad == "unknown":
            provenance["reason_code"] = None
        if bad == "disabled":
            provenance["reason_stage_map"]["F01_early"] = None
        if bad == "prompt":
            provenance["correction_prompt"] = "Wrong instruction"
        json_write(path, provenance)
    elif bad == "owner":
        path = bc / "data/chunk-000/episode_000000.parquet"
        table = pq.read_table(path)
        table = table.set_column(
            table.schema.get_field_index("dagger.ownership"), "dagger.ownership", pa.array([[1] * 4] * 8)
        )
        pq.write_table(table, path)
    elif bad in ("rate", "recap"):
        path = bc / "meta/info.json"
        info = json.loads(path.read_text())
        info.update({"fps": 20} if bad == "rate" else {"variant": "RECAP"})
        json_write(path, info)
    elif bad == "proof":
        json_write(bc / "_SUCCESS", {"lineage_sha256": "wrong"})
    data = config.data.create(config.assets_dirs, config.model)
    if bad == "duplicate":
        copied = tmp_path / "duplicate"
        shutil.copytree(bc, copied)
        data = replace(
            data,
            lerobot_datasets=(*data.lerobot_datasets, replace(data.lerobot_datasets[1], root=str(copied))),
            source_roles=("demo", "bc", "bc"),
        )
    checksums(bc)
    errors = {
        "f04": "expert",
        "unknown": "expert",
        "disabled": "expert",
        "owner": "human intervention",
        "prompt": "Prompt disagree",
        "rate": "30Hz",
        "proof": "proof changed",
        "recap": "RECAP",
        "duplicate": "Duplicate",
    }
    with pytest.raises(ValueError, match=errors[bad]):
        BcDataset(data, 3, verify=True)


def complete_intervention_package(root):
    """A continuous control trace with explicit source seams and reset source rows."""
    from openpi.training.dagger_bc import NAMED_CAMERAS

    aligned_package(root)
    info = json.loads((root / "meta/info.json").read_text())
    # Rename streams on this synthetic fixture only; production datasets stay read-only.
    for old, new in zip(CAMERAS[:3], NAMED_CAMERAS[:3], strict=True):
        info["features"][new] = info["features"].pop(old)
        (root / f"videos/chunk-000/{old}").rename(root / f"videos/chunk-000/{new}")
    info["features"]["dagger.normal_segment_id"] = {"dtype": "int64", "shape": [1]}
    json_write(root / "meta/info.json", info)
    for ep in range(info["total_episodes"]):
        path = root / f"data/chunk-000/episode_{ep:06d}.parquet"
        table = pq.read_table(path)
        weights = np.zeros((8, 58), np.float32)
        weights[:, :29] = 1
        changed = {
            "dagger.action_mask": weights > 0,
            "dagger.action_weight": weights,
            "dagger.excluded": np.zeros(8, bool),
            "dagger.boundary": np.zeros(8, np.int64),
            "dagger.ownership": np.tile([2, 2, 1, 1], (8, 1)),
            "source_timestamp_ns": np.arange(8, dtype=np.int64) * 33_333_333 + 1_000_000_000,
        }
        for key, values in changed.items():
            table = table.set_column(table.schema.get_field_index(key), key, pa.array(values.tolist()))
        # First seam has the same normal/control IDs and continuous time: the source map must still cap it.
        table = table.append_column("dagger.normal_segment_id", pa.array([0, 0, 0, 0, 0, 0, 1, 1]))
        pq.write_table(table, path)
        path = root / f"processing/episode_{ep:06d}.json"
        p = json.loads(path.read_text())
        p.update(
            bc_episode_unit="complete_intervention_v1",
            parent_rows=[10, 11, 12, 13, 0, 1, 20, 21],
            bc_source_segments=[
                {"output_start": 0, "output_end": 4, "parent_episode_index": 0, "parent_rows": [10, 11, 12, 13]},
                {"output_start": 4, "output_end": 6, "parent_episode_index": 1, "parent_rows": [0, 1]},
                {"output_start": 6, "output_end": 8, "parent_episode_index": 2, "parent_rows": [20, 21]},
            ],
        )
        json_write(path, p)
    checksums(root)


@pytest.mark.parametrize("views", [3, 4])
def test_complete_intervention_named_cameras_and_seam_windows(mixture, views):
    import av

    from openpi.training.dagger_bc import NAMED_CAMERAS
    from openpi.training.dagger_bc import source_cameras

    config, _ = mixture
    root = Path(config.data.lerobot_datasets[1].root)
    complete_intervention_package(root)
    # Encode distinct actual left/right/head images to catch swapped wrist mappings.
    for key, value in zip(NAMED_CAMERAS[:3], [30, 90, 150], strict=True):
        path = root / f"videos/chunk-000/{key}/episode_000000.mp4"
        with av.open(str(path), "w") as video:
            stream = video.add_stream("libx264", rate=30)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for _ in range(8):
                frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), value, np.uint8), format="rgb24")
                for packet in stream.encode(frame):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
    # Real converter stats contain scalar numeric flags with "image" in their names.
    # LeRobot's image-name heuristic rejects these even though they are not RGB stats.
    stats_path = root / "meta/episodes_stats.jsonl"
    rows = [json.loads(line) for line in stats_path.read_text().splitlines()]
    for row in rows:
        row["stats"]["dagger.images_available"] = {"min": [1], "max": [1], "mean": [1], "std": [0], "count": [8]}
    stats_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

    with pytest.raises(ValueError, match=r"must be \(3,1,1\)"):
        LeRobotDatasetMetadata("test/bc", root=root)
    checksums(root)
    data = replace(config.data.create(config.assets_dirs, config.model), video_views=views)
    source = BcDataset(data, 50, verify=True)
    assert source.report[1]["source_cameras"] == list(NAMED_CAMERAS[:views])
    # All eight frames are eligible; each window stops at the next saved internal seam.
    assert len(source) == 24
    for frame, remaining in enumerate([4, 3, 2, 1, 2, 1, 2, 1]):
        row = source.vectors(8 + frame)
        assert np.count_nonzero(row["bc_action_weight"]) == remaining * 29
        assert not row["bc_action_weight"][remaining:].any()
        assert not row["action"][remaining:].any()
    sample = source[8]
    for key, value in zip(CAMERAS[:3], [30, 90, 150], strict=True):
        assert np.asarray(sample[key]).mean() == pytest.approx(value / 255, abs=0.02)
    assert not any(k in sample for k in NAMED_CAMERAS[:3])
    # The original canonical demonstration stream is also readable in the same dataset.
    assert np.asarray(source[0][CAMERAS[0]]).shape == (3, 48, 64)
    info = json.loads((root / "meta/info.json").read_text())
    info["features"].update({k: info["features"][v] for k, v in zip(CAMERAS[:3], NAMED_CAMERAS[:3], strict=True)})
    with pytest.raises(ValueError, match="ambiguous"):
        source_cameras(info, views)


@pytest.mark.parametrize(
    "bad", ["coverage", "rows", "parent", "identity", "unknown_unit", "missing_segments", "boundary", "normal", "clock"]
)
def test_complete_intervention_rejects_bad_source_maps(mixture, bad):
    config, _ = mixture
    root = Path(config.data.lerobot_datasets[1].root)
    complete_intervention_package(root)
    path = root / "processing/episode_000000.json"
    p = json.loads(path.read_text())
    if bad == "coverage":
        p["bc_source_segments"][1]["output_start"] = 5
    elif bad == "rows":
        p["parent_rows"][4] = 999
    elif bad == "parent":
        p["bc_source_segments"][0]["parent_episode_index"] = -1
    elif bad == "identity":
        p["correction_uid"] = "different:1"
    elif bad == "unknown_unit":
        p["bc_episode_unit"] = "unknown"
    elif bad == "missing_segments":
        p["bc_source_segments"] = []
    else:
        table_path = root / "data/chunk-000/episode_000000.parquet"
        table = pq.read_table(table_path)
        key = {"boundary": "dagger.boundary", "normal": "dagger.normal_segment_id", "clock": "source_timestamp_ns"}[bad]
        values = table[key].to_pylist()
        if bad == "clock":
            values[1:] = [v + 100_000_000 for v in values[1:]]
        else:
            values[1] = 999
        table = table.set_column(table.schema.get_field_index(key), key, pa.array(values))
        pq.write_table(table, table_path)
    json_write(path, p)
    checksums(root)
    with pytest.raises(ValueError, match="BC"):
        BcDataset(config.data.create(config.assets_dirs, config.model), 50, verify=True)


@pytest.mark.parametrize("mode", ["home", "explicit", "frozen_without_home", "forbidden_override"])
def test_bc_checkpoint_root_stays_in_home_project(tmp_path, monkeypatch, mode):
    owner = tmp_path / "owner"
    primary = owner / "workspace/code/tomato-openpi-sharpa"
    frozen = Path("/mnt/data/train_platform/runs/example/code")
    monkeypatch.setattr(Path, "home", lambda: owner)
    monkeypatch.setattr(common, "repository_root", lambda: frozen)
    monkeypatch.delenv("PI05_SHARPA_CHECKPOINT_ROOT", raising=False)
    if mode == "home":
        primary.mkdir(parents=True)
        assert common.sharpa_checkpoint_root() == primary / "checkpoints"
    elif mode == "explicit":
        target = owner / "checkpoints"
        monkeypatch.setenv("PI05_SHARPA_CHECKPOINT_ROOT", str(target))
        assert common.sharpa_checkpoint_root() == target
    else:
        if mode == "forbidden_override":
            primary.mkdir(parents=True)
            monkeypatch.setenv("PI05_SHARPA_CHECKPOINT_ROOT", str(frozen / "checkpoints"))
        with pytest.raises(ValueError, match="home project"):
            common.sharpa_checkpoint_root()
