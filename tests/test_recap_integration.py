"""Actual video/Parquet/VLA/cache/native actor integration on bounded test fixtures."""

from dataclasses import replace
import json
from pathlib import Path

import cv2
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi import transforms
from openpi.models import pi0_config
from openpi.models import siglip
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies.fr3_sharpa_protocol import ORDER
from openpi.training import config as cfg
from openpi.training import data_loader
from openpi.training import reproducibility
from openpi.training import utils
from openpi.training.recap import digest
from openpi.training.recap import prepare_feedback
from openpi.training.recap_features import checkpoint_identity
from openpi.training.recap_features import extract_features
from openpi.training.recap_head import load_features
from openpi.training.recap_inputs import ObservationTransform
from openpi.training.recap_inputs import V1Reader
from openpi.training.recap_inputs import condition_prompt
from openpi.training.recap_inputs import observation_batch
from openpi.training.recap_policy import RecapCheckpointWeightLoader
from openpi.training.recap_policy import RecapPolicyData
from openpi.training.recap_policy import RecapPolicyView
from openpi.training.recap_policy import conditioned_actions
from scripts import train


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def real_io(tmp_path):
    root = tmp_path / "published/full/batch"
    n = 8
    info = {
        "fps": 30,
        "chunks_size": 1000,
        "video_path": "videos/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {key: {"names": list(ORDER)} for key in ("observation.state", "action")},
    }
    for name in ("cam0", "cam1", "cam2", "interaction"):
        key = "observation.images." + name
        info["features"][key] = {"dtype": "video", "shape": [32, 48, 3]}
        path = root / f"videos/{key}/episode_000000.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (48, 32))
        assert writer.isOpened()
        for frame in range(n):
            writer.write(np.full((32, 48, 3), frame * 20, np.uint8))
        writer.release()
    write_json(root / "meta/info.json", info)
    masks = np.ones((n, 58), bool)
    masks[:, 8] = False
    # Explicit hole must not be jumped over by an action chunk.
    masks[2, 0] = False
    state = np.repeat(np.linspace(-0.2, 0.2, 58)[None], n, axis=0)
    numeric = {
        "frame_index": list(range(n)),
        "episode_index": [0] * n,
        "timestamp": np.arange(n) / 30,
        "source_timestamp_ns": np.arange(n) * 33_333_333,
        "observation.state": state.tolist(),
        "action": (state + 0.1).tolist(),
        "recap.action_mask": masks.tolist(),
        "recap.action_weight": masks.astype(float).tolist(),
        "recap.max_horizon": [[n - i] * 4 for i in range(n)],
        "dagger.boundary": [0] * 4 + [1] * 4,
        "dagger.intervention_id": [1] * n,
        "task_index": [0] * n,
        "recap.value_mask": [True] * n,
    }
    (root / "data").mkdir()
    pq.write_table(pa.table(numeric), root / "data/episode_000000.parquet")
    (root / "checksums.sha256").write_text(
        "".join(
            digest(p) + "  " + p.relative_to(root).as_posix() + "\n" for p in sorted(root.rglob("*")) if p.is_file()
        )
    )
    v1 = tmp_path / "published/local01/v1"
    fields = {
        "episode_uid": ["synthetic-uid"] * n,
        "source_frame_index": list(range(n)),
        "source_timestamp": np.arange(n) * 33_333_333,
    }
    for name in ("samples", "value", "lineage", "meta"):
        (v1 / name).mkdir(parents=True)
    conditions = [[0, 0, None, None]] * 3 + [[1, 1, None, None]] * 3 + [[None] * 4] * 2
    pq.write_table(
        pa.table(
            {
                **fields,
                "local01_condition": conditions,
                "local01_known": [[v is not None for v in row] for row in conditions],
            }
        ),
        v1 / "samples/local01_labels.parquet",
    )
    pq.write_table(pa.table({"condition": [0, 1]}), v1 / "samples/local01_candidates.parquet")
    pq.write_table(
        pa.table(
            {
                **fields,
                **{k: ["reference"] * n for k in ("observation_reference", "state_reference")},
                "task_prompt": ["Harvest tomatoes"] * n,
                "coarse_stage": ["harvest"] * n,
            }
        ),
        v1 / "value/episode_value_index.parquet",
    )
    write_json(v1 / "meta/info.json", {"schema": "local01-evidence-v1", "fps": 30})
    write_json(v1 / "meta/protocol.json", {})
    write_json(
        v1 / "lineage/source_mapping.json",
        {
            "episodes": {
                "synthetic-uid": {
                    "dataset": str(root),
                    "source_manifest_sha256": digest(root / "checksums.sha256"),
                    "episode_index": 0,
                    "frames": n,
                    "parquet": "data/episode_000000.parquet",
                }
            }
        },
    )
    files = [
        {"path": p.relative_to(v1).as_posix(), "size": p.stat().st_size, "sha256": digest(p)}
        for p in sorted(v1.rglob("*"))
        if p.is_file()
    ]
    write_json(v1 / "manifest.json", {"files": files})
    write_json(v1 / "_SUCCESS", {"manifest_sha256": digest(v1 / "manifest.json")})
    norm = tmp_path / "training/norm_stats.json"
    column = {"mean": [0.0] * 58, "std": [1.0] * 58, "q01": [-1.0] * 58, "q99": [1.0] * 58}
    write_json(norm, {"norm_stats": {"state": column, "actions": column}})
    return v1, norm


@pytest.fixture
def tiny_model(monkeypatch, tmp_path):
    original = siglip.Module
    monkeypatch.setattr(siglip, "Module", lambda **kw: original(**{**kw, "variant": "mu/56"}))
    config = pi0_config.Pi0Config(
        pi05=True,
        action_dim=58,
        action_horizon=3,
        max_token_len=256,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        image_keys=("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb", "interaction_0_rgb"),
    )
    model = config.create(jax.random.key(21))
    params = tmp_path / "tiny-params"
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(str(params.resolve()), args=ocp.args.PyTreeSave({"params": nnx.state(model).to_pure_dict()}))
    spec = tmp_path / "model.json"
    write_json(
        spec,
        {
            "model": {
                "pi05": True,
                "action_dim": 58,
                "action_horizon": 3,
                "max_token_len": 256,
                "paligemma_variant": "dummy",
                "action_expert_variant": "dummy",
                "dtype": "float32",
                "image_keys": list(config.image_keys),
            },
            "use_quantile_norm": True,
            "delta_arms": True,
        },
    )
    return model, config, params, spec


def test_actual_io_masks_scalar_condition_and_native_train_step(real_io, tiny_model, tmp_path):
    v1, norm = real_io
    model, config, _, _ = tiny_model
    reader = V1Reader(v1)
    before = reader.fingerprint
    try:
        raw = reader.observation(0, config.image_keys)
        actions, weights = reader.action_window(0, 8, delta_arms=True)
        assert np.all(weights[4:] == 0)
        assert np.all(weights[:, 8] == 0)
        assert np.all(weights[2:, 0] == 0)
        transform = ObservationTransform(config, norm, use_quantiles=True)
        positive = transform(raw, condition=1, actions=actions[:3])
        negative = transform(raw, condition=0)
        assert not np.array_equal(positive["tokenized_prompt"], negative["tokenized_prompt"])
        np.testing.assert_array_equal(raw["state"], np.linspace(-0.2, 0.2, 58).astype(np.float32))
        obs, target = observation_batch([positive])
        definition, params = nnx.split(model)
        tx = optax.adam(1e-3)
        state = utils.TrainState(
            step=jnp.array(0), params=params, model_def=definition, opt_state=tx.init(params), tx=tx, ema_decay=None
        )
        training = replace(cfg.get_config("debug"), model=config)
        updated, metrics = jax.jit(
            lambda s: train.train_step(
                training, jax.random.key(1), s, (obs, target, jnp.ones(1), jnp.asarray(weights[None, :3]))
            )
        )(state)
        assert int(updated.step) == 1
        assert np.isfinite(float(metrics["loss"]))
        assert any(
            not np.array_equal(a, b)
            for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(updated.params), strict=True)
        )
        noise = jnp.zeros((1, 3, 58))
        p = conditioned_actions(model, transform, raw, jax.random.key(2), noise=noise, condition=1, num_steps=2)
        n = conditioned_actions(model, transform, raw, jax.random.key(2), noise=noise, condition=0, num_steps=2)
        assert p.shape == (3, 58)
        assert np.isfinite(p).all()
        assert np.isfinite(n).all()
        assert V1Reader(v1).fingerprint == before
    finally:
        reader.close()


def test_streaming_cache_resume_integrity_and_strict_weights(real_io, tiny_model, tmp_path):
    v1, norm = real_io
    _, _, params, spec = tiny_model
    output = tmp_path / "training/features"
    metadata = extract_features(v1, params, spec, norm, output, batch_size=3)
    assert metadata["scope"] == "full-v1"
    x, uids, frames, _ = load_features(output)
    assert x.shape[0] == 8
    assert x.shape[1] == 64 + 58
    assert len(set(zip(uids, frames, strict=True))) == 8
    assert not metadata["conditioned"]
    extract_features(v1, params, spec, norm, output, batch_size=3, resume=True)
    np.testing.assert_array_equal(x, load_features(output)[0])
    progress = json.loads((output / "progress.json").read_text())
    progress["chunks"] = progress["chunks"][:1]
    progress["completed_rows"] = progress["chunks"][0]["end"]
    write_json(output / "progress.json", progress)
    (output / "_SUCCESS").unlink()
    with pytest.raises(FileNotFoundError):
        load_features(output)
    extract_features(v1, params, spec, norm, output, batch_size=3, resume=True)
    np.testing.assert_array_equal(x, load_features(output)[0])
    wrong = RecapCheckpointWeightLoader(str(params), "0" * 64)
    with pytest.raises(ValueError, match="content changed"):
        wrong.load({})
    loader = RecapCheckpointWeightLoader(str(params), checkpoint_identity(params))
    with pytest.raises(ValueError, match="leaves differ"):
        loader.load({"foreign": np.zeros(1)})
    changed = np.load(output / "features.npy", mmap_mode="r+")
    changed[0, 0] += 1
    changed.flush()
    with pytest.raises(ValueError, match="payload changed"):
        load_features(output)
    with pytest.raises(ValueError, match="chunk changed"):
        extract_features(v1, params, spec, norm, output, batch_size=3, resume=True)


def test_actor_data_loader_preserves_masks_and_rejects_unknown_formal_conditions(real_io, tiny_model, tmp_path):
    v1, norm = real_io
    _, config, _, _ = tiny_model
    feedback = tmp_path / "training/feedback"
    prepare_feedback(v1, feedback)
    data = RecapPolicyView(
        repo_id="recap-test",
        asset_id="recap-test",
        v1_root=str(v1),
        condition_root=str(feedback),
        norm_file=str(norm),
        use_quantile_norm=True,
        condition_source="local-feedback",
        delta_arms=True,
        recap_model=config,
    )
    dataset = data_loader.create_torch_dataset(data, 3, config, sampling_mode="epoch_shuffle")
    try:
        assert len(dataset) == 6  # The two Unknown frames never become negative actor examples.
        assert data_loader.transform_dataset(dataset, data) is dataset
        item = dataset[0]
        assert item["bc_action_weight"].shape == (3, 58)
        assert np.all(item["actions"][item["bc_action_weight"] == 0] == 0)
        identity, ids = reproducibility._source_identity(data, dataset)  # noqa: SLF001
        assert identity["condition_source"] == "local-feedback"
        assert ids.shape == (6, 2)
        formal = RecapPolicyData(condition_source="local-feedback")
        with pytest.raises(ValueError, match="model-derived"):
            formal.preflight(replace(cfg.get_config("debug"), num_workers=0))
        destination = tmp_path / "checkpoint-assets"
        destination.mkdir()
        data.save_extra_assets(destination)
        assert digest(destination / "norm_stats.json") == digest(norm)
    finally:
        dataset.close()


def test_condition_validation_and_strict_token_budget():
    assert condition_prompt("Harvest tomatoes", 1).startswith("Behavior quality: positive.")
    assert condition_prompt("Harvest tomatoes", None) == "Harvest tomatoes"
    with pytest.raises(ValueError, match="known scalar"):
        condition_prompt("Harvest tomatoes", np.nan)
    with pytest.raises(ValueError, match="unconditioned"):
        condition_prompt("Behavior quality: positive. Harvest tomatoes", 0)
    tokenizer = PaligemmaTokenizer(4)
    with pytest.raises(ValueError, match="exceeds"):
        tokenizer.tokenize("Harvest tomatoes", np.zeros(58), reject_truncation=True)
    assert tokenizer.tokenize("Harvest tomatoes", np.zeros(58))[0].shape == (4,)


def test_formal_actor_release_and_native_loader_preflight(local_release, tiny_model, tmp_path, monkeypatch):
    from scripts.run_training import preflight
    from training_configs.experiments.tomato_sharpa.recap.policy import build_config

    v1, norm = local_release
    _, _, params, spec = tiny_model
    artifact = tmp_path / "training/advantage"
    artifact.mkdir()
    pq.write_table(
        pa.table(
            {
                "episode_uid": ["synthetic-uid"] * 8,
                "source_frame_index": list(range(8)),
                "improvement_condition": [0, 0, 0, 1, 1, 1, None, None],
                "advantage_valid": [True] * 6 + [False] * 2,
                "advantage": [-1.0] * 3 + [1.0] * 3 + [None] * 2,
            }
        ),
        artifact / "advantage.parquet",
    )
    write_json(
        artifact / "metadata.json",
        {
            "schema": "recap-scalar-advantage-v1",
            "source_manifest_sha256": digest(v1 / "manifest.json"),
            "advantage_sha256": digest(artifact / "advantage.parquet"),
        },
    )
    release = tmp_path / "training/policy-release.json"
    write_json(
        release,
        {
            "schema": "recap-policy-release-v1",
            "dataset_root": str(v1),
            "advantage_root": str(artifact),
            "advantage_metadata_sha256": digest(artifact / "metadata.json"),
            "model_spec": str(spec),
            "model_spec_sha256": digest(spec),
            "params": str(params),
            "params_sha256": checkpoint_identity(params),
            "norm_file": str(norm),
            "norm_sha256": digest(norm),
            "experiment": "synthetic-policy-check",
            "lr_schedule": {"warmup_steps": 1, "peak_lr": 1e-5, "decay_steps": 2, "decay_lr": 1e-6},
            "optimizer": {"clip_gradient_norm": 0.5},
            "seed": 0,
            "model_seed": 0,
            "data_seed": 1,
            "augmentation_seed": 2,
            "save_interval": 1,
            "keep_period": 1,
            "batch_size": 1,
            "fsdp_devices": 1,
            "num_train_steps": 2,
        },
    )
    monkeypatch.setenv("PI05_RECAP_POLICY_RELEASE", str(release))
    config = build_config()
    report = preflight(config)
    assert config.lr_schedule.peak_lr == 1e-5
    assert config.optimizer.clip_gradient_norm == 0.5
    assert config.data_seed == 1
    assert config.keep_period == 1
    assert report["frames"] == 8
    assert not report["training_started"]
    view = config.data.create(config.assets_dirs, config.model)
    assert view.recap_local
    assert not getattr(view, "recap_policy", False)
    assert view.recap_advantage_root == str(artifact)
    assert all(t.reject_truncation for t in view.model_transforms.inputs if hasattr(t, "reject_truncation"))


def test_batched_decode_matches_individual_nearest_pts_reads(real_io, tiny_model):
    from openpi.policies.fr3_sharpa_policy import _parse_image
    from openpi.training.recap_inputs import CAMERAS

    v1, _ = real_io
    _, config, _, _ = tiny_model
    reader = V1Reader(v1)
    try:
        positions = [0, 2, 3, 7]
        batch = reader.observations(positions, config.image_keys)
        root, info, numeric = reader.episode("synthetic-uid")
        for j, position in enumerate(positions):
            for key in config.image_keys:
                camera = next(k for k in CAMERAS[key] if k in info["features"])
                path = root / info["video_path"].format(episode_chunk=0, episode_index=0, video_key=camera)
                pixels = reader._video.read(path, [numeric["timestamp"][position]], 0.5 / 30 + 1e-6)  # noqa: SLF001
                np.testing.assert_array_equal(batch[j]["image"][key], _parse_image(pixels[0].numpy()))
    finally:
        reader.close()


def test_full_shard_merge_checks_exact_coverage_and_source_integrity(real_io, tiny_model, tmp_path):
    from scripts.recap_full_cache import merge
    from scripts.recap_full_cache import prepare
    from scripts.recap_full_cache import verify

    v1, norm = real_io
    _, _, params, spec = tiny_model
    work = tmp_path / "training/full-job"
    job = prepare(v1, work, shards=1, expected_frames=8)
    shard = job["shards"][0]
    extract_features(v1, params, spec, norm, shard["cache"], selection=shard["selection"], batch_size=3)
    output = tmp_path / "training/full-features"
    report = merge(v1, work, output, params=params)
    assert report["frames"] == 8
    assert report["source_files_unchanged"]
    assert report["pretrained_weights_unchanged"]
    assert report["missing_frames"] == 0
    assert report["duplicate_frames"] == 0
    assert report["scope"] == "full-v1"
    assert verify(v1, output, expected_frames=8)["status"] == "PASSED"
    with pytest.raises(ValueError, match="coverage"):
        verify(v1, output, expected_frames=9)
    indices = np.load(shard["indices"])
    np.save(shard["indices"], indices[::-1])
    with pytest.raises(ValueError, match="plan was altered"):
        merge(v1, work, tmp_path / "training/corrupt-merge")


@pytest.fixture
def local_release(real_io, tmp_path):
    import shutil

    v1, norm = real_io
    root = tmp_path / "published/RECAP/local/2.0s/v1-test"
    shutil.copytree(v1, root)
    source = Path(json.loads((v1 / "lineage/source_mapping.json").read_text())["episodes"]["synthetic-uid"]["dataset"])
    table = pq.read_table(source / "data/episode_000000.parquet")
    labels = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, np.nan, np.nan]
    for name, values in {
        "source_frame_index": list(range(8)),
        "quality_label": labels,
        "quality_known": [True] * 6 + [False] * 2,
        "quality_conflict": [False] * 8,
        "observation.image_available": [[True] * 4] * 8,
    }.items():
        table = table.append_column(name, pa.array(values))
    (root / "data/chunk-000").mkdir(parents=True)
    pq.write_table(table, root / "data/chunk-000/episode_000000.parquet")
    info = {
        "schema": "local01-evidence-v1",
        "local_recap_format": "local-recap-lerobot-v1",
        "fps": 30,
        "chunks_size": 1000,
        "total_frames": 8,
        "total_episodes": 1,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    write_json(root / "meta/info.json", info)
    (root / "meta/episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "source_episode_uid": "synthetic-uid", "length": 8}) + "\n"
    )
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "Harvest tomatoes"}) + "\n")
    write_json(root / "meta/generation.json", {"config": {"negative_window_s": 2.0}})
    for original, new in [
        ("cam0", "head"),
        ("cam1", "wrist_right"),
        ("cam2", "wrist_left"),
        ("interaction", "interaction"),
    ]:
        link = root / f"videos/chunk-000/observation.images.{new}/episode_000000.mp4"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(source / f"videos/observation.images.{original}/episode_000000.mp4")
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in ("manifest.json", "_SUCCESS"):
            continue
        item = {"path": p.relative_to(root).as_posix(), "size": p.stat().st_size, "sha256": digest(p)}
        if p.is_symlink():
            item.update(
                target=str(p.resolve()),
                source_manifest=str(source / "checksums.sha256"),
                source_manifest_sha256=digest(source / "checksums.sha256"),
                source_relative=p.resolve().relative_to(source).as_posix(),
            )
        files.append(item)
    write_json(root / "manifest.json", {"files": files})
    write_json(root / "_SUCCESS", {"manifest_sha256": digest(root / "manifest.json")})
    return root, norm


def test_stored_scalar_labels_and_readonly_cache_binding(real_io, local_release, tiny_model, tmp_path):
    from openpi.training.recap import read_feedback
    from openpi.training.recap_dataset import bind_features
    from openpi.training.recap_head import load_features

    original, norm = real_io
    local, _ = local_release
    _, _, params, spec = tiny_model
    cache = tmp_path / "training/original-features"
    extract_features(original, params, spec, norm, cache, batch_size=3)
    before = digest(cache / "metadata.json"), digest(cache / "features.npy")
    feedback, report = read_feedback(local)
    # The stored scalar field wins over the legacy source slot on frame zero.
    assert feedback["quality_label"][0].as_py() == 1
    assert report["valid_frames"] == 6
    assert report["negative_frames"] == 2
    view = tmp_path / "training/bound-features"
    bind_features(local, cache, view)
    x, uids, frames, meta = load_features(view)
    assert isinstance(x, np.memmap)
    assert meta["source_manifest_sha256"] == digest(local / "manifest.json")
    assert before == (digest(cache / "metadata.json"), digest(cache / "features.npy"))
    assert not (view / "features.npy").exists()
    binding = json.loads((view / "binding.json").read_text())
    binding["rows"] = 9
    write_json(view / "binding.json", binding)
    with pytest.raises(ValueError, match="binding proof"):
        load_features(view)


def test_standard_advantage_join_never_uses_quality_as_condition(local_release, tmp_path):
    from openpi.training.local_recap import AdvantageCondition
    from openpi.training.local_recap import PreserveLocalSupervision

    root, _ = local_release
    artifact = tmp_path / "training/advantage"
    artifact.mkdir()
    pq.write_table(
        pa.table(
            {
                "episode_uid": ["synthetic-uid"] * 8,
                "source_frame_index": range(8),
                "advantage": [-0.2, 0.2] + [None] * 6,
                "advantage_valid": [True, True] + [False] * 6,
                "improvement_condition": [0, 1] + [None] * 6,
            }
        ),
        artifact / "advantage.parquet",
    )
    write_json(
        artifact / "metadata.json",
        {
            "schema": "recap-scalar-advantage-v1",
            "source_manifest_sha256": digest(root / "manifest.json"),
            "advantage_sha256": digest(artifact / "advantage.parquet"),
        },
    )
    condition = AdvantageCondition(root, artifact, digest(artifact / "metadata.json"))
    raw = {
        "prompt": "Harvest tomatoes",
        "episode_index": 0,
        "source_frame_index": 0,
        "quality_label": 1.0,
        "quality_known": True,
        "quality_conflict": False,
        "action": np.ones((3, 58)),
        "recap.local01_condition": np.ones(4),
        "recap.local01_known": np.ones(4, bool),
        "recap.max_horizon": np.ones(4, int) * 3,
        "recap.action_mask": np.ones(58, bool),
        "recap.action_weight": np.full(58, 0.25),
    }
    transform = PreserveLocalSupervision(lambda d: {"actions": d["action"], "prompt": d["prompt"]}, condition)
    result = transform(raw)
    assert "negative" in result["prompt"]
    assert result["bc_action_weight"].sum() == 3 * 58
    result = transform({**raw, "source_frame_index": 2})
    assert result["prompt"] == "Harvest tomatoes"
    assert result["bc_action_weight"].sum() == 3 * 58
    assert not result["recap_supervision"]["condition_valid"]
    view = cfg.DataConfig(
        repo_id="fake",
        recap_local=True,
        recap_advantage_root=str(artifact),
        recap_advantage_metadata_sha256=digest(artifact / "metadata.json"),
        lerobot_datasets=(cfg.LeRobotDatasetSpec(repo_id="test/recap", root=str(root)),),
        data_transforms=transforms.Group(inputs=[lambda d: {"actions": d["action"], "prompt": d["prompt"]}]),
    )
    standard = data_loader.transform_dataset([raw, {**raw, "source_frame_index": 2}], view)
    assert "negative" in standard[0]["prompt"]
    assert standard[1]["bc_action_weight"].sum() == 3 * 58
    metadata = json.loads((artifact / "metadata.json").read_text())
    write_json(artifact / "metadata.json", {**metadata, "diagnostic_only": True})
    with pytest.raises(ValueError, match="Diagnostic Advantage"):
        AdvantageCondition(root, artifact, digest(artifact / "metadata.json"))
    write_json(artifact / "metadata.json", metadata)
    # A forged condition disagreeing with Advantage must fail even with fresh checksums.
    table = pq.read_table(artifact / "advantage.parquet").set_column(
        4, "improvement_condition", pa.array([1, 1] + [None] * 6)
    )
    pq.write_table(table, artifact / "advantage.parquet")
    meta = json.loads((artifact / "metadata.json").read_text())
    meta["advantage_sha256"] = digest(artifact / "advantage.parquet")
    write_json(artifact / "metadata.json", meta)
    with pytest.raises(ValueError, match="scalar sign"):
        AdvantageCondition(root, artifact, digest(artifact / "metadata.json"))


def test_v2_native_flow_matching_dropout_preserves_stage_and_loss(tiny_model):
    """The actual pi0 loss sees the stage-only prompt with unchanged action weights."""
    model, config, _, _ = tiny_model
    observation = config.fake_obs(1)
    plain = jnp.zeros((1, config.max_token_len), jnp.int32)
    conditioned = plain.at[:, :3].set(jnp.array([3, 4, 5]))
    mask = jnp.ones_like(plain, bool)
    observation = observation.replace(
        tokenized_prompt=conditioned,
        tokenized_prompt_mask=mask,
        unconditioned_tokenized_prompt=plain,
        unconditioned_tokenized_prompt_mask=mask,
    )
    actions = jnp.ones((1, 3, 58))
    weights = jnp.ones_like(actions).at[:, 2].set(0)
    key = jax.random.key(75)
    model.advantage_condition_dropout = 1.0
    loss_dropped = model.compute_loss(key, observation, actions, train=True, action_weights=weights)
    model.advantage_condition_dropout = 0.0
    expected = model.compute_loss(
        key, observation.replace(tokenized_prompt=plain), actions, train=True, action_weights=weights
    )
    np.testing.assert_array_equal(loss_dropped, expected)
