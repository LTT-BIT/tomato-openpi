"""FLASH input selections reach the cached loader, model and recovery contract."""

from dataclasses import replace
import json
from pathlib import Path

import jax
import numpy as np
import pytest
from test_flash_training import prepared as absolute_prepared
from test_flash_training import test_fullft_update_checkpoint_and_rejected_nonfinite as fullft_check

from openpi.models import model as model_lib
from openpi.training import flash_native as native
from openpi.training.flash_inputs import CAMERAS
from openpi.training.flash_loader import WorkerDataset
from scripts import training_ui_config as editor
from scripts.training_environment import cuda_environment
from training_configs import common

PREFIX = "training_configs.experiments.tomato_sharpa.flash."


@pytest.mark.parametrize("trial", ["fullft", "f1", "f2", "f3", "f4", "reference_fullft"])
@pytest.mark.parametrize("mode", ["stage", "global"])
@pytest.mark.parametrize("views", [3, 4])
def test_ui_inputs_snapshot_and_isolation(trial, mode, views, tmp_path):
    stem = (
        f"tomato_fr3_sharpa_flash_{trial}_v1"
        if trial != "reference_fullft"
        else "tomato_fr3_sharpa_reference_fullft_v1"
    )
    module = PREFIX + stem
    original = editor.source_config(module)
    values = {
        **editor.config_values(original),
        "prompt_mode": mode,
        "video_views": views,
        "global_prompt": "Pick tomatoes and return the truss",
        "asset_id": "new_inputs",
        "assets_dir": str(tmp_path),
    }
    config = editor.apply_overrides(original, values)
    assert set(config.model.fake_obs().images) == set(tuple(CAMERAS)[:views])
    scope = {}
    exec(editor.personal_source(module, "tester", values), scope)
    restored = scope["build_config"]()
    assert restored.model == config.model
    assert restored.data == config.data
    assert editor.config_values(restored) == editor.config_values(config)
    assert editor.config_values(restored)["prompt_mode"] == mode
    assert editor.config_values(restored)["video_views"] == views
    assert config.model.rtc_max_delay == 0
    with pytest.raises(ValueError, match="asset_id"):
        editor.apply_overrides(original, {**values, "asset_id": original.data.assets.asset_id})


def annotated(tmp_path, mode="stage", views=4):
    original = absolute_prepared.__wrapped__(tmp_path)
    root = Path(original.data.lerobot_datasets[0].root)
    info = json.loads((root / "meta/info.json").read_text())
    info["features"]["observation.images.interaction"] = {"shape": [32, 32, 3], "dtype": "video"}
    (root / "meta/info.json").write_text(json.dumps(info))
    directory = root / "annotations/subtasks/coarse"
    directory.mkdir(parents=True)
    for episode in range(6):
        (directory / f"episode_{episode:06d}.json").write_text(
            json.dumps(
                {
                    "segments": [
                        {"start_frame": 0, "end_frame": 20, "text": "Grasp the truss"},
                        {"start_frame": 20, "end_frame": 80, "text": "Pick the tomato"},
                    ]
                }
            )
        )
    values = {
        **editor.config_values(original),
        "num_workers": 1,
        "prompt_mode": mode,
        "video_views": views,
        "global_prompt": "Complete the full tomato task",
        "asset_id": f"inputs_{mode}_{views}",
    }
    config = editor.apply_overrides(original, values)
    native.prepare(config)
    return native.bind_stats(config), directory


@pytest.mark.parametrize("mode", ["stage", "global"])
@pytest.mark.parametrize("views", [3, 4])
def test_cached_prompt_boundaries_and_model_preprocessing(mode, views, tmp_path, monkeypatch):
    config, directory = annotated(tmp_path, mode, views)
    dataset = native.NativeDataset(config)
    record = dataset.train[0]
    index = {"id": record["id"], "start": 19}
    first = dataset.window(index)
    second = dataset.window({**index, "start": 20})
    expected = ("Grasp the truss", "Pick the tomato") if mode == "stage" else ("Complete the full tomato task",) * 2
    assert (first[-1], second[-1]) == expected

    # Constructed worker observations never re-read annotations or numeric parquet.
    class Tokenizer:
        def tokenize(self, prompt, state):
            return np.ones(8, np.int32), np.ones(8, bool)

    dataset.tokenizer = Tokenizer()
    worker = WorkerDataset(dataset)
    worker.initialized = True
    monkeypatch.setattr(worker, "image", lambda index, role: np.full((32, 32, 3), 150, np.uint8))

    def unexpected(*args, **kwargs):
        raise AssertionError("Repeated file read in a cached window")

    monkeypatch.setattr(native, "read_numeric", unexpected)
    monkeypatch.setattr(Path, "read_text", unexpected)
    obs, history, target = worker[index]
    assert history.shape == (1, 8, 58)
    assert target.shape == (1, 54, 58)
    assert len(worker.frames) == views
    worker[index]
    assert len(worker.frames) == views
    processed = model_lib.preprocess_observation(jax.random.key(0), obs, train=True, image_keys=config.model.image_keys)
    assert tuple(processed.images) == tuple(CAMERAS)[:views]
    assert all(np.isfinite(np.asarray(image)).all() for image in processed.images.values())
    monkeypatch.undo()
    # Changing selected inputs or an active stage annotation rejects reuse.
    changed = replace(config, model=replace(config.model, image_keys=tuple(CAMERAS)[: (3 if views == 4 else 4)]))
    with pytest.raises(ValueError, match="contract changed"):
        native.preflight(changed)
    path = directory / f"episode_{record['episode']:06d}.json"
    content = json.loads(path.read_text())
    content["segments"][0]["text"] = "A revised stage instruction"
    path.write_text(json.dumps(content))
    if mode == "stage":
        with pytest.raises(ValueError, match="Data/source"):
            native.preflight(config)
    else:
        native.preflight(config)


def test_four_view_t3_update_and_checkpoint(tmp_path, monkeypatch):
    from dataclasses import fields

    from openpi.models.pi0_flash import Pi0FlashConfig
    from openpi.models.pi0_flash_delta_t3 import Pi0FlashDeltaT3Config

    config, _ = annotated(tmp_path)
    config = replace(
        config,
        model=Pi0FlashDeltaT3Config(**{f.name: getattr(config.model, f.name) for f in fields(Pi0FlashConfig)}),
        data=replace(config.data, assets=replace(config.data.assets, asset_id="four_view_t3")),
    )
    native.prepare(config)
    from openpi.models.pi0_flash import Pi0Flash

    original_encode = Pi0Flash.encode_condition
    seen = []

    def encode_four_views(self, observation):
        assert set(observation.images) == set(CAMERAS)
        result = original_encode(self, observation)
        # Four 2x2 patch grids plus eight text tokens in the reduced model.
        assert result[0].shape[-1] == 4 * 4 + 8
        seen.append(True)
        return result

    monkeypatch.setattr(Pi0Flash, "encode_condition", encode_four_views)
    fullft_check(native.bind_stats(config), monkeypatch, tmp_path, reference=False)
    assert seen


def test_shared_memory_environment(monkeypatch):
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    common.configure_environment()
    import os

    assert {key: os.environ[key] for key in common.CUDA_MEMORY_SETTINGS} == common.CUDA_MEMORY_SETTINGS
    env = cuda_environment(
        ["2", "3"], {"JAX_PLATFORMS": "cpu", "JAX_PLATFORM_NAME": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    )
    assert env["JAX_PLATFORMS"] == "cuda"
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert "JAX_PLATFORM_NAME" not in env
    assert all(env[k] == v for k, v in common.CUDA_MEMORY_SETTINGS.items())
