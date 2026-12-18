"""Independent FLASH controls persist across every algorithm transition."""

from itertools import product

import pytest

from openpi.models.pi0_flash import Pi0FlashConfig
from openpi.models.pi0_flash_delta_t3 import Pi0FlashDeltaT3Config
from openpi.training.flash_delta_t3_ui import options
from scripts import training_ui_config as editor

MODULE = "training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_flash_fullft_v1"
CHOICES = list(product(("absolute", "delta"), (False, True), (0.0, 0.5)))


def fields_for(choice):
    action, timestamp, beta = choice
    return {"action_semantics": action, "flash_timestamp": timestamp, "flash_correlation_beta": beta}


@pytest.mark.parametrize("source", CHOICES)
@pytest.mark.parametrize("target", CHOICES)
def test_select_save_reload_preserves_training_contract(source, target, tmp_path):
    baseline = editor.source_config(MODULE)
    original = editor.apply_overrides(
        baseline, {**editor.config_values(baseline), **fields_for(source), "asset_id": "source"}
    )
    values = {
        **editor.config_values(original),
        **fields_for(target),
        "asset_id": "target",
        "assets_dir": str(tmp_path),
        "batch_size": 8,
    }
    config = editor.apply_overrides(original, values)
    assert options(config) == fields_for(target)
    if target == ("absolute", False, 0):
        assert type(config.model) is Pi0FlashConfig
    else:
        assert type(config.model) is Pi0FlashDeltaT3Config
        assert config.model.delta == (target[0] == "delta")
        assert config.model.t3_assets == str(tmp_path / "target")
        assert not config.model.t3_sha256
    assert config.policy_metadata["training_action_semantics"] == (
        "delta_arms_absolute_hands" if target[0] == "delta" else "absolute"
    )
    assert config.model.rtc_max_delay == 0
    assert not config.data.extra_delta_transform
    assert config.data.lerobot_datasets == original.data.lerobot_datasets
    assert config.lr_schedule == original.lr_schedule
    scope = {}
    exec(editor.personal_source(MODULE, "tester", values), scope)
    restored = scope["build_config"]()
    assert restored.model == config.model
    assert restored.weight_loader == config.weight_loader
    assert options(restored) == fields_for(target)
    if source != target:
        with pytest.raises(ValueError, match="asset_id"):
            editor.apply_overrides(original, {**values, "asset_id": original.data.assets.asset_id})
    with pytest.raises(ValueError, match="RTC"):
        editor.apply_overrides(original, {**values, "rtc_max_delay": 1})


@pytest.mark.parametrize("choice", CHOICES)
@pytest.mark.parametrize("mode", ["stage", "global"])
@pytest.mark.parametrize("views", [3, 4])
def test_all_controls_are_independent(choice, mode, views, tmp_path):
    original = editor.source_config(MODULE)
    values = {
        **editor.config_values(original),
        **fields_for(choice),
        "prompt_mode": mode,
        "video_views": views,
        "asset_id": "independent",
        "assets_dir": str(tmp_path),
    }
    result = editor.apply_overrides(original, values)
    assert options(result) == fields_for(choice)
    assert len(result.model.image_keys) == views
    assert result.data.base_config.prompt_mode == mode
    assert not result.data.extra_delta_transform


def test_removed_presets_and_unsupported_options():
    catalog = editor.baseline_catalog()
    flash = [row for row in catalog if ".flash." in row["id"]]
    assert len(flash) == 3
    assert {row["id"].split(".")[-1] for row in flash} == {
        "tomato_fr3_sharpa_flash_fullft_v1",
        "tomato_fr3_sharpa_flash_fullft_v2",
        "tomato_fr3_sharpa_reference_fullft_v1",
    }
    original = editor.source_config(MODULE)
    with pytest.raises(ValueError, match="不支持"):
        editor.apply_overrides(original, {**editor.config_values(original), "flash_trial": "f4"})
    for module in (
        "training_configs.experiments.tomato_wuji.baseline.tomato_fr3_lora_v1",
        "training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_reference_fullft_v1",
    ):
        original = editor.source_config(module)
        assert not editor.defaults(module)["protocol"]["flash_features_available"]
        with pytest.raises(ValueError, match="FLASH"):
            editor.apply_overrides(original, {**editor.config_values(original), "flash_timestamp": True})


def test_custom_beta_roundtrip():
    config = editor.source_config(MODULE)
    config = editor.apply_overrides(
        config,
        {
            **editor.config_values(config),
            "action_semantics": "absolute",
            "flash_correlation_beta": 0.3,
            "asset_id": "custom",
        },
    )
    restored = editor.apply_overrides(config, editor.config_values(config))
    assert restored.model == config.model
    assert restored.model.correlation_beta == 0.3
    assert not restored.model.delta


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("flash_timestamp", 1),
        ("flash_correlation_beta", True),
        ("flash_correlation_beta", float("nan")),
        ("flash_correlation_beta", 1.0),
    ],
)
def test_invalid_controls_fail(field, value):
    config = editor.source_config(MODULE)
    with pytest.raises(ValueError, match="FLASH"):
        editor.apply_overrides(config, {**editor.config_values(config), field: value, "asset_id": "bad"})
