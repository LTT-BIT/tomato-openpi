"""Four model combinations on one causal dataset, with independent input choices."""

from dataclasses import replace
from itertools import product

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_flash_training import prepared as prepared_fixture
from test_flash_training import test_fullft_update_checkpoint_and_rejected_nonfinite as fullft_check

from openpi.models.mamba3.config import Mamba3Config
from openpi.training import flash_native as native
from openpi.training.mamba_weight_loader import merge_vlm_weights
from scripts import training_ui_config as ui

MODULE = "training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_flash_fullft_v1"


def build_case(base, network, output, action, *, timestamp=False, beta=0.0):
    values = {
        **ui.config_values(base),
        "network_architecture": network,
        "output_format": output,
        "action_semantics": action,
        "flash_timestamp": timestamp,
        "flash_correlation_beta": beta,
        "asset_id": f"{network}_{output}_{action}_{timestamp}_{beta}",
        "num_workers": 1,
    }
    config = ui.apply_overrides(base, values)
    if network == "mamba":
        config = replace(
            config,
            model=replace(
                config.model,
                mamba=Mamba3Config(hidden_size=32, state_size=8, head_dim=8),
                mamba_depth=1,
                mamba_mlp_dim=64,
                film_mlp_dim=64,
                context_heads=2,
                context_vision_tokens=4,
                context_language_tokens=2,
                context_global_tokens=1,
            ),
        )
    native.prepare(config)
    return native.bind_stats(config)


@pytest.mark.parametrize(
    ("network", "output", "action"), product(("transformer", "mamba"), ("flash", "pi05"), ("absolute", "delta"))
)
def test_real_update_and_complete_recovery(tmp_path, monkeypatch, network, output, action):
    base = prepared_fixture.__wrapped__(tmp_path)
    config = build_case(base, network, output, action)
    report = native.preflight(config)
    assert report["predictor"] == {"network_architecture": network, "output_format": output}
    fullft_check(config, monkeypatch, tmp_path, reference=False)


@pytest.mark.parametrize(
    ("network", "output", "action", "views", "prompt", "timestamp", "beta"),
    product(
        ("transformer", "mamba"),
        ("flash", "pi05"),
        ("absolute", "delta"),
        (3, 4),
        ("stage", "global"),
        (False, True),
        (0.0, 0.5),
    ),
)
def test_independent_inputs_and_personal_snapshot(tmp_path, network, output, action, views, prompt, timestamp, beta):
    base = ui.source_config(MODULE)
    values = {
        **ui.config_values(base),
        "network_architecture": network,
        "output_format": output,
        "action_semantics": action,
        "video_views": views,
        "prompt_mode": prompt,
        "flash_timestamp": timestamp,
        "flash_correlation_beta": beta,
        "assets_dir": str(tmp_path),
        "asset_id": "independent",
    }
    config = ui.apply_overrides(base, values)
    assert len(config.model.image_keys) == views
    assert config.data.base_config.prompt_mode == prompt
    assert not config.data.extra_delta_transform
    assert ui.config_values(config)["network_architecture"] == network
    assert ui.config_values(config)["output_format"] == output
    scope = {}
    exec(ui.personal_source(MODULE, "tester", values), scope)
    restored = scope["build_config"]()
    assert restored.model == config.model
    assert restored.weight_loader == config.weight_loader
    if (network, output, action, views, prompt, timestamp, beta) != (
        "transformer",
        "flash",
        "absolute",
        3,
        "stage",
        False,
        0.0,
    ):
        with pytest.raises(ValueError, match="asset_id"):
            ui.apply_overrides(base, {**values, "asset_id": base.data.assets.asset_id})


@pytest.mark.parametrize(("timestamp", "beta"), [(True, 0.0), (False, 0.5), (True, 0.5)])
def test_mamba_flash_t3_stays_in_coefficient_space(tmp_path, timestamp, beta):
    base = prepared_fixture.__wrapped__(tmp_path)
    config = build_case(base, "mamba", "flash", "delta", timestamp=timestamp, beta=beta)
    from openpi.training.flash_delta_t3_data import load

    arrays = load(config.model)
    assert arrays["mean"].shape == (54, 58)
    assert arrays["cholesky"].shape == (406, 406)
    other = ui.apply_overrides(config, {**ui.config_values(config), "output_format": "pi05", "asset_id": "pi05_output"})
    assert other.model.timestamp == timestamp
    assert other.model.correlation_beta == beta
    with pytest.raises(ValueError, match="digest"):
        load(replace(other.model, t3_assets=config.model.t3_assets, t3_sha256=config.model.t3_sha256))
    with pytest.raises(ValueError, match="Network/output"):
        native.preflight(
            replace(
                config,
                model=replace(config.model, network_architecture="transformer"),
                weight_loader=replace(config.weight_loader, network_architecture="transformer"),
            )
        )


def test_strict_mamba_loader_keeps_only_new_roots_and_requires_all_vlm():
    params = {
        "PaliGemma": {"llm": {"kernel": jnp.ones((2, 2))}, "img": {"kernel": jnp.ones((2, 2))}},
        "context_compressor": {"kernel": jax.ShapeDtypeStruct((2, 2), jnp.float32)},
        "action_expert": {"kernel": jax.ShapeDtypeStruct((2, 2), jnp.float32)},
    }
    source = {"PaliGemma": {"llm": {"kernel": np.ones((2, 2))}, "img": {"kernel": np.ones((2, 2))}}}
    result, report = merge_vlm_weights(params, source)
    assert report["reused_vlm_leaves"] == 2
    assert isinstance(result["action_expert"]["kernel"], jax.ShapeDtypeStruct)
    with pytest.raises(ValueError, match="Missing required"):
        merge_vlm_weights(params, {"PaliGemma": {"img": source["PaliGemma"]["img"]}})


@pytest.mark.parametrize("output", ["flash", "pi05"])
def test_mamba_fourth_camera_mask_and_prediction_token_count(tmp_path, monkeypatch, output):
    from test_flash_inputs import annotated
    from test_flash_training import shrink_network

    from openpi.models.mamba3.action_expert import MambaActionExpert

    base, _ = annotated(tmp_path)
    config = build_case(base, "mamba", output, "delta")
    config = replace(
        config,
        model=replace(
            config.model, dtype="float32", max_token_len=8, mamba=replace(config.model.mamba, dtype="float32")
        ),
    )
    # A freshly zero-initialized SigLIP head intentionally suppresses image differences.
    shrink_network(monkeypatch, head_zeroinit=False)
    m = config.model.create(jax.random.key(0))
    for block in m.action_expert.blocks.values():
        block.film_out.kernel.value = jax.random.normal(jax.random.key(4), block.film_out.kernel.shape) * 0.01
    obs = config.model.fake_obs()
    obs = replace(
        obs,
        tokenized_prompt=jnp.ones_like(obs.tokenized_prompt),
        images={
            k: jax.random.uniform(jax.random.key(i + 10), v.shape, minval=-1, maxval=1)
            for i, (k, v) in enumerate(obs.images.items())
        },
    )
    changed = replace(obs, images={**obs.images, "interaction_0_rgb": -obs.images["interaction_0_rgb"]})
    original = m.encode_condition(obs)[1]
    modified = m.encode_condition(changed)[1]
    assert any(
        not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(original), jax.tree.leaves(modified), strict=True)
    )
    masked = replace(obs, image_masks={**obs.image_masks, "interaction_0_rgb": jnp.zeros(1, bool)})
    masked_changed = replace(changed, image_masks=masked.image_masks)
    for a, b in zip(
        jax.tree.leaves(m.encode_condition(masked)[1]),
        jax.tree.leaves(m.encode_condition(masked_changed)[1]),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    seen = []
    original_call = MambaActionExpert.__call__

    def tracked(self, values, time, condition):
        seen.append(values.shape[1])
        return original_call(self, values, time, condition)

    monkeypatch.setattr(MambaActionExpert, "__call__", tracked)
    history = jnp.ones((1, 8, 58)) * 0.1
    result = m.sample_actions(jax.random.key(3), obs, history=history, num_steps=1)
    assert result.shape == (1, 50, 58)
    assert set(seen) == {7 if output == "flash" else 50}
    m.sample_actions(jax.random.key(5), changed, history=history, num_steps=1)
    np.testing.assert_array_equal(result, m.sample_actions(jax.random.key(3), obs, history=history, num_steps=1))


def test_vlm_loader_and_single_stream_prefix_match_transformer(tmp_path, monkeypatch):
    from dataclasses import fields

    from test_flash_training import shrink_network

    from openpi.models import model as model_lib
    from openpi.models.pi0 import make_attn_mask
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import download

    base = prepared_fixture.__wrapped__(tmp_path)
    config = build_case(base, "mamba", "flash", "absolute")
    config = replace(
        config,
        model=replace(
            config.model, dtype="float32", max_token_len=8, mamba=replace(config.model.mamba, dtype="float32")
        ),
    )
    shrink_network(monkeypatch, head_zeroinit=False)
    original_config = Pi0Config(**{f.name: getattr(config.model, f.name) for f in fields(Pi0Config)})
    original = original_config.create(jax.random.key(1))
    m = config.model.create(jax.random.key(2))
    source = nnx.state(original).to_pure_dict()
    monkeypatch.setattr(model_lib, "restore_params", lambda *args, **kwargs: source)
    monkeypatch.setattr(download, "maybe_download", lambda path: tmp_path)
    state = nnx.state(m)
    loaded = config.weight_loader.load(state.to_pure_dict())
    state.replace_by_pure_dict(loaded)
    nnx.update(m, state)
    obs = config.model.fake_obs()
    obs = replace(obs, tokenized_prompt_mask=obs.tokenized_prompt_mask.at[:, -2:].set(False))
    tokens, mask, ar = original.embed_prefix(obs)
    (reference, _), _ = original.PaliGemma.llm(
        [tokens, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1
    )
    tokens2, mask2, ar2 = m.embed_prefix(obs)
    (actual,), _ = m.PaliGemma.llm([tokens2], mask=make_attn_mask(mask2, ar2), positions=jnp.cumsum(mask2, axis=1) - 1)
    np.testing.assert_array_equal(mask2, mask)
    np.testing.assert_allclose(
        np.asarray(actual)[np.asarray(mask)], np.asarray(reference)[np.asarray(mask)], atol=1e-4, rtol=1e-4
    )
    from openpi.training.mamba_weight_loader import is_old_expert

    assert not any(is_old_expert(path) for path in nnx.state(m).flat_state())


def test_hybrid_invalid_configuration_and_pytorch_rejection():
    from openpi.models.pi0_flash_mamba import HybridConfig

    with pytest.raises(ValueError, match="JAX"):
        HybridConfig().load_pytorch(None, None)
    from scripts import train

    base = ui.source_config(MODULE)
    hybrid = ui.apply_overrides(base, {**ui.config_values(base), "output_format": "pi05", "asset_id": "native_only"})
    with pytest.raises(ValueError, match="native"):
        train.main(hybrid)
    for values in (
        {"network_architecture": "unknown"},
        {"output_format": "unknown"},
        {"context_heads": 0},
        {"rtc_max_delay": 10},
    ):
        with pytest.raises(ValueError, match="Choose|positive|RTC"):
            HybridConfig(**values)


def test_mamba_flash_t3_four_view_update(tmp_path, monkeypatch):
    from test_flash_inputs import annotated

    base, _ = annotated(tmp_path)
    config = build_case(base, "mamba", "flash", "delta", timestamp=True, beta=0.5)
    fullft_check(config, monkeypatch, tmp_path, reference=False)
