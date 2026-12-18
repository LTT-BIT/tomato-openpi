"""Polynomial ablations on real JAX paths with a tiny VLM, without a GPU or pretrained weights."""

from dataclasses import replace
from itertools import product
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_flash_training import prepared as fixture
from test_flash_training import test_fullft_update_checkpoint_and_rejected_nonfinite as fullft_check
from test_hybrid_training import build_case

from openpi.models.pi0_flash import Pi0Flash
from openpi.models.pi0_flash import Pi0FlashConfig
from openpi.shared.flash_delta_t3 import ARMS
from openpi.shared.flash_polynomial import FlashPolynomial
from openpi.shared.flash_representation import HANDS
from openpi.shared.flash_representation import LEGACY_OPTIONS
from openpi.shared.flash_representation import FlashRepresentation
from openpi.training import flash_native as native
from openpi.training.flash_delta_t3_data import load
from scripts import training_ui_config as ui
from scripts.run_training import ui_semantic_contract
from scripts.train_flash import coefficient_training_contract
from scripts.train_flash import validate_resume_contract

MODULE = "training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_flash_fullft_v2"


@pytest.mark.parametrize(("name", "tokens", "size"), [("U6", 7, 406), ("H6_12", 13, 670), ("U12", 13, 754)])
def test_layout_fit_pack_and_reconstruct(name, tokens, size):
    p = FlashRepresentation(name)
    assert p.size == size
    assert p.valid.shape == (tokens, 58)
    np.testing.assert_array_equal(ARMS, np.r_[0:7, 29:36])
    np.testing.assert_array_equal(HANDS, np.r_[7:29, 36:58])
    history = jax.random.normal(jax.random.key(0), (2, 8, 58))
    target = jax.random.normal(jax.random.key(1), (2, 54, 58))
    src = p.fit_history(history)
    dst = jax.jit(p.fit_target)(target)
    assert src.shape == dst.shape == (2, tokens, 58)
    for x in (src, dst):
        np.testing.assert_array_equal(np.asarray(x)[:, ~p.valid], 0)
        packed = p.pack(x)
        np.testing.assert_array_equal(packed, np.asarray(x)[:, p.valid])
        np.testing.assert_array_equal(p.unpack(packed), x)
        modified = jnp.where(p.valid, x, jnp.nan)
        np.testing.assert_array_equal(p.reconstruct(modified), p.reconstruct(x))
        np.testing.assert_array_equal(p.velocity(modified), p.velocity(x))
    for group, k in [(ARMS, 12 if name == "U12" else 6), (HANDS, 6 if name == "U6" else 12)]:
        op = FlashPolynomial(degree=k)
        ref = op.fit_history(history[..., group]) if name == "H6_12" else op.fit_history(history)[..., group]
        np.testing.assert_array_equal(src[:, : k + 1, group], ref)
        np.testing.assert_allclose(dst[:, : k + 1, group], op.fit_target(target[..., group]), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(p.reconstruct(dst)[..., group], op.reconstruct(dst[:, : k + 1, group]), atol=1e-6)
        np.testing.assert_allclose(
            p.reconstruct(dst, extended=True)[:, [2, 52], :][..., group], target[:, [2, 52], :][..., group], atol=2e-5
        )
    if name == "U6":
        np.testing.assert_array_equal(p.fit_target(target), FlashPolynomial().fit_target(target))
        np.testing.assert_array_equal(p.reconstruct(src), FlashPolynomial().reconstruct(src))


@pytest.mark.parametrize("mode", ["valid_mean", "group_balanced"])
def test_balanced_losses_and_gradients(mode):
    p = FlashRepresentation("H6_12")
    assert (~p.valid).sum() == 84
    e = jnp.full((2, 13, 58), 3.0).at[:, :, ARMS].set(2.0)
    bad = jnp.where(p.valid, e, jnp.nan)
    total, arm, hand = p.losses(bad, mode, (0.25, 0.75))
    np.testing.assert_array_equal(arm, 4)
    np.testing.assert_array_equal(hand, 9)
    np.testing.assert_allclose(total, (4 * 98 + 9 * 572) / 670 if mode == "valid_mean" else 7.75)
    grad = jax.grad(lambda x: p.losses(x, mode, (0.25, 0.75))[0].sum())(bad)
    assert np.isfinite(grad).all()
    np.testing.assert_array_equal(np.asarray(grad)[:, ~p.valid], 0)
    np.testing.assert_array_equal(total, p.losses(e, mode, (0.25, 0.75))[0])


def test_training_interpolation_and_multistep_mask():
    p = FlashRepresentation("H6_12")
    seen = []

    def velocity(x, *_):
        seen.append(x)
        return jnp.where(p.valid, 1.0, 1e8)

    model = SimpleNamespace(
        polynomial=p,
        coefficient_velocity=velocity,
        normalize=lambda x: x,
        denormalize=lambda x: x,
        consistency_weight=0.2,
        history_noise_std=0.5,
        boundary_constraint=True,
        flash_loss_reduction="group_balanced",
        flash_loss_weights=(0.4, 0.6),
    )
    history = jnp.zeros((2, 8, 58))
    loss = Pi0Flash.loss_from_cache(
        model, jax.random.key(0), None, None, history=history, target_ext=jnp.zeros((2, 54, 58))
    )
    for label, long_name in [("fm", "flow_matching_loss"), ("consistency", "polynomial_consistency_loss")]:
        np.testing.assert_allclose(
            loss[long_name], 0.4 * loss["arm_" + label + "_loss"] + 0.6 * loss["hand_" + label + "_loss"]
        )
    np.testing.assert_array_equal(loss["loss"], loss["total_loss"])
    np.testing.assert_allclose(
        loss["total_loss"], loss["flow_matching_loss"] + 0.2 * loss["polynomial_consistency_loss"]
    )
    result = Pi0Flash.sample_from_cache(model, None, None, history=history, num_steps=4)
    assert len(seen) == 6
    for x in seen:
        np.testing.assert_array_equal(np.asarray(x)[:, ~p.valid], 0)
    np.testing.assert_array_equal(result, p.reconstruct(jnp.ones((2, 13, 58))))


def test_u6_legacy_noisy_loss():
    p = FlashRepresentation()
    key = jax.random.key(2)
    history = jax.random.normal(jax.random.key(3), (2, 8, 58))
    target = jax.random.normal(jax.random.key(4), (2, 54, 58))
    probe = SimpleNamespace(
        polynomial=p,
        coefficient_velocity=lambda x, t, *_: x * 0.1 + t[:, None, None],
        normalize=lambda x: x,
        consistency_weight=1.0,
        history_noise_std=0.5,
        boundary_constraint=True,
    )
    values = Pi0Flash.loss_from_cache(probe, key, None, None, history=history, target_ext=target)
    n, t = jax.random.split(key)
    src = FlashPolynomial().fit_history(history) + 0.5 * jax.random.normal(n, (2, 7, 58))
    dst = FlashPolynomial().fit_target(target)
    time = jax.random.uniform(t, (2, 1, 1))
    velocity = ((1 - time) * src + time * dst) * 0.1 + time
    expected = ((velocity - (dst - src)) ** 2).mean((1, 2)) + ((src + src * 0.1 - dst) ** 2).mean((1, 2))
    np.testing.assert_array_equal(values["loss"], expected)


def with_layout(base, name="H6_12"):
    return ui.apply_overrides(
        base,
        {
            **ui.config_values(base),
            "num_workers": 1,
            "asset_id": "layout_" + name,
            "flash_representation": name,
            "flash_loss_reduction": "group_balanced",
        },
    )


@pytest.mark.parametrize(
    ("network", "action", "timestamp", "beta"),
    product(("transformer", "mamba"), ("absolute", "delta"), (False, True), (0.0, 0.5)),
)
def test_h612_end_to_end(tmp_path, monkeypatch, network, action, timestamp, beta):
    base = with_layout(fixture.__wrapped__(tmp_path))
    config = build_case(base, network, "flash", action, timestamp=timestamp, beta=beta)
    assert native.preflight(config)["coefficient_layout"] == config.model.layout.contract()
    if hasattr(config.model, "t3_assets"):
        chol = load(config.model)["cholesky"]
        assert chol.shape == (670, 670)
        assert np.isfinite(chol).all()
        assert (np.diag(chol) > 0).all()
        if not beta:
            np.testing.assert_array_equal(chol, np.eye(670))
        else:
            np.linalg.cholesky(chol @ chol.T)
    fullft_check(config, monkeypatch, tmp_path, reference=False)


@pytest.mark.parametrize("name", ["H6_12", "U12"])
def test_assets_reusable_only_across_losses(tmp_path, name):
    cfg = build_case(
        with_layout(fixture.__wrapped__(tmp_path), name), "mamba", "flash", "delta", timestamp=True, beta=0.5
    )
    size = 670 if name == "H6_12" else 754
    assert load(cfg.model)["cholesky"].shape == (size, size)
    options = {**ui.config_values(cfg), "flash_arm_loss_weight": 0.3, "flash_hand_loss_weight": 0.7}
    changed = ui.apply_overrides(cfg, options)
    assert native.preflight(changed) == native.preflight(cfg)
    assert changed.model.t3_sha256 == cfg.model.t3_sha256
    assert changed.model.flash_arm_loss_weight == 0.3
    with pytest.raises(ValueError, match="resume"):
        validate_resume_contract(coefficient_training_contract(cfg.model), coefficient_training_contract(changed.model))
    for other in {"H6_12", "U6", "U12"} - {name}:
        with pytest.raises(ValueError, match="asset_id"):
            ui.apply_overrides(cfg, {**options, "flash_representation": other})
        wrong = replace(cfg.model, poly_degree=None, flash_representation=other)
        with pytest.raises(ValueError, match="layout"):
            native.preflight(replace(cfg, model=wrong))
        with pytest.raises(ValueError, match="digest"):
            load(wrong)
        with pytest.raises(ValueError, match="resume"):
            validate_resume_contract(coefficient_training_contract(cfg.model), coefficient_training_contract(wrong))


def test_legacy_v3_manifest_and_contract(tmp_path):
    cfg = build_case(fixture.__wrapped__(tmp_path), "transformer", "flash", "delta", timestamp=True, beta=0.5)
    from openpi.training.flash_delta_t3_data import sha

    path = native.asset_directory(cfg)
    manifest = json.loads((path / "flash_manifest.json").read_text())
    manifest["contract"].pop("coefficient_layout")
    manifest["contract"]["version"] = 3
    manifest.pop("sha256")
    manifest["sha256"] = native.digest(manifest)
    (path / "flash_manifest.json").write_text(json.dumps(manifest))
    seal = json.loads((path / "flash_seal.json").read_text())
    seal["manifest_sha256"] = manifest["sha256"]
    (path / "flash_seal.json").write_text(json.dumps(seal))
    meta = json.loads((path / "flash_t3.json").read_text())
    meta.pop("coefficient_layout")
    meta["seal_sha256"] = sha(path / "flash_seal.json")
    (path / "flash_t3.json").write_text(json.dumps(meta))
    old_values = {k: v for k, v in ui.config_values(cfg).items() if k not in LEGACY_OPTIONS}
    restored = ui.apply_overrides(cfg, old_values)
    assert restored.model.flash_options() == LEGACY_OPTIONS
    report = native.preflight(restored)
    assert "coefficient_layout" not in report
    assert not set(ui_semantic_contract(restored)["model"]["fields"]).intersection(LEGACY_OPTIONS)
    old = {"dataset": report, "model": str(cfg.model)}
    assert "flash_representation" not in old["model"]
    validate_resume_contract(old, {**old, **coefficient_training_contract(cfg.model)})
    with pytest.raises(ValueError, match="resume"):
        validate_resume_contract(
            old, {**old, **coefficient_training_contract(replace(cfg.model, flash_loss_reduction="group_balanced"))}
        )
    with pytest.raises(ValueError, match="Legacy"):
        native.preflight(replace(cfg, model=replace(cfg.model, poly_degree=None, flash_representation="H6_12")))


@pytest.mark.parametrize(
    ("network", "output", "views", "prompt"),
    product(("transformer", "mamba"), ("flash", "pi05"), (3, 4), ("global", "stage")),
)
def test_new_template_and_snapshot(tmp_path, network, output, views, prompt):
    base = ui.source_config(MODULE)
    values = ui.defaults(MODULE)["values"]
    assert values["flash_representation"] == "H6_12"
    assert values["flash_loss_reduction"] == "group_balanced"
    values.update(
        network_architecture=network,
        output_format=output,
        video_views=views,
        prompt_mode=prompt,
        action_semantics="delta",
        flash_timestamp=True,
        flash_correlation_beta=0.5,
        assets_dir=str(tmp_path),
        dataset_root=str(tmp_path / "selected"),
        sources=["selected"],
        asset_id="paper",
        flash_arm_loss_weight=0.3,
        flash_hand_loss_weight=0.7,
    )
    config = ui.apply_overrides(base, values)
    assert config.model.flash_options() == (
        {k: values[k] for k in LEGACY_OPTIONS} if output == "flash" else LEGACY_OPTIONS
    )
    assert len(config.model.image_keys) == views
    assert config.data.base_config.prompt_mode == prompt
    scope = {}
    exec(ui.personal_source(MODULE, "tester", values), scope)
    saved = scope["build_config"]()
    assert config.model == saved.model
    assert config.data == saved.data
    assert ui_semantic_contract(config) == ui_semantic_contract(saved)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("flash_representation", "U9"),
        ("flash_loss_reduction", "sum"),
        ("flash_hand_loss_weight", True),
        ("flash_arm_loss_weight", float("nan")),
        ("flash_hand_loss_weight", 0.6),
    ],
)
def test_invalid_options(key, value):
    with pytest.raises(ValueError, match="FLASH"):
        Pi0FlashConfig(**{key: value})
