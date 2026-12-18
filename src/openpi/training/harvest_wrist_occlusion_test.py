"""Unit and contract tests for Experiment 1 `HarvestWristOcclusion`."""

from __future__ import annotations

import dataclasses
import pickle

import numpy as np

from openpi import transforms
from openpi.subtasks.tomato_in_hand import ACTION_PROMPTS
from openpi.training import config as cfg
from openpi.training import data_loader
from openpi.training import reproducibility
from openpi.training.harvest_wrist_occlusion import HarvestWristOcclusion
from openpi.training.harvest_wrist_occlusion import bimanual_palm_distance_m
from openpi.training.harvest_wrist_occlusion import is_letterbox_fallback
from openpi.training.harvest_wrist_occlusion import reset_worker_rngs
from openpi.training.harvest_wrist_occlusion import tomato_red_ratio


def _make_solid(rgb: tuple[int, int, int], h: int = 224, w: int = 224) -> np.ndarray:
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:, :] = rgb
    return arr


def _make_sample(
    prompt: str,
    *,
    roi_red_fraction: float = 0.03,
    left_red_fraction: float = 0.02,
    letterbox_roi: bool = False,
    roi_valid: bool = True,
) -> dict:
    # Base gray-blue non-red backgrounds with a slight checkerboard so blur is measurable.
    yy, xx = np.indices((224, 224))
    checker = (((yy // 4 + xx // 4) % 2) * 80 + 70).astype(np.uint8)
    base = np.stack([checker, checker, np.clip(checker + 40, 0, 255).astype(np.uint8)], axis=-1)
    right = base.copy()
    # Add bright red region in right wrist so we can detect full vs partial occlusion easily.
    right[80:160, 80:160] = (230, 20, 20)
    left = base.copy()
    if left_red_fraction > 0:
        n_pix = round(left_red_fraction * 224 * 224)
        left.reshape(-1, 3)[:n_pix] = (230, 20, 20)

    roi = _make_solid((60, 100, 140))
    if roi_red_fraction > 0:
        n_pix = round(roi_red_fraction * 224 * 224)
        # Put tomato red in middle rows (never top/bottom border)
        flat = roi[20:204].reshape(-1, 3)
        flat[: min(n_pix, len(flat))] = (230, 20, 20)
    if letterbox_roi:
        roi[:16] = 0
        roi[-16:] = 0

    return {
        "prompt": prompt,
        "image": {
            "base_0_rgb": base.copy(),
            "left_wrist_0_rgb": left,
            "right_wrist_0_rgb": right,
            "interaction_0_rgb": roi,
        },
        "image_mask": {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
            "right_wrist_0_rgb": np.True_,
            "interaction_0_rgb": np.bool_(roi_valid),
        },
    }


def test_non_harvest_stages_untouched():
    reset_worker_rngs()
    aug = HarvestWristOcclusion(seed=123, right_full_prob=1.0, right_partial_prob=0.0, left_blur_prob=1.0, left_cutout_prob=0.0)
    for stage in ("pickup", "adjust", "return"):
        sample = _make_sample(ACTION_PROMPTS[stage], roi_red_fraction=0.05)
        for _ in range(50):
            out = aug(sample)
            for k in sample["image"]:
                assert np.array_equal(out["image"][k], sample["image"][k])
            for k in sample["image_mask"]:
                assert bool(out["image_mask"][k]) == bool(sample["image_mask"][k])


def test_empty_stem_skipped_even_when_left_wrist_has_red_buttons():
    """Empty stem (4th ROI red=0.10%) must skip right-wrist occlusion even if cam2 sees red buttons/basket."""
    reset_worker_rngs()
    aug = HarvestWristOcclusion(
        seed=7,
        right_full_prob=1.0,
        right_partial_prob=0.0,
        left_blur_prob=0.0,
        left_cutout_prob=0.0,
    )
    sample = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.0010, left_red_fraction=0.12)
    assert tomato_red_ratio(sample["image"]["interaction_0_rgb"]) < 0.0020
    assert tomato_red_ratio(sample["image"]["left_wrist_0_rgb"]) > 0.10
    for _ in range(50):
        out = aug(sample)
        assert np.array_equal(out["image"]["right_wrist_0_rgb"], sample["image"]["right_wrist_0_rgb"])


def test_letterbox_fallback_and_invalid_roi_skipped():
    reset_worker_rngs()
    aug = HarvestWristOcclusion(
        seed=9,
        right_full_prob=1.0,
        right_partial_prob=0.0,
        left_blur_prob=0.0,
        left_cutout_prob=0.0,
    )
    fb_sample = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.05, letterbox_roi=True)
    assert is_letterbox_fallback(fb_sample["image"]["interaction_0_rgb"])
    out_fb = aug(fb_sample)
    assert np.array_equal(out_fb["image"]["right_wrist_0_rgb"], fb_sample["image"]["right_wrist_0_rgb"])

    inv_sample = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.05, roi_valid=False)
    out_inv = aug(inv_sample)
    assert np.array_equal(out_inv["image"]["right_wrist_0_rgb"], inv_sample["image"]["right_wrist_0_rgb"])


def test_single_tomato_passes_gate_and_keeps_image_mask_true():
    """Single remaining tomato (0.30% red >= 0.20%) passes gate; image_mask stays True; head & 4th ROI untouched."""
    reset_worker_rngs()
    aug = HarvestWristOcclusion(
        seed=11,
        right_full_prob=0.5,
        right_partial_prob=0.5,
        left_blur_prob=0.5,
        left_cutout_prob=0.5,
    )
    sample = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.0030)
    assert 0.0020 <= tomato_red_ratio(sample["image"]["interaction_0_rgb"]) < 0.0050

    for _ in range(100):
        out = aug(sample)
        assert not np.array_equal(out["image"]["right_wrist_0_rgb"], sample["image"]["right_wrist_0_rgb"])
        # Hard invariant: physical hand occlusion keeps camera mask True!
        assert bool(out["image_mask"]["right_wrist_0_rgb"]) is True
        assert np.array_equal(out["image"]["base_0_rgb"], sample["image"]["base_0_rgb"])
        assert np.array_equal(out["image"]["interaction_0_rgb"], sample["image"]["interaction_0_rgb"])


def test_empirical_probabilities_and_left_never_fully_dropped():
    reset_worker_rngs()
    aug = HarvestWristOcclusion(seed=42002)
    sample = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.03)
    n = 1500
    right_changed = 0
    right_full = 0
    left_changed = 0
    for _ in range(n):
        out = aug(sample)
        r_diff = np.any(out["image"]["right_wrist_0_rgb"] != sample["image"]["right_wrist_0_rgb"], axis=-1)
        frac_r = float(r_diff.mean())
        if frac_r > 0:
            right_changed += 1
            if frac_r > 0.85:
                right_full += 1
        l_diff = np.any(out["image"]["left_wrist_0_rgb"] != sample["image"]["left_wrist_0_rgb"], axis=-1)
        if l_diff.any():
            left_changed += 1
            # Left wrist never gets full-image dark replacement: mean intensity stays close to source
            mean_shift = abs(
                float(out["image"]["left_wrist_0_rgb"].mean()) - float(sample["image"]["left_wrist_0_rgb"].mean())
            )
            assert mean_shift < 30.0
        assert bool(out["image_mask"]["right_wrist_0_rgb"]) is True

    assert abs(right_changed / n - (aug.right_full_prob + aug.right_partial_prob)) < 0.04
    assert abs(right_full / n - aug.right_full_prob) < 0.04
    assert abs(left_changed / n - (aug.left_blur_prob + aug.left_cutout_prob)) < 0.04


def test_determinism_pickle_and_config_serialization():
    aug = HarvestWristOcclusion(seed=99)
    sample = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.03)
    reset_worker_rngs()
    out1 = aug(sample)
    reset_worker_rngs()
    out2 = aug(sample)
    for k in sample["image"]:
        assert np.array_equal(out1["image"][k], out2["image"][k])

    restored = pickle.loads(pickle.dumps(aug))
    assert restored == aug
    serialized = reproducibility.serialize_config(aug).decode("utf-8")
    assert "HarvestWristOcclusion" in serialized or "gate_red_min_ratio" in serialized


def test_transform_dataset_runs_train_image_transforms():
    """Verify data_loader.transform_dataset executes DataConfig.train_image_transforms before model_transforms."""
    reset_worker_rngs()
    sample = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.03)
    seen_prompt = []

    @dataclasses.dataclass(frozen=True)
    class _SpyTransform(transforms.DataTransformFn):
        def __call__(self, data: dict) -> dict:
            seen_prompt.append(data.get("prompt"))
            return data

    class _ListDS:
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return sample

    aug = HarvestWristOcclusion(seed=5, right_full_prob=1.0, right_partial_prob=0.0, left_blur_prob=0.0, left_cutout_prob=0.0)
    data_cfg = cfg.DataConfig(
        repo_id="fake",
        train_image_transforms=transforms.Group(inputs=[_SpyTransform(), aug]),
    )
    ds = data_loader.transform_dataset(_ListDS(), data_cfg, skip_norm_stats=True)
    out = ds[0]
    assert seen_prompt == [ACTION_PROMPTS["harvest"]]
    assert not np.array_equal(out["image"]["right_wrist_0_rgb"], sample["image"]["right_wrist_0_rgb"])
    assert bool(out["image_mask"]["right_wrist_0_rgb"]) is True


def test_exp1_209_from_scratch_config_validation_and_contract():
    """Experiment 1 (209-demo from-scratch) config passes validate_config & keeps crop adapter unchanged."""
    import hashlib
    import inspect

    from openpi.training import weight_loaders
    from scripts import run_training
    from training_configs.experiments.tomato_sharpa.subtasks import in_hand204_b_crop
    from training_configs.experiments.tomato_sharpa.subtasks import in_hand209_b_crop_wrist_occ

    base_cfg = in_hand204_b_crop.build_config()
    exp1_cfg = in_hand209_b_crop_wrist_occ.build_config()
    run_training.validate_config(exp1_cfg)

    # Same unmodified crop adapter class & vector transforms as in_hand204_b_crop
    assert type(exp1_cfg.data) is type(base_cfg.data)
    assert hashlib.sha256(inspect.getsource(type(exp1_cfg.data)).encode()).hexdigest() == hashlib.sha256(
        inspect.getsource(type(base_cfg.data)).encode()
    ).hexdigest()
    repack_b, vec_b = base_cfg.data.create_vector_transforms(base_cfg.model)
    repack_e, vec_e = exp1_cfg.data.create_vector_transforms(exp1_cfg.model)
    assert reproducibility.serialize_config(repack_e.inputs) == reproducibility.serialize_config(repack_b.inputs)
    assert reproducibility.serialize_config(vec_e.inputs) == reproducibility.serialize_config(vec_b.inputs)

    # From-scratch base pi0.5 training on 209 demos + HarvestWristOcclusion
    assert isinstance(exp1_cfg.weight_loader, weight_loaders.PartialCheckpointWeightLoader)
    assert exp1_cfg.policy_metadata["training_episodes"] == 209
    assert exp1_cfg.policy_metadata["training_frames"] == 610022
    assert exp1_cfg.num_train_steps == 20_000
    assert exp1_cfg.save_interval_after == 5_000
    assert len(base_cfg.data.base_config.train_image_transforms.inputs) == 0
    assert len(exp1_cfg.data.base_config.train_image_transforms.inputs) == 1
    assert isinstance(exp1_cfg.data.base_config.train_image_transforms.inputs[0], HarvestWristOcclusion)


def test_gate1_attention_probe_and_counterfactual_on_dummy_pi05(tmp_path):
    """End-to-end CPU check of Gate-1 attention probe, counterfactual drift & overlay export on dummy Pi05."""
    import jax

    from openpi.models import pi0_config
    from openpi.subtasks.rgb100 import IMAGE_KEYS
    from scripts import eval_four_view_attention as gate1

    model_cfg = pi0_config.Pi0Config(
        pi05=True,
        dtype="float32",
        action_dim=58,
        action_horizon=8,
        max_token_len=32,
        discrete_state_input=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        image_keys=IMAGE_KEYS,
    )
    model = model_cfg.create(jax.random.key(0))
    model.eval()
    obs = model_cfg.fake_obs(batch_size=2)
    gt = np.zeros((2, 8, 58), dtype=np.float32)

    attn = gate1.extract_action_vision_attention(model, obs, timesteps=(0.5,), seed=0)
    assert attn["view_share"].shape == (2, 4)
    assert attn["patch_heatmaps"].shape == (2, 4, 16, 16)
    np.testing.assert_allclose(attn["view_share"].sum(axis=-1), np.ones(2), atol=1e-5)
    assert np.all(attn["view_share"] >= 0.0)

    cf = gate1.compute_counterfactual_metrics(model, obs, gt_actions=gt, num_steps=2, seed=0)
    assert np.isfinite(cf["right_occ_drift_l1"])
    assert cf["right_occ_drift_l1"] >= 0.0
    assert np.isfinite(cf["roi_occ_drift_l1"])
    assert cf["roi_occ_drift_l1"] >= 0.0
    assert np.isfinite(cf["clean_gt_l1"])

    # Verify overlay rendering works end-to-end
    dummy_imgs = [{k: np.full((224, 224, 3), 120, dtype=np.uint8) for k in IMAGE_KEYS} for _ in range(2)]
    out_png = tmp_path / "gate1_overlay.png"
    gate1.render_attention_overlay_sheet(dummy_imgs, attn, attn, ["f0", "f1"], out_png)
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000


def test_3d_bimanual_proximity_gate_blocks_approach_and_allows_close_in():
    """Verify FR3 FK + calibrated T_L0_R0 3D distance gate protects approach and allows close-in."""
    reset_worker_rngs()
    # Real close-in grasp joint angles (A/ep006:f332) vs real basket/approach joint angles (A/ep036:f910)
    q_right_hold = np.array([-0.15, 0.72, 0.95, -2.05, 2.65, 3.65, 2.15], dtype=np.float32)
    q_left_close = np.array([0.15, 0.90, -0.94, -2.09, -2.81, 3.64, -2.17], dtype=np.float32)
    q_left_far = np.array([0.06, 0.83, -1.05, -1.65, -1.72, 3.32, -1.60], dtype=np.float32)

    state_close = np.zeros(58, dtype=np.float32)
    state_close[0:7] = q_left_close
    state_close[29:36] = q_right_hold

    state_far = np.zeros(58, dtype=np.float32)
    state_far[0:7] = q_left_far
    state_far[29:36] = q_right_hold

    d_close = bimanual_palm_distance_m(state_close)
    d_far = bimanual_palm_distance_m(state_far)
    assert d_close is not None
    assert d_far is not None
    assert d_close < d_far - 0.15

    # Threshold right between close and far
    thr = 0.5 * (d_close + d_far)
    aug = HarvestWristOcclusion(
        seed=55,
        max_hand_distance_m=thr,
        right_full_prob=1.0,
        right_partial_prob=0.0,
        left_blur_prob=0.0,
        left_cutout_prob=0.0,
    )

    sample_close = {**_make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.05), "state": state_close}
    out_close = aug(sample_close)
    assert not np.array_equal(out_close["image"]["right_wrist_0_rgb"], sample_close["image"]["right_wrist_0_rgb"])
    assert bool(out_close["image_mask"]["right_wrist_0_rgb"]) is True

    sample_far = {**_make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.05), "state": state_far}
    out_far = aug(sample_far)
    assert np.array_equal(out_far["image"]["right_wrist_0_rgb"], sample_far["image"]["right_wrist_0_rgb"])

    # Missing state fails closed (never occludes right wrist)
    sample_no_state = _make_sample(ACTION_PROMPTS["harvest"], roi_red_fraction=0.05)
    out_no_state = aug(sample_no_state)
    assert np.array_equal(out_no_state["image"]["right_wrist_0_rgb"], sample_no_state["image"]["right_wrist_0_rgb"])

