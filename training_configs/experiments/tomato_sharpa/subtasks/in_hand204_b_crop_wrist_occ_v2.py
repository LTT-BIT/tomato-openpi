"""Experiment 1b: 3D proximity-gated mild right-wrist occlusion + left-wrist blur warm-start.

Fixes Experiment 1's over-occlusion (55% from step 0 -> -95.6% right-wrist causal reliance ->
3D Z-depth hover offset during approach on real robot) by:
  1. Warm-starting from `in_hand204 step 15000` (preserves full 3D stereo depth perception
     from `right_wrist` during approach; exact matching `norm_stats.json` & 204-demo bundle).
  2. Adding exact 3D bimanual palm-distance gating (`max_hand_distance_m=0.19`, computed via
     analytic FR3 FK + calibrated `T_L0_R0`): 100% of approach & basket-transit frames keep
     `right_wrist` completely unoccluded; occlusion only fires in the closest ~30% grasp window.
  3. Mild occlusion inside the close-in window (`right_full_prob=0.25`, `right_partial_prob=0.20`
     -> effective ~13.5% across all harvest frames vs 55% in Experiment 1), while retaining
     proven left-wrist motion blur (`0.28`) + small cutout (`0.12`).
"""

from dataclasses import fields
from dataclasses import replace
import os
from pathlib import Path

from openpi import transforms
from openpi.subtasks import tomato_in_hand as contract
from openpi.subtasks.rgb100 import IMAGE_KEYS
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders as _weight_loaders
from openpi.training.config import DataConfig
from openpi.training.config import ScheduledTrainConfig
from openpi.training.harvest_wrist_occlusion import HarvestWristOcclusion
from training_configs import common
from training_configs.embodiments.fr3_sharpa_crop import FR3_SHARPA_CROP
from training_configs.experiments.tomato_sharpa.subtasks.in_hand204_b_crop import verify_bundle
from training_configs.recipes.pi05_fullft_v1 import build_config as recipe

DEFAULT_WARMSTART_PARAMS = (
    "/mnt/data/users/mengxiang/workspace/code/tomato-openpi-sharpa/checkpoints/"
    "pi05_sharpa_in_hand204_b_crop_fullft_delta_v3_r1/"
    "mengxiang_tomato_in_hand204_b_crop_delta_v3_r1_s42_b256_s20000_c5000_1120_141024/15000/params"
)


def build_config():
    root = Path(os.environ.get("PI05_IN_HAND204_BUNDLE", contract.DEFAULT_BUNDLE)).expanduser().resolve()
    dataset_root = root / "b_coarse"
    selection_sha, bundle_sha = verify_bundle(root, dataset_root) if root.exists() else (None, None)
    warmstart_params = os.environ.get("PI05_IN_HAND204_WARMSTART_PARAMS", DEFAULT_WARMSTART_PARAMS)

    dataset = common.Dataset(
        version=contract.VERSION,
        repo_id=contract.REPO_ID,
        root=str(dataset_root),
        assets_dir=str(common.repository_root() / "assets"),
        asset_id=contract.ASSET_ID,
        sources=(str(root / "bundle.json"), str(root / "selection.json")),
        prompt_example=contract.TASKS[1],
    )
    config = recipe(
        name="pi05_sharpa_in_hand204_b_crop_wrist_occ_v2_warmft_delta_v3_r1",
        exp_name="tomato_in_hand204_b_crop_wrist_occ_v2_ws15k_s42_b256_s5000_c2500",
        embodiment=FR3_SHARPA_CROP,
        dataset=dataset,
    )
    augmentation = HarvestWristOcclusion(
        seed=config.augmentation_seed,
        target_prompts=(contract.ACTION_PROMPTS["harvest"],),
        gate_red_min_ratio=0.0020,
        max_hand_distance_m=0.19,
        right_full_prob=0.25,
        right_partial_prob=0.20,
        right_partial_area_range=(0.35, 0.60),
        left_blur_prob=0.28,
        left_cutout_prob=0.12,
        left_cutout_area_range=(0.06, 0.15),
    )
    base_data_cfg = config.data.base_config or DataConfig(prompt_from_task=True)
    base_data_cfg = replace(
        base_data_cfg,
        train_image_transforms=transforms.Group(inputs=[augmentation]),
    )
    config = replace(
        config,
        model=replace(config.model, image_keys=IMAGE_KEYS, max_token_len=256),
        data=replace(
            config.data,
            base_config=base_data_cfg,
            extra_delta_transform=True,
            interaction_mask_key="observation.interaction_available",
        ),
        weight_loader=_weight_loaders.CheckpointWeightLoader(params_path=warmstart_params),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200,
            peak_lr=1.0e-5,
            decay_steps=5000,
            decay_lr=2.5e-6,
        ),
        batch_size=256,
        num_train_steps=5000,
        fsdp_devices=8,
        save_interval=2500,
        keep_period=2500,
        policy_metadata={
            **config.policy_metadata,
            "subtask_variant": "in_hand_b_coarse",
            "prompt_profile": contract.PROFILE,
            "training_action_semantics": "delta_arm_joint_target_absolute_hand",
            "data_policy": "all_sources",
            "selection_sha256": selection_sha,
            "bundle_sha256": bundle_sha,
            "phases": list(contract.PHASES),
            "prompts": list(contract.TASKS),
            "max_token_len": 256,
            "visual_tokens": 1024,
            "offline_roi_uses_future_annotation": True,
            "independent_semantic_accuracy_measured": False,
            "training_episodes": contract.EPISODES,
            "training_frames": contract.FRAMES,
            "action_prompts": dict(contract.ACTION_PROMPTS),
            "rgb_frame_cache": contract.DEFAULT_CACHE,
            "warmstart_from": warmstart_params,
            "train_image_augmentation": "harvest_wrist_occlusion_v2_fk_3d_gated",
            "memory_to_pi05": False,
            "agent_enabled": False,
            "gpu_memory_preflight_required": True,
        },
    )
    return ScheduledTrainConfig(
        **{f.name: getattr(config, f.name) for f in fields(config)},
        save_before_step=1,
        save_steps_before=(),
        save_interval_after=2500,
    )
