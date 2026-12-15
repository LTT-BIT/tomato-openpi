"""Experiment 1 (209-demo from-scratch full FT): harvest-stage gated wrist occlusion.

Trains from base pi0.5 (`PartialCheckpointWeightLoader`) on the full 209-episode
non-return five-phase four-view bundle (`full-block-more/subtask-roi`, 610,022 frames),
using the identical model/optimizer/LR recipe as `in_hand204_b_crop` plus train-only
`HarvestWristOcclusion` on `DataConfig.train_image_transforms` so the policy never
develops right-wrist attention monopoly from step 0.
"""

from dataclasses import fields
from dataclasses import replace
import json
import os
from pathlib import Path

from openpi import transforms
from openpi.subtasks import tomato_in_hand as contract
from openpi.subtasks.rgb100 import IMAGE_KEYS
from openpi.subtasks.rgb100 import digest
from openpi.training.config import ScheduledTrainConfig
from openpi.training.harvest_wrist_occlusion import HarvestWristOcclusion
from training_configs import common
from training_configs.embodiments.fr3_sharpa_crop import FR3_SHARPA_CROP
from training_configs.recipes.pi05_fullft_v1 import build_config as recipe

VERSION = "tomato_in_hand209_rgb_crop_v3_r1"
REPO_ID = "fr3_sharpa/" + VERSION
ASSET_ID = VERSION + "_delta_30hz"
EPISODES = 209
FRAMES = 610022
DEFAULT_BUNDLE = "/mnt/data/users/mengxiang/workspace/training_data/sharpa/full-block-more/in_hand209_four_view_v3_r1"
DEFAULT_CACHE = "/mnt/data/users/mengxiang/workspace/training_data/sharpa/full-block-more/in_hand209_rgb224_cache_v3_r1"


def verify_bundle(root: Path, dataset_root: Path) -> tuple[str, str]:
    manifest = json.loads((root / "bundle.json").read_text())
    info = json.loads((dataset_root / "meta/info.json").read_text())
    contract.validate_info(info)
    tasks = [json.loads(line)["task"] for line in (dataset_root / "meta/tasks.jsonl").read_text().splitlines() if line]
    if (
        manifest.get("version") != VERSION
        or manifest.get("profile") != contract.PROFILE
        or manifest.get("input_preparation_complete") is not True
        or manifest.get("physical_columns_equal") is not True
        or manifest.get("raw_sources_unchanged") is not True
        or manifest.get("episodes") != EPISODES
        or manifest.get("frames") != FRAMES
        or manifest.get("data_policy") != "all_sources"
        or tasks != list(contract.TASKS)
        or info["total_episodes"] != EPISODES
        or info["total_frames"] != FRAMES
        or info["features"].get("observation.interaction_available", {}).get("dtype") != "bool"
    ):
        raise ValueError("Frozen full209 v3 four-view B bundle required")
    for name in (
        "selection.json",
        "b_coarse/meta/info.json",
        "b_coarse/meta/episodes.jsonl",
        "b_coarse/meta/tasks.jsonl",
    ):
        if digest(root / name) != manifest["files"][name]:
            raise ValueError("Prepared metadata changed")
    return digest(root / "selection.json"), digest(root / "bundle.json")


def build_config():
    root = Path(os.environ.get("PI05_IN_HAND209_BUNDLE", DEFAULT_BUNDLE)).expanduser().resolve()
    dataset_root = root / "b_coarse"
    selection_sha, bundle_sha = verify_bundle(root, dataset_root) if root.exists() else (None, None)
    dataset = common.Dataset(
        version=VERSION,
        repo_id=REPO_ID,
        root=str(dataset_root),
        assets_dir=str(common.repository_root() / "assets"),
        asset_id=ASSET_ID,
        sources=(str(root / "bundle.json"), str(root / "selection.json")),
        prompt_example=contract.TASKS[1],
    )
    config = recipe(
        name="pi05_sharpa_in_hand209_b_crop_wrist_occ_fullft_delta_v3_r1",
        exp_name="tomato_in_hand209_b_crop_wrist_occ_delta_v3_r1_s42_b256_s20000_c5000",
        embodiment=FR3_SHARPA_CROP,
        dataset=dataset,
    )
    palm_patch_dir = os.environ.get("PI05_EXP1_PALM_PATCH_DIR") or None
    aug = HarvestWristOcclusion(
        seed=config.augmentation_seed if config.augmentation_seed is not None else 42002,
        palm_patch_dir=palm_patch_dir,
    )
    data_cfg = replace(
        config.data,
        extra_delta_transform=True,
        interaction_mask_key="observation.interaction_available",
        base_config=replace(
            config.data.base_config,
            train_image_transforms=transforms.Group(inputs=[aug]),
        ),
    )
    config = replace(
        config,
        model=replace(config.model, image_keys=IMAGE_KEYS, max_token_len=256),
        data=data_cfg,
        batch_size=256,
        num_train_steps=20_000,
        fsdp_devices=8,
        save_interval=5_000,
        keep_period=5_000,
        policy_metadata={
            **config.policy_metadata,
            "experiment_variant": "exp1_harvest_wrist_occlusion_demo209_from_scratch",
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
            "training_episodes": EPISODES,
            "training_frames": FRAMES,
            "action_prompts": dict(contract.ACTION_PROMPTS),
            "rgb_frame_cache": DEFAULT_CACHE,
            "memory_to_pi05": False,
            "agent_enabled": False,
            "gpu_memory_preflight_required": True,
            "harvest_wrist_occlusion": {
                "gate_view": aug.interaction_key,
                "gate_red_min_ratio": aug.gate_red_min_ratio,
                "right_full_prob": aug.right_full_prob,
                "right_partial_prob": aug.right_partial_prob,
                "left_blur_prob": aug.left_blur_prob,
                "left_cutout_prob": aug.left_cutout_prob,
                "right_image_mask_kept_true": True,
                "palm_patch_dir": palm_patch_dir,
            },
        },
    )
    return ScheduledTrainConfig(
        **{f.name: getattr(config, f.name) for f in fields(config)},
        save_before_step=1,
        save_steps_before=(),
        save_interval_after=5_000,
    )
