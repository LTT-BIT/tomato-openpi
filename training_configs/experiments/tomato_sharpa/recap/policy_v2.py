"""Opt-in MC-Value RECAP v2 actor. Configuration does not launch training."""

from dataclasses import replace
import os
from pathlib import Path

import flax.nnx as nnx

from openpi.shared import nnx_utils
from openpi.training import config as cfg
from openpi.training.recap import digest
from openpi.training.recap_experience_policy import ExperienceDataConfig
from openpi.training.recap_experience_policy import StrictFullftLoRALoader
from openpi.training.recap_experience_policy import checkpoint_config
from openpi.training.recap_experience_policy import load_experience


def build_config():
    root = Path(os.environ["PI05_RECAP_EXPERIENCE"])
    meta, _ = load_experience(root, require_conditions=True)
    plan = meta["config"]
    if not plan["policy"].get("freeze_base_parameters", True):
        raise ValueError("V2 trains LoRA adapters only; base parameters must remain frozen")
    base = checkpoint_config(plan, lora=True)
    return replace(
        base,
        name="pi05_franka_sharpa_recap_v2_lora",
        exp_name=os.environ.get("PI05_RECAP_EXPERIMENT", "recap_v2_mc_lora_not_started"),
        data=ExperienceDataConfig(
            repo_id="franka_sharpa/recap-v2",
            base_config=cfg.DataConfig(prompt_from_task=True),
            lerobot_datasets=tuple(
                cfg.LeRobotDatasetSpec(repo_id=f"recap/source{i}", root=r)
                for i, r in enumerate(dict.fromkeys(e["root"] for e in meta["episodes"]))
            ),
            extra_delta_transform=True,
            action_hz=30,
            experience_root=str(root),
            manifest_sha256=digest(root / "manifest.json"),
        ),
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lora.*")),
        weight_loader=StrictFullftLoRALoader(str(Path(plan["checkpoint"]) / "params"), meta["backbone_sha256"]),
        batch_size=plan["policy"]["batch_size"],
        fsdp_devices=plan["policy"]["fsdp_devices"],
        num_train_steps=plan["policy"]["num_train_steps"],
        num_workers=0,
        sampling_mode="epoch_shuffle",
        sampling_groups=(),
        policy_metadata={
            "dataset_repo_id": "franka_sharpa/recap-v2",
            "physical_action_dim": 58,
            "model_action_dim": 58,
            "training_episodes": 349,
            "training_frames": 1236503,
            "source_checkpoint_config": plan["checkpoint_config_module"],
            "training_action_semantics": "delta_arm_joint_target_absolute_hand",
            "recap_version": "v2",
            "experience_manifest_sha256": digest(root / "manifest.json"),
            "inference_condition": 1,
            "prompt_template": plan["prompt_template"],
            "cfg_enabled": False,
            "execute_steps": 15,
            "action_horizon": 50,
            "value_head_outputs": 1,
            "trainable_parameters": "VLM and action-expert LoRA adapters only",
        },
    )
