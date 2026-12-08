"""Opt-in RECAP actor release; native JAX/FSDP trainer, no automatic launch."""

from dataclasses import replace
import json
import os
from pathlib import Path

from openpi.models.pi0_config import Pi0Config
from openpi.training import config as cfg
from openpi.training.recap import digest
from openpi.training.recap_policy import RecapCheckpointWeightLoader
from openpi.training.recap_policy import RecapPolicyData
from training_configs.experiments.tomato_sharpa.baseline.tomato_fr3_sharpa_fullft_v1 import build_config as baseline


def build_config():
    release_path = Path(os.environ["PI05_RECAP_POLICY_RELEASE"])
    release = json.loads(release_path.read_text())
    if release["schema"] != "recap-policy-release-v1":
        raise ValueError("Expected immutable RECAP policy release")
    if digest(release["model_spec"]) != release["model_spec_sha256"]:
        raise ValueError("RECAP model specification changed")
    spec = json.loads(Path(release["model_spec"]).read_text())
    options = {**spec["model"], "image_keys": tuple(spec["model"]["image_keys"])}
    model = Pi0Config(**options)
    norm = Path(release["norm_file"])
    if digest(norm) != release["norm_sha256"]:
        raise ValueError("RECAP release statistics changed")
    data = RecapPolicyData(
        repo_id="franka_sharpa/recap-v1",
        v1_root=release["v1_root"],
        condition_root=release["advantage_root"],
        norm_file=str(norm),
        assets=cfg.AssetsConfig(assets_dir=str(norm.parent.parent), asset_id=norm.parent.name),
        base_config=cfg.DataConfig(prompt_from_task=True),
        lerobot_datasets=(cfg.LeRobotDatasetSpec(repo_id="franka_sharpa/recap-v1", root=release["v1_root"]),),
        use_quantiles=spec["use_quantile_norm"],
        delta_arms=spec["delta_arms"],
        source_map_file=release.get("source_map_file", ""),
        condition_metadata_sha256=release["advantage_metadata_sha256"],
        norm_sha256=release["norm_sha256"],
    )
    return replace(
        baseline(),
        name="pi05_franka_sharpa_recap_v1",
        exp_name=release["experiment"],
        model=model,
        data=data,
        weight_loader=RecapCheckpointWeightLoader(release["params"], release["params_sha256"]),
        freeze_filter=model.get_freeze_filter(),
        batch_size=release["batch_size"],
        num_workers=0,
        fsdp_devices=release["fsdp_devices"],
        num_train_steps=release["num_train_steps"],
        sampling_mode="epoch_shuffle",
        sampling_groups=(),
        policy_metadata={
            "dataset_repo_id": "franka_sharpa/recap-v1",
            "physical_action_dim": 58,
            "model_action_dim": 58,
            "experiment_module": __name__,
            "recap_release_sha256": digest(release_path),
            "inference_improvement_condition": 1,
            "value_head_outputs": 1,
            "training_action_semantics": "delta_arm_joint_target_absolute_hand"
            if spec["delta_arms"]
            else "absolute_joint_position",
        },
    )
