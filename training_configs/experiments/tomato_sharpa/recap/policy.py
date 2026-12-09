"""Opt-in RECAP actor release; native JAX/FSDP trainer, no automatic launch."""

from dataclasses import replace
import json
import os
from pathlib import Path

from openpi.models.pi0_config import Pi0Config
from openpi.training import config as cfg
from openpi.training import optimizer as optim
from openpi.training.local_recap import LocalRecapDataConfig
from openpi.training.recap import digest
from openpi.training.recap_dataset import DEFAULT_ROOT
from openpi.training.recap_policy import RecapCheckpointWeightLoader
from training_configs.experiments.tomato_sharpa.baseline.tomato_fr3_sharpa_fullft_v1 import build_config as baseline


def build_config():
    release_path = Path(os.environ["PI05_RECAP_POLICY_RELEASE"])
    release = json.loads(release_path.read_text())
    if release.get("status", "ready") != "ready":
        raise ValueError("Policy release is awaiting accepted Value/Advantage and capacity checks")
    if not release.get("advantage_root") or not release.get("advantage_metadata_sha256"):
        raise ValueError("Formal policy requires accepted Advantage before model loading")
    if release["schema"] != "recap-policy-release-v1":
        raise ValueError("Expected immutable RECAP policy release")
    if (
        "training_plan_sha256" in release
        and digest(Path(__file__).with_name("formal_2s.json")) != release["training_plan_sha256"]
    ):
        raise ValueError("Formal training plan identity changed")
    if "training_plan_sha256" in release:
        plan = json.loads(Path(__file__).with_name("formal_2s.json").read_text())
        if plan["value_target_review"]["status"] == "blocked":
            raise ValueError("Formal policy is blocked by Return target coverage review")
    if digest(release["model_spec"]) != release["model_spec_sha256"]:
        raise ValueError("RECAP model specification changed")
    spec = json.loads(Path(release["model_spec"]).read_text())
    options = {**spec["model"], "image_keys": tuple(spec["model"]["image_keys"])}
    model = Pi0Config(**options)
    if not model.pi05 or model.action_dim != 58 or model.rtc_max_delay:
        raise ValueError("Formal RECAP requires canonical58 Pi0.5 with RTC0")
    base = baseline()
    norm = Path(release["norm_file"])
    if digest(norm) != release["norm_sha256"]:
        raise ValueError("RECAP release statistics changed")
    data = LocalRecapDataConfig(
        repo_id="franka_sharpa/recap-v1",
        advantage_root=release["advantage_root"],
        norm_file=str(norm),
        assets=cfg.AssetsConfig(assets_dir=str(norm.parent.parent), asset_id=norm.parent.name),
        base_config=cfg.DataConfig(prompt_from_task=True, use_quantile_norm=spec["use_quantile_norm"]),
        lerobot_datasets=(
            cfg.LeRobotDatasetSpec(repo_id="franka_sharpa/recap-v1", root=release.get("dataset_root", DEFAULT_ROOT)),
        ),
        extra_delta_transform=spec["delta_arms"],
        use_quantiles=spec["use_quantile_norm"],
        action_hz=30,
        advantage_metadata_sha256=release["advantage_metadata_sha256"],
        norm_sha256=release["norm_sha256"],
    )
    return replace(
        base,
        name="pi05_franka_sharpa_recap_v1",
        exp_name=release["experiment"],
        model=model,
        data=data,
        weight_loader=RecapCheckpointWeightLoader(release["params"], release["params_sha256"]),
        freeze_filter=model.get_freeze_filter(),
        lr_schedule=optim.CosineDecaySchedule(**release["lr_schedule"])
        if "lr_schedule" in release
        else base.lr_schedule,
        optimizer=optim.AdamW(**release["optimizer"]) if "optimizer" in release else base.optimizer,
        save_interval=release.get("save_interval", base.save_interval),
        keep_period=release.get("keep_period", base.keep_period),
        log_interval=release.get("log_interval", base.log_interval),
        batch_size=release["batch_size"],
        num_workers=0,
        fsdp_devices=release["fsdp_devices"],
        num_train_steps=release["num_train_steps"],
        seed=release.get("seed", base.seed),
        model_seed=release.get("model_seed", base.model_seed),
        data_seed=release.get("data_seed", base.data_seed),
        augmentation_seed=release.get("augmentation_seed", base.augmentation_seed),
        checkpoint_base_dir=release.get("checkpoint_base_dir", base.checkpoint_base_dir),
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
