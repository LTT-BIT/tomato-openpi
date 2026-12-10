"""Load an immutable, prepared demo + DAgger BC mixture; never scan growing pools."""

from dataclasses import replace
import json
import os
from pathlib import Path

from openpi.models.pi0_config import Pi0Config
from openpi.subtasks.rgb100 import IMAGE_KEYS
from openpi.training import config as cfg
from openpi.training import sampling
from openpi.training.dagger_bc import CAMERAS
from openpi.training.dagger_bc import VERSION
from openpi.training.dagger_bc import BcDataConfig
from openpi.training.dagger_bc import BcView
from openpi.training.dagger_bc import digest
from openpi.training.dagger_bc import inventory
from training_configs import common
from training_configs.experiments.tomato_sharpa.baseline.tomato_fr3_sharpa_fullft_v1 import build_config as baseline


def build_config(manifest=None, expected_sha256=None):
    path = Path(manifest or os.environ["PI05_SHARPA_BC_MANIFEST"]).expanduser().resolve(strict=True)
    sha = digest(path)
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError("BC mixture manifest changed; create a new experiment")
    record = json.loads(path.read_text())
    if record.get("schema") != VERSION or record.get("ready") is not True:
        raise ValueError("Expected a prepared Sharpa demo/DAgger BC mixture manifest")
    if record.get("action_hz", 30) != 30:
        raise ValueError("Sharpa BC training requires 30Hz")
    specs = tuple(
        cfg.LeRobotDatasetSpec(repo_id=row["repo_id"], root=row["root"], weight=1.0) for row in record["sources"]
    )
    for row in record["sources"]:
        if inventory(Path(row["root"]), videos=True) != row["files"]:
            raise ValueError("Frozen BC source files changed")
    views = record["video_views"]
    if type(views) is not int or views not in (3, 4):
        raise ValueError("BC inputs require three or four RGB views")
    config = baseline()
    model = Pi0Config(
        pi05=True, action_dim=58, action_horizon=record["horizon"], max_token_len=256, image_keys=IMAGE_KEYS[:views]
    )
    data = BcDataConfig(
        repo_id=record["repo_id"],
        assets=cfg.AssetsConfig(str(common.repository_root() / "assets"), record["asset_id"]),
        base_config=BcView(
            prompt_from_task=True,
            source_roles=tuple(row["role"] for row in record["sources"]),
            video_views=views,
            delta_arms=True,
        ),
        extra_delta_transform=True,
        action_hz=30,
        video_backend="pyav",
        lerobot_datasets=specs,
        expected_demo_episodes=record["expected_demo_episodes"],
        manifest_sha256=sha,
    )
    return replace(
        config,
        name="pi05_sharpa_demo_dagger_bc_delta_v1",
        exp_name=record["experiment"],
        checkpoint_base_dir=str(common.sharpa_checkpoint_root()),
        model=model,
        freeze_filter=model.get_freeze_filter(),
        data=data,
        batch_size=record["batch_size"],
        fsdp_devices=8,
        num_train_steps=record["num_train_steps"],
        save_interval=5000,
        keep_period=5000,
        sampling_mode="stratified_batch_shuffle",
        sampling_groups=tuple(
            sampling.SamplingGroup(
                name=row["name"],
                episodes=tuple(row["episodes"]),
                weight=row["weight"],
                loss_weight=row.get("loss_weight", 1.0),
            )
            for row in record["groups"]
        ),
        policy_metadata={
            **config.policy_metadata,
            "dataset_repo_id": record["repo_id"],
            "dataset_version": record["version"],
            "dataset_root": specs[0].root,
            "source_datasets": [spec.root for spec in specs],
            "camera_keys": list(CAMERAS[:views]),
            "raw_state_dims": [58, 116],
            "training_action_semantics": "delta_arm_joint_target_absolute_hand",
            "bc_manifest": str(path),
            "bc_manifest_sha256": sha,
            "supervision": VERSION,
            "prompt_example": record["prompt_example"],
            "prompt_source": "reviewed demo coarse; BC exported effective task_index with correction provenance",
            "bc_sources": record["source_summary"],
            "training_episodes": sum(source["episodes"] for source in record["source_summary"]),
            "training_frames": sum(source["eligible_starts"] for source in record["source_summary"]),
        },
    )
