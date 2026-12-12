"""Default RECAP v3 policy configuration. Import/build never starts training."""

from dataclasses import replace
import json
import os
from pathlib import Path
from openpi.training.recap import digest

AUTO_START = False
CONFIG_PATH = Path(__file__).with_name("b32_s20000.json")


def build_config(*, devices=8):
    if devices not in (1, 2, 4, 8):
        raise ValueError("Global batch32 requires a supported device divisor")
    ref = json.loads(CONFIG_PATH.read_text())
    root = Path(os.environ.get("PI05_RECAP_EXPERIENCE", ref["conditions"]))
    if digest(root / "frames.parquet") != ref["conditions_frames_sha256"]:
        raise ValueError("conditions-v3 frames hash differs")
    if digest(root / "manifest.json") != ref["conditions_manifest_sha256"]:
        raise ValueError("Published conditions-v3 manifest hash differs")
    os.environ["PI05_RECAP_EXPERIENCE"] = str(root)
    from training_configs.experiments.tomato_sharpa.recap.policy_v2 import build_config as base

    c = base()
    return replace(
        c,
        name="pi05_franka_sharpa_recap_v3_lora",
        exp_name=os.environ.get("PI05_RECAP_EXPERIMENT", ref["experiment"]),
        checkpoint_base_dir="/home/mengxiang/workspace/code/tomato-openpi-sharpa/checkpoints",
        fsdp_devices=devices,
        num_workers=ref["num_workers"],
        save_interval=2500,
        keep_period=2500,
        save_before_step=1,
        save_steps_before=(),
        save_interval_after=2500,
        policy_metadata={
            **c.policy_metadata,
            "recap_version": "v3",
            "conditions_version": "conditions-v3",
            "value_objective": "discounted-MC-Huber",
            "gamma": 1 - 1 / 300,
            "auto_start": False,
            "source_code_commit": "4bf2ff943dfefb26384e2c68d1f9fc3698d2fa65",
            "conditions_frames_sha256": ref["conditions_frames_sha256"],
            "feature_sha256": ref["feature_sha256"],
            "norm_sha256": ref["norm_sha256"],
            "feature_extraction": ref["feature_extraction"],
        },
    )
