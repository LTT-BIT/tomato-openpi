"""FLASH H6_12 FullFT. Select LeRobot sources in the UI or set FLASH_DATASET_ROOT."""

from dataclasses import fields
from dataclasses import replace
import os

from openpi.models.pi0_flash import Pi0FlashConfig
from openpi.training.config import LeRobotDatasetSpec
from openpi.training.flash_inputs import FlashInputView
from openpi.training.flash_native import bind_stats
from training_configs.embodiments.fr3_sharpa_multimodal import FR3_SHARPA_MULTIMODAL
from training_configs.experiments.tomato_sharpa.baseline.dataset import build_dataset
from training_configs.recipes.pi05_fullft_v1 import build_config as build_recipe


def build_config():
    root = os.environ.get(
        "FLASH_DATASET_ROOT", "/mnt/data/train_platform/datasets/tomato_sharpa/normal/__select_dataset__"
    )
    dataset = replace(
        build_dataset(),
        root=root,
        sources=(root,),
        version="flash_selected_30hz_v2",
        repo_id="fr3_sharpa/flash_selected",
        asset_id="flash_h6_12_absolute_v2",
    )
    base = build_recipe(
        name="pi05_sharpa_flash_h6_12_fullft_v2",
        exp_name="sharpa_flash_h6_12_fullft",
        embodiment=FR3_SHARPA_MULTIMODAL,
        dataset=dataset,
    )
    model = Pi0FlashConfig(
        **{f.name: getattr(base.model, f.name) for f in fields(base.model)},
        freeze_vlm=False,
        flash_representation="H6_12",
        flash_loss_reduction="group_balanced",
    )
    view = base.data.base_config
    data = replace(
        base.data,
        video_backend="pyav",
        base_config=FlashInputView(
            **{f.name: getattr(view, f.name) for f in fields(view)}, global_prompt=dataset.prompt_example
        ),
        lerobot_datasets=(LeRobotDatasetSpec(root=root, repo_id=dataset.repo_id),),
    )
    return bind_stats(
        replace(
            base,
            model=model,
            data=data,
            freeze_filter=model.get_freeze_filter(),
            batch_size=512,
            num_train_steps=8000,
            fsdp_devices=8,
            save_interval=2000,
            keep_period=2000,
            weight_loader=replace(
                base.weight_loader, params_path="/mnt/data/train_platform/weights/pi05/pi05_base/params"
            ),
            policy_metadata={
                **base.policy_metadata,
                "algorithm": "flash",
                "data_policy": "all_sources",
                "prompt_mode": "stage",
                "prompt_source": "annotations/subtasks/coarse or meta/tasks.jsonl",
                "K": model.poly_degree,
                "flash_layout": model.layout.contract(),
                "stride": 1,
                "training_action_semantics": "absolute",
                "vlm_frozen": False,
            },
        )
    )
