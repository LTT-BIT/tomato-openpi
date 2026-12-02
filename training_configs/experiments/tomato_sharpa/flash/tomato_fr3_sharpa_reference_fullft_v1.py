"""Native pi05 reference using exactly the FLASH training and monitoring windows; independent asset identity."""

from dataclasses import fields
from dataclasses import replace

from openpi.models.pi0_config import Pi0Config
from openpi.training.flash_native import bind_stats
from training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_flash_fullft_v1 import (
    build_config as flash_config,
)


def build_config():
    config = flash_config()
    model = Pi0Config(**{f.name: getattr(config.model, f.name) for f in fields(Pi0Config)})
    return bind_stats(
        replace(
            config,
            name="pi05_sharpa_absolute_flash_reference_all480_fullft_v2",
            exp_name="sharpa_absolute_flash_reference_all480_fullft_s42",
            model=model,
            data=replace(
                config.data,
                assets=replace(config.data.assets, asset_id=config.data.assets.asset_id + "_pi05_reference_v3"),
            ),
            freeze_filter=model.get_freeze_filter(),
            policy_metadata={**config.policy_metadata, "algorithm": "flash_reference"},
        )
    )
