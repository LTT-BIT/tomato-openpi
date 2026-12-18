"""Compose FLASH action representation, time normalization and noise independently."""

from dataclasses import fields
from dataclasses import replace
import math

from openpi.models.mamba3.config import Mamba3Config
from openpi.models.pi0_flash import Pi0FlashConfig
from openpi.models.pi0_flash_delta_t3 import FlashDeltaT3WeightLoader
from openpi.models.pi0_flash_delta_t3 import Pi0FlashDeltaT3Config
from openpi.models.pi0_flash_mamba import HybridConfig
from openpi.models.pi0_flash_mamba import HybridWeightLoader
from openpi.shared.flash_delta_t3 import ACTION_VERSION
from openpi.shared.flash_delta_t3 import VERSION
from openpi.shared.flash_representation import LEGACY_OPTIONS
from openpi.training.weight_loaders import PartialCheckpointWeightLoader


def available(config):
    return (
        isinstance(config.model, Pi0FlashConfig)
        and not config.model.freeze_vlm
        and config.data.action_hz == 30
        and not config.data.extra_delta_transform
    )


def options(config):
    return {
        "action_semantics": "delta" if getattr(config.model, "delta", False) else "absolute",
        "flash_timestamp": getattr(config.model, "timestamp", False),
        "flash_correlation_beta": getattr(config.model, "correlation_beta", 0.0),
    }


def configure(
    config,
    *,
    action_semantics,
    flash_timestamp,
    flash_correlation_beta,
    asset_id,
    network_architecture=None,
    output_format=None,
    coefficient_options=None,
):
    current_network = getattr(config.model, "network_architecture", "transformer")
    current_output = getattr(config.model, "output_format", "flash")
    network = current_network if network_architecture is None else network_architecture
    output = current_output if output_format is None else output_format
    if network not in ("transformer", "mamba") or output not in ("flash", "pi05"):
        raise ValueError("Choose transformer/mamba and flash/pi05")
    selected = {
        "action_semantics": action_semantics,
        "flash_timestamp": flash_timestamp,
        "flash_correlation_beta": flash_correlation_beta,
    }
    beta = flash_correlation_beta
    if action_semantics not in ("absolute", "delta") or type(flash_timestamp) is not bool:
        raise ValueError("FLASH requires absolute/delta and a boolean time normalization option")
    if isinstance(beta, bool) or not isinstance(beta, int | float) or not math.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError("FLASH correlation beta must be finite and in [0,1)")
    previous = config.model.flash_options()
    coefficients = {**previous, **(coefficient_options or {})} if output == "flash" else LEGACY_OPTIONS
    same_stats = (
        selected == options(config)
        and network == current_network
        and output == current_output
        and coefficients["flash_representation"] == previous["flash_representation"]
    )
    if same_stats and coefficients == previous and all(type(v) is not bool for v in coefficients.values()):
        return config
    if not available(config):
        raise ValueError("独立算法选项仅支持30Hz FLASH全参")
    if not same_stats and asset_id == config.data.assets.asset_id:
        raise ValueError("切换FLASH动作表示或算法必须使用新的 asset_id")
    if type(config.weight_loader) not in (PartialCheckpointWeightLoader, FlashDeltaT3WeightLoader, HybridWeightLoader):
        raise ValueError("切换FLASH算法需要显式定义与基础权重匹配的加载器")
    args = {f.name: getattr(config.model, f.name) for f in fields(Pi0FlashConfig)}
    args.update(**coefficients, poly_degree=None)
    metadata = {k: v for k, v in config.policy_metadata.items() if k != "flash_t3_version"}
    if network != "transformer" or output != "flash":
        extra = {
            name: getattr(config.model, name)
            for name in (
                "mamba_depth",
                "mamba_mlp_dim",
                "film_mlp_dim",
                "context_heads",
                "context_vision_tokens",
                "context_language_tokens",
                "context_global_tokens",
            )
            if hasattr(config.model, name)
        }
        model = HybridConfig(
            **args,
            network_architecture=network,
            output_format=output,
            delta=action_semantics == "delta",
            timestamp=flash_timestamp,
            correlation_beta=beta,
            mamba=getattr(config.model, "mamba", Mamba3Config(dtype=config.model.dtype)),
            **extra,
        )
        loader = HybridWeightLoader(
            config.weight_loader.params_path, network, config.weight_loader.skip_on_mismatch_regex
        )
        metadata["flash_t3_version"] = ACTION_VERSION if output == "pi05" else VERSION
    elif action_semantics == "absolute" and not flash_timestamp and beta == 0:
        model = Pi0FlashConfig(**args)
        loader = PartialCheckpointWeightLoader(
            config.weight_loader.params_path, config.weight_loader.skip_on_mismatch_regex
        )
    else:
        model = Pi0FlashDeltaT3Config(
            **args, delta=action_semantics == "delta", timestamp=flash_timestamp, correlation_beta=beta
        )
        loader = FlashDeltaT3WeightLoader(config.weight_loader.params_path, config.weight_loader.skip_on_mismatch_regex)
        metadata["flash_t3_version"] = VERSION
    metadata["training_action_semantics"] = "delta_arms_absolute_hands" if action_semantics == "delta" else "absolute"
    label = f"{network}_{output}_{action_semantics}_t{int(flash_timestamp)}_b{beta:g}".replace(".", "p")
    metadata["K"] = model.poly_degree if output == "flash" else None
    template = config.name.removesuffix("_h6_12_fullft_v2")
    if template != config.name:
        template += "_fullft_v2"
    if output == "flash" and (coefficients != LEGACY_OPTIONS or template != config.name):
        metadata["flash_layout"] = model.layout.contract()
        label += "_" + model.flash_representation.lower()
    else:
        metadata.pop("flash_layout", None)
    return replace(
        config,
        model=model,
        weight_loader=loader,
        name=config.name if same_stats else f"{template}_{label}",
        policy_metadata=metadata,
        freeze_filter=model.get_freeze_filter(),
    )
