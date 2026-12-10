# ruff: noqa: RUF001
"""Explicit BC training scopes and lossless-in-float32 expert checkpoint initialization."""

from dataclasses import dataclass
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
import flax.traverse_util
import jax
import numpy as np
import orbax.checkpoint as ocp

from openpi.models import gemma
from openpi.models import lora
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.shared import normalize
from openpi.training import weight_loaders
from training_configs import common

DEFAULT_METHOD = "vlm_lora_expert_full"
METHODS = {
    "fullft": ("gemma_2b", "gemma_300m"),
    "vlm_lora_expert_full": ("gemma_2b_lora", "gemma_300m"),
    "dual_lora": ("gemma_2b_lora", "gemma_300m_lora"),
}


def lora_implementation():
    return {"src/openpi/models/gemma.py": sha(gemma.__file__), "src/openpi/models/lora.py": sha(lora.__file__)}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fields(value):
    return value.get("fields", value)


def apply_method(config, method):
    if method not in METHODS:
        raise ValueError("未知的 DAgger 训练方式")
    vlm, expert = METHODS[method]
    model = replace(config.model, paligemma_variant=vlm, action_expert_variant=expert)
    freeze = model.get_freeze_filter()
    if method != "fullft":
        freeze = nnx.Any(freeze, nnx_utils.PathRegex(".*PaliGemma/img.*"))
    return replace(
        config,
        model=model,
        freeze_filter=freeze,
        policy_metadata={**config.policy_metadata, "bc_training_method": method},
    )


def configure(config, method, params_path, audit_path="", audit_sha256=""):
    config = apply_method(config, method)
    original_asset = config.policy_metadata.get("bc_input_asset_id", config.data.assets.asset_id)
    if audit_path:
        audit = validate_audit(audit_path, audit_sha256)
        if str(Path(params_path).expanduser().resolve()) != audit["params_path"]:
            raise ValueError("专家权重路径与兼容性检查不一致，请在 DAgger 入口重新准备")
        old = audit["source_model"]
        for key in ("action_dim", "action_horizon", "max_token_len", "discrete_state_input", "image_keys"):
            actual = list(config.model.image_keys) if key == "image_keys" else getattr(config.model, key)
            if old[key] != actual:
                raise ValueError(f"专家权重模型配置不兼容：{key}")
        asset_id = original_asset + "_expert_" + audit["norm_sha256"][:16]
        loader = ExpertBCWeightLoader(audit["params_path"], audit_path, audit_sha256)
    else:
        if not is_base(params_path):
            raise ValueError("自定义权重必须先通过 DAgger 入口自动核对专家 checkpoint 与统计")
        asset_id, loader = original_asset, BaseBCWeightLoader(str(params_path))
    return replace(
        config,
        weight_loader=loader,
        data=replace(
            config.data,
            initialization=audit_path,
            initialization_sha256=audit_sha256,
            assets=replace(config.data.assets, asset_id=asset_id),
        ),
        policy_metadata={
            **config.policy_metadata,
            "bc_input_asset_id": original_asset,
            "bc_initialization": audit_path,
            "bc_initialization_sha256": audit_sha256,
        },
    )


def file_identity(path):
    path = Path(path)
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha(path)}


def validate_audit(path, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError("专家权重兼容性记录已改变，请重新准备")
    record = json.loads(Path(path).read_text())
    params = Path(record["params_path"])
    if sorted(p.relative_to(params).as_posix() for p in params.rglob("*") if p.is_file()) != sorted(record["files"]):
        raise ValueError("专家 checkpoint 文件集合已改变")
    for root, files in ((params, record["files"]), (Path("/"), record["provenance"])):
        for name, identity in files.items():
            stat = (root / name).stat()
            if stat.st_size != identity["size"] or stat.st_mtime_ns != identity["mtime_ns"]:
                raise ValueError("专家 checkpoint、配置或统计已改变，请重新准备")
    return record


def is_base(path):
    return str(path) in (
        common.SERVER_BASE_PARAMS,
        "gs://openpi-assets/checkpoints/pi05_base/params",
    )


def parameter_shapes(params):
    with ocp.PyTreeCheckpointer() as checkpointer:
        tree = checkpointer.metadata(params)["params"]
    flat = flax.traverse_util.flatten_dict(tree, sep="/")
    return {k.removesuffix("/value"): tuple(v.shape) for k, v in flat.items()}


def target_shapes(model):
    tree = jax.eval_shape(lambda: nnx.state(model.create(jax.random.key(0))).to_pure_dict())
    return {k: tuple(v.shape) for k, v in flax.traverse_util.flatten_dict(tree, sep="/").items()}


def lora_pairs(flat):
    """Recognize the exact Gemma attention/FFN adapter layouts, including scanned layers."""
    pairs, recognized = [], set()
    for key in flat:
        if "lora" not in key:
            continue
        if key.endswith("/lora_a"):
            b, dense = key.removesuffix("_a") + "_b", key.rsplit("/", 1)[0] + "/w"
        elif key.endswith("_lora_a"):
            b, dense = key.removesuffix("_a") + "_b", key.removesuffix("_lora_a")
        else:
            continue
        if b not in flat or dense not in flat:
            raise ValueError(f"LoRA 适配器不完整：{key}")
        pairs.append((key, b, dense))
        recognized.update((key, b))
    if {k for k in flat if "lora" in k} != recognized:
        raise ValueError("存在未识别的 LoRA 参数，不能静默丢弃")
    return pairs


def check_layout(actual, expected):
    for a, b, dense in lora_pairs(actual):
        if actual[a][:-2] != actual[b][:-2] or actual[a][-1] != actual[b][-2]:
            raise ValueError("LoRA 矩阵形状不兼容")
        if (*actual[a][:-1], actual[b][-1]) != actual[dense]:
            raise ValueError("LoRA 与基础权重形状不兼容")
    dense_actual = {k: v for k, v in actual.items() if "lora" not in k}
    dense_expected = {k: v for k, v in expected.items() if "lora" not in k}
    if dense_actual != dense_expected:
        raise ValueError("专家权重参数名称或形状不匹配；禁止随机重建动作／状态投影")


def inspect_expert(path, config):
    """Require a complete checkpoint with the original frozen config and actual saved statistics."""
    params = Path(path).expanduser().resolve(strict=True)
    if (params / "params").is_dir():
        params /= "params"
    if params.name != "params":
        raise ValueError("请选择完整专家 checkpoint 的 step/params 目录")
    repro = params.parent.parent / "reproducibility"
    source_file, source_norm = repro / "effective_config.json", repro / "norm_stats.json"
    manifest_file = repro / "manifest.json"
    if not all(p.is_file() for p in (source_file, source_norm, manifest_file)):
        raise ValueError("专家 checkpoint 缺少原训练配置／归一化复现记录；请使用完整原实验目录")
    manifest = json.loads(manifest_file.read_text())
    for file in (source_file, source_norm):
        if manifest["artifacts"].get(file.name) != sha(file):
            raise ValueError("专家训练配置或归一化与原复现记录不一致")
    old = fields(json.loads(source_file.read_text()))
    model, data = fields(old["model"]), fields(old["data"])
    metadata = old["policy_metadata"]
    if old["model"].get("type") != "openpi.models.pi0_config.Pi0Config" or not model.get("pi05"):
        raise ValueError("专家权重必须为普通 π0.5，不能使用 FLASH／Mamba／Paper")
    supported = {
        "LeRobotFr3SharpaDataConfig",
        "LeRobotFr3SharpaCropDataConfig",
        "LeRobotCurrentRgbThreeDataConfig",
        "LeRobotFr3SharpaMultimodalDataConfig",
        "BcDataConfig",
    }
    if old["data"]["type"].rsplit(".", 1)[-1] not in supported:
        raise ValueError("无法核对专家数据的 Sharpa 关节顺序／动作语义")
    if metadata.get("training_action_semantics") != "delta_arm_joint_target_absolute_hand" or not data.get(
        "extra_delta_transform"
    ):
        raise ValueError("专家权重动作语义不兼容：要求双臂 Delta、双手 Absolute")
    if data.get("action_hz") != 30 or model.get("rtc_max_delay", 0):
        raise ValueError("专家权重要求 30Hz、RTC=0")
    for key in ("action_dim", "action_horizon", "max_token_len", "discrete_state_input"):
        if model.get(key) != getattr(config.model, key):
            raise ValueError(f"专家权重模型配置不兼容：{key}")
    if list(model.get("image_keys", ())) != list(config.model.image_keys):
        raise ValueError("专家权重相机视角不兼容，不能切换三路／四路")
    # Legacy metadata lists cameras numerically; the frozen repack contract records actual left/right wiring.
    transforms = manifest["contract"]["training"]["data_transforms"]
    repack = fields(transforms.get("repack", {})).get("inputs", [])
    mappings = [
        fields(item).get("structure", {}) for item in repack if item.get("type") == "openpi.transforms.RepackTransform"
    ]
    expected = config.data.create_vector_transforms(config.model)[0].inputs[0].structure
    camera_keys = [key for key in expected if key.endswith("_image") or key == "observation/image"]
    if len(mappings) != 1 or any(mappings[0].get(k) != expected[k] for k in camera_keys):
        raise ValueError("专家权重物理相机输入映射不兼容，不能互换左右腕")
    if (model.get("paligemma_variant"), model.get("action_expert_variant")) not in METHODS.values():
        raise ValueError("未支持的专家模型／LoRA 规格")
    asset_id = fields(data["assets"])["asset_id"]
    if Path(asset_id).is_absolute() or ".." in Path(asset_id).parts:
        raise ValueError("专家统计路径不合法")
    norm_path = params.parent / "assets" / asset_id / "norm_stats.json"
    if not norm_path.is_file():
        raise ValueError("专家 checkpoint 缺少随权重保存的归一化统计")
    stats = normalize.load(norm_path.parent)
    frozen = json.loads(source_norm.read_text())
    if set(stats) != {"state", "actions"} or set(frozen) != set(stats):
        raise ValueError("专家统计必须同时包含 state 和 actions")
    for name, stat in stats.items():
        for field in ("mean", "std", "q01", "q99"):
            value = np.asarray(getattr(stat, field))
            if (
                value.shape != (58,)
                or not np.isfinite(value).all()
                or not np.array_equal(value, fields(frozen[name])[field])
            ):
                raise ValueError("专家归一化维度、数值或 checkpoint 绑定不兼容")
        if np.any(stat.std < 0) or np.any(stat.q99 < stat.q01):
            raise ValueError("专家归一化范围不合法")
    # Verify normalization mode from the original data transform contract, not a UI declaration.
    if manifest["contract"]["training"]["data_transforms"].get("use_quantile_norm") is not True:
        raise ValueError("专家统计不是 π0.5 quantile 归一化，不能静默切换")
    shapes = parameter_shapes(params)
    original_model = replace(
        config.model, paligemma_variant=model["paligemma_variant"], action_expert_variant=model["action_expert_variant"]
    )
    if shapes != target_shapes(original_model):
        raise ValueError("专家 checkpoint 与原训练模型参数不一致（含 LoRA），不能丢弃或随机补齐")
    if lora_pairs(shapes) and any(
        manifest["contract"].get("code", {}).get(k) != v for k, v in lora_implementation().items()
    ):
        raise ValueError("原 LoRA 实现／缩放与当前实现无法核对，禁止猜测合并")
    check_layout(shapes, target_shapes(config.model))
    for a, _b, _dense in lora_pairs(shapes):
        expected_rank = 32 if "_1" in a else 16
        if shapes[a][-1] != expected_rank:
            raise ValueError("专家 LoRA rank 与已支持规格不符")
    print("专家模型结构、动作语义和统计通过；正在冻结权重文件…", flush=True)
    return {
        "schema": "sharpa_bc_expert_init_v1",
        "params_path": str(params),
        "source_model": model,
        "norm_path": str(norm_path),
        "norm_sha256": sha(norm_path),
        "files": {p.relative_to(params).as_posix(): file_identity(p) for p in sorted(params.rglob("*")) if p.is_file()},
        "provenance": {str(p): file_identity(p) for p in (source_file, source_norm, manifest_file, norm_path)},
        "source_lora_merged": bool(lora_pairs(shapes)),
        "normalization": "preserve_expert_statistics",
        "optimizer": "new",
        "global_step": 0,
    }


def merge_lora(flat):
    flat = dict(flat)
    for a, b, dense in lora_pairs(flat):
        left, right, weight = flat.pop(a), flat.pop(b), flat[dense]
        # Supported standard Gemma adapters have alpha/rank=1; FFN adapters are unscaled.
        weight = np.array(weight, copy=True)
        if weight.ndim > 2:
            for i in range(weight.shape[0]):
                weight[i] = weight[i].astype(np.float32) + np.matmul(
                    left[i].astype(np.float32), right[i].astype(np.float32)
                )
        else:
            weight[:] = weight.astype(np.float32) + np.matmul(left.astype(np.float32), right.astype(np.float32))
        flat[dense] = weight
    return flat


def zero_new_lora(loaded, reference):
    result = dict(loaded)
    for key, value in reference.items():
        if "lora" in key and key not in result:
            result[key] = np.zeros(value.shape, dtype=value.dtype) if key.endswith("_b") else value
    return result


@dataclass(frozen=True)
class BaseBCWeightLoader:
    params_path: str

    def load(self, params):
        loaded = weight_loaders.PartialCheckpointWeightLoader(self.params_path).load(params)
        flat = flax.traverse_util.flatten_dict(loaded, sep="/")
        # Missing adapters in the base loader are ShapeDtypeStruct placeholders.
        flat = {k: v for k, v in flat.items() if "lora" not in k or not isinstance(v, jax.ShapeDtypeStruct)}
        return flax.traverse_util.unflatten_dict(
            zero_new_lora(flat, flax.traverse_util.flatten_dict(params, sep="/")), sep="/"
        )


@dataclass(frozen=True)
class ExpertBCWeightLoader:
    params_path: str
    audit_path: str
    audit_sha256: str

    def load(self, params):
        audit = validate_audit(self.audit_path, self.audit_sha256)
        if str(Path(self.params_path).resolve()) != audit["params_path"]:
            raise ValueError("专家权重路径与兼容性记录不一致")
        for name, identity in audit["files"].items():
            if sha(Path(self.params_path) / name) != identity["sha256"]:
                raise ValueError("专家 checkpoint 内容已改变")
        source = flax.traverse_util.flatten_dict(
            model_lib.restore_params(self.params_path, restore_type=np.ndarray), sep="/"
        )
        reference = flax.traverse_util.flatten_dict(params, sep="/")
        check_layout({k: v.shape for k, v in source.items()}, {k: v.shape for k, v in reference.items()})
        dense = merge_lora(source)
        dense = {k: v.astype(reference[k].dtype) for k, v in dense.items()}
        return flax.traverse_util.unflatten_dict(zero_new_lora(dense, reference), sep="/")
