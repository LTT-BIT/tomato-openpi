# ruff: noqa: RUF001
"""Validated UI edits and portable personal Python configurations."""

import ast
from contextlib import suppress
from dataclasses import asdict
from dataclasses import fields
from dataclasses import replace
from datetime import datetime
import getpass
import hashlib
import math
from os.path import commonpath
from pathlib import Path
import pprint
import re
from zoneinfo import ZoneInfo

from openpi.training import config as train_config
from openpi.training import flash_delta_t3_ui as flash_ui
from openpi.training.sampling import SamplingGroup
from scripts.run_training import load_experiment
from scripts.run_training import validate_config
from training_configs import common

TASK_LABELS = {
    "tomato_wuji": "番茄 · Wuji",
    "tomato_sharpa": "番茄 · Sharpa",
    "lemon_scooping": "铲柠檬 · UR/O30",
    "cup_grasping": "抓取杯子 · Franka",
}
TRAIN_INTS = (
    "batch_size",
    "num_train_steps",
    "num_workers",
    "fsdp_devices",
    "log_interval",
    "save_interval",
    "keep_period",
    "seed",
    "model_seed",
    "data_seed",
    "augmentation_seed",
)
LR_FIELDS = ("warmup_steps", "peak_lr", "decay_steps", "decay_lr")
OPT_FIELDS = ("weight_decay", "clip_gradient_norm")
SCHEDULE_FIELDS = ("save_before_step", "save_steps_before", "save_interval_after")
TEXT_FIELDS = (
    "exp_name",
    "dataset_root",
    "repo_id",
    "dataset_version",
    "assets_dir",
    "asset_id",
    "weight_path",
    "project_name",
)


def baseline_catalog() -> list[dict]:
    root = common.repository_root()
    entries = []
    paths = list((root / "training_configs/experiments").glob("*/baseline/*.py"))
    paths += list((root / "training_configs/experiments").glob("tomato_sharpa/flash/*.py"))
    for path in sorted(paths):
        if not any(
            isinstance(node, ast.FunctionDef) and node.name == "build_config"
            for node in ast.parse(path.read_text()).body
        ):
            continue
        task = path.parents[1].name
        if "reference" in path.stem:
            kind = "π05 对照（同 FLASH 数据）"
        elif "flash" in path.stem:
            kind = "FLASH 全参 · H6_12（推荐）" if path.stem.endswith("_v2") else "FLASH 全参 · U6（历史）"
        else:
            kind = "LoRA" if "lora" in path.stem else "全参"
        entries.append(
            {
                "id": ".".join(path.relative_to(root).with_suffix("").parts),
                "label": f"{TASK_LABELS.get(task, task)} / {kind}",
                "task": task,
                "kind": "experiment" if path.parent.name == "flash" else "baseline",
                "file": str(path.relative_to(root)),
            }
        )
    return entries


def baseline_config(module: str):
    if module not in {item["id"] for item in baseline_catalog()}:
        raise ValueError("请选择仓库中已发布的 baseline")
    return load_experiment(module)


def personal_presentation(source: str, stem: str, root: Path) -> dict:
    """Describe saved recipes without importing or executing historical code."""
    values, keywords = {}, {}
    generated = False
    tree = ast.parse(source)
    for _ in range(8):
        embedded = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for arg in node.keywords:
                    if arg.arg in ("mode", "beta", "batch_size"):
                        with suppress(ValueError, TypeError):
                            keywords.setdefault(arg.arg, ast.literal_eval(arg.value))
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    if target.id == "_UI_VALUES":
                        generated = True
                        try:
                            for key, value in ast.literal_eval(node.value).items():
                                values.setdefault(key, value)
                        except (ValueError, TypeError, AttributeError):
                            pass
                    elif target.id == "_SOURCE" and isinstance(node.value, ast.Constant):
                        embedded = node.value.value
        if not isinstance(embedded, str):
            break
        try:
            tree = ast.parse(embedded)
        except SyntaxError:
            break
    delta = "openpi.training.delta_paper_experiment" in source
    available = not delta or (root / "src/openpi/training/delta_paper_experiment.py").is_file()
    modes = {
        "global_quantile": "全局分位数归一化",
        "timestamp_zscore_arms": "双臂逐时间步归一化",
        "global_zscore_arms": "双臂全局均值/标准差归一化",
    }
    if delta:
        methods = {
            ("global_quantile", 0.0): "Delta 基础对照（T0）",
            ("timestamp_zscore_arms", 0.0): "Delta＋逐时间步归一化（T1）",
            ("global_quantile", 0.5): "Delta＋相关噪声（T2）",
            ("timestamp_zscore_arms", 0.5): "Delta 双改进（T3）",
            ("global_zscore_arms", 0.0): "Delta＋全局均值归一化（TG）",
        }
        method = methods.get((keywords.get("mode"), keywords.get("beta")), "Delta 历史配置")
        features = [modes.get(keywords.get("mode"), "历史论文配置")]
        beta = keywords.get("beta")
        features.append("独立噪声" if beta == 0 else f"相关噪声 β={beta}" if beta is not None else "噪声见原配置")
        data = (
            "480 集（新采摘 311＋历史 169）"
            if "normal480" in stem
            else "311 集新采摘"
            if "no_block_one" in stem
            else "数据见原配置"
        )
    else:
        method, features, data = "个人配置", [], ""
    batch = values.get("batch_size", keywords.get("batch_size"))
    label = f"{method} · {data}" if delta else stem
    if batch is not None:
        label += f" · Batch {batch}"
    return {
        "label": label,
        "description": "；".join([*features, "已保存的运行配置" if generated else "方案模板"]),
        "available": available,
        "unavailable_reason": "请在 train-rtc-paper-delta 分支使用" if not available else "",
    }


def personal_catalog() -> list[dict]:
    root = common.repository_root().resolve()
    entries = []
    for path in sorted((root / "training_configs/experiments").glob("*/template/*/*.py")):
        if path.name.startswith("_") or not path.resolve().is_relative_to(root):
            continue
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError, UnicodeError):
            continue
        if not any(isinstance(n, ast.FunctionDef) and n.name == "build_config" for n in tree.body):
            continue
        parts = path.relative_to(root).with_suffix("").parts
        if not all(part.isidentifier() for part in parts):
            continue
        entries.append(
            {
                "id": ".".join(parts),
                **personal_presentation(path.read_text(), path.stem, root),
                "owner": parts[4],
                "task": parts[2],
                "file": str(path.relative_to(root)),
            }
        )
    return entries


def source_path(module: str) -> Path:
    entries = baseline_catalog() + personal_catalog()
    entry = next((item for item in entries if item["id"] == module), None)
    if entry is None:
        raise ValueError("请选择当前仓库的 baseline 或个人配置")
    return common.repository_root() / entry["file"]


def config_from_source(source: str, module: str, filename: str):
    # A separate namespace keeps repeated UI copies from overwriting earlier wrappers.
    scope = {"__name__": module, "__package__": module.rpartition(".")[0], "__file__": filename}
    exec(compile(source, filename, "exec"), scope)
    return scope["build_config"]()


def source_config(module: str):
    if module in {item["id"] for item in baseline_catalog()}:
        return baseline_config(module)
    path = source_path(module)
    config = config_from_source(path.read_text(), module, str(path))
    validate_config(config)
    return replace(config, policy_metadata={**config.policy_metadata, "experiment_module": module})


# Run identity and storage selection are recorded per launch, not new training recipes.
RUN_FIELDS = {"exp_name", "dataset_root", "dataset_roots", "assets_dir", "asset_id", "project_name"}


def changed_parameters(module: str, values: dict) -> list[str]:
    original = defaults(module)["values"]
    # Resolve paths and normalize tuple/list representations before comparing.
    before = config_values(apply_overrides(source_config(module), original))
    after = config_values(apply_overrides(source_config(module), values))
    return sorted(key for key in after if key not in RUN_FIELDS and after[key] != before[key])


def delta_supported(config) -> bool:
    if config.policy_metadata.get("algorithm") == "flash":
        return flash_ui.available(config)
    if config.policy_metadata.get("algorithm") == "flash_reference":
        return False
    return isinstance(config.data, train_config.LeRobotFr3WujiDataConfig | train_config.LeRobotFr3SharpaDataConfig)


def config_values(config) -> dict:
    values = {key: getattr(config, key) for key in TRAIN_INTS}
    values.update({key: getattr(config.lr_schedule, key) for key in LR_FIELDS})
    values.update({key: getattr(config.optimizer, key) for key in OPT_FIELDS})
    values.update({key: getattr(config, key) for key in SCHEDULE_FIELDS if hasattr(config, key)})
    values.update(
        exp_name=config.exp_name,
        dataset_root=config.data.lerobot_datasets[0].root,
        repo_id=config.data.repo_id,
        dataset_version=config.policy_metadata["dataset_version"],
        sources=config.policy_metadata["source_datasets"],
        assets_dir=str(config.data.assets.assets_dir),
        asset_id=config.data.assets.asset_id,
        weight_path=config.weight_loader.params_path,
        project_name=config.project_name,
        action_horizon=config.model.action_horizon,
        rtc_max_delay=config.model.rtc_max_delay,
        action_semantics="delta" if getattr(config.data, "extra_delta_transform", False) else "absolute",
        sampling_mode=config.sampling_mode,
        sampling_groups=[asdict(group) for group in config.sampling_groups],
    )
    if config.policy_metadata.get("algorithm") == "flash":
        values.update(flash_ui.options(config))
        values.update(config.model.flash_options())
        values.update(
            network_architecture=getattr(config.model, "network_architecture", "transformer"),
            output_format=getattr(config.model, "output_format", "flash"),
        )
    if len(config.data.lerobot_datasets) > 1:
        values["dataset_roots"] = [spec.root for spec in config.data.lerobot_datasets]
    if config.policy_metadata.get("algorithm") in ("flash", "flash_reference"):
        from openpi.training.flash_inputs import input_values

        values.update(input_values(config))
    return values


def defaults(module: str) -> dict:
    config = source_config(module)
    values = config_values(config)
    owner = re.sub(r"\W", "_", getpass.getuser())
    if not owner or owner[0].isdigit():
        owner = "user_" + owner
    shared = Path(common.SERVER_BASE_PARAMS)
    return {
        "values": values,
        "source_sha256": hashlib.sha256(source_path(module).read_bytes()).hexdigest(),
        "owner": owner,
        "suggested_exp_name": f"{owner}_{config.exp_name}_{datetime.now(ZoneInfo('Asia/Shanghai')):%m%d_%H%M%S}",
        "shared_weights": str(shared) if shared.is_dir() else None,
        "protocol": {
            "action_dim": config.policy_metadata["physical_action_dim"],
            "model_action_dim": config.model.action_dim,
            "action_hz": config.data.action_hz,
            "cameras": config.policy_metadata["camera_keys"],
            "prompt": config.policy_metadata["prompt_example"],
            "task_view": asdict(config.data.base_config.task_view)
            if getattr(config.data.base_config, "task_view", None)
            else None,
            "flash": config.policy_metadata.get("algorithm") in ("flash", "flash_reference"),
            "flash_features_available": flash_ui.available(config),
            "flash_reference": config.policy_metadata.get("algorithm") == "flash_reference",
            "data_policy": config.policy_metadata.get("data_policy"),
            "actions": values["action_semantics"],
            "delta_available": delta_supported(config),
        },
    }


def identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"{label} 只能包含英文字母、数字、下划线，不能以数字开头")
    return value


def apply_overrides(config, values: dict):
    """Only allow presentation fields; preserve embodiment, task view and freeze filter."""
    allowed = (
        set(flash_ui.LEGACY_OPTIONS)
        | set(TRAIN_INTS + LR_FIELDS + OPT_FIELDS + TEXT_FIELDS + SCHEDULE_FIELDS)
        | {
            "network_architecture",
            "output_format",
            "flash_timestamp",
            "flash_correlation_beta",
            "prompt_mode",
            "video_views",
            "global_prompt",
            "action_horizon",
            "rtc_max_delay",
            "action_semantics",
            "sources",
            "sampling_mode",
            "sampling_groups",
            "dataset_roots",
        }
    )
    if unknown := set(values) - allowed:
        raise ValueError(f"不支持的参数: {sorted(unknown)}")
    # Generated files store all values, so behavior does not depend on later environment variables.
    required = set(TRAIN_INTS + LR_FIELDS + OPT_FIELDS + TEXT_FIELDS) | {
        "action_horizon",
        "sources",
        "sampling_mode",
        "sampling_groups",
    }
    if missing := required - set(values):
        raise ValueError(f"缺少参数: {sorted(missing)}")
    source_inputs = None
    if config.policy_metadata.get("algorithm") in ("flash", "flash_reference"):
        from openpi.training.flash_inputs import input_values

        source_inputs = input_values(config)
    elif any(key in values for key in ("prompt_mode", "video_views", "global_prompt")):
        raise ValueError("当前输入选择仅支持 FLASH 和同数据对照")
    native_flash = config.policy_metadata.get("algorithm") == "flash"
    if native_flash:
        selection = {key: values.get(key, default) for key, default in flash_ui.options(config).items()}
        config = flash_ui.configure(
            config,
            **selection,
            asset_id=values["asset_id"],
            network_architecture=values.get("network_architecture"),
            output_format=values.get("output_format"),
            coefficient_options={k: values[k] for k in flash_ui.LEGACY_OPTIONS if k in values},
        )
    elif any(
        key in values
        for key in (
            *flash_ui.LEGACY_OPTIONS,
            "network_architecture",
            "output_format",
            "flash_timestamp",
            "flash_correlation_beta",
        )
    ):
        raise ValueError("独立算法选项仅支持 FLASH")
    source_semantics = (
        flash_ui.options(config)["action_semantics"]
        if native_flash
        else ("delta" if getattr(config.data, "extra_delta_transform", False) else "absolute")
    )
    action_semantics = values.get("action_semantics", source_semantics)
    if config.policy_metadata.get("algorithm") in ("flash", "flash_reference") and (
        (not native_flash and action_semantics != "absolute") or values.get("rtc_max_delay", 0)
    ):
        raise ValueError("FLASH requires RTC=0 and Absolute source data")
    if action_semantics not in ("absolute", "delta"):
        raise ValueError("动作监督只能选择 absolute 或 delta")
    delta_available = delta_supported(config)
    if action_semantics == "delta" and not delta_available:
        raise ValueError("当前仅番茄 Wuji / Sharpa 支持 delta 动作监督")
    if action_semantics != source_semantics and values["asset_id"] == config.data.assets.asset_id:
        raise ValueError("切换动作监督后必须使用新的 asset_id，并重新计算归一化统计")
    for key in TEXT_FIELDS:
        if not isinstance(values[key], str) or not values[key].strip():
            raise ValueError(f"{key} 不能为空")
    identifier(values["exp_name"], "实验名称")
    for key in (
        *TRAIN_INTS,
        "action_horizon",
        "warmup_steps",
        "decay_steps",
        "save_before_step",
        "save_interval_after",
    ):
        if key not in values:
            continue
        value = values[key]
        if key == "keep_period" and value is None:
            continue
        minimum = (
            0
            if key
            in (
                "num_workers",
                "warmup_steps",
                "seed",
                "model_seed",
                "data_seed",
                "augmentation_seed",
                "save_before_step",
            )
            else 1
        )
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} 必须是 >= {minimum} 的整数")
    for key in ("peak_lr", "decay_lr", *OPT_FIELDS):
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} 必须是有限非负数")
    if values["peak_lr"] <= 0 or values["clip_gradient_norm"] <= 0 or values["decay_lr"] > values["peak_lr"]:
        raise ValueError("peak_lr / clip_gradient_norm 必须大于零，decay_lr 不能高于 peak_lr")
    if values["warmup_steps"] >= values["decay_steps"]:
        raise ValueError("decay_steps 必须大于 warmup_steps")
    if (
        not isinstance(values["sources"], list)
        or not values["sources"]
        or any(not isinstance(s, str) or not s.strip() for s in values["sources"])
    ):
        raise ValueError("请记录至少一个数据来源")
    if any(key in values for key in SCHEDULE_FIELDS) and not all(hasattr(config, key) for key in SCHEDULE_FIELDS):
        raise ValueError("该 baseline 不支持分阶段保存设置")
    if "save_steps_before" in values and (
        not isinstance(values["save_steps_before"], list | tuple)
        or any(type(i) is not int or i <= 0 for i in values["save_steps_before"])
    ):
        raise ValueError("save_steps_before 必须是正整数列表")
    paths = {}
    for key in ("dataset_root", "assets_dir"):
        path = Path(values[key]).expanduser()
        if not path.is_absolute():
            path = common.repository_root() / path
        paths[key] = str(path.resolve())
    asset = Path(values["asset_id"])
    if asset.is_absolute() or ".." in asset.parts or asset == Path("."):
        raise ValueError("asset_id 必须是统计目录下的相对名称")
    weight_path = values["weight_path"]
    if "://" not in weight_path:
        path = Path(weight_path).expanduser()
        weight_path = str((path if path.is_absolute() else common.repository_root() / path).resolve())
    groups = tuple(
        SamplingGroup(name=g["name"], episodes=tuple(g["episodes"]), weight=g["weight"])
        for g in values["sampling_groups"]
    )
    roots = values.get("dataset_roots", [paths["dataset_root"]])
    if not isinstance(roots, list) or not roots or any(not isinstance(root, str) or not root.strip() for root in roots):
        raise ValueError("dataset_roots 必须是非空目录列表")
    roots = [
        str(
            (
                Path(root).expanduser() if Path(root).expanduser().is_absolute() else common.repository_root() / root
            ).resolve()
        )
        for root in roots
    ]
    configured_roots = [str(Path(spec.root).expanduser().resolve()) for spec in config.data.lerobot_datasets]
    if len(roots) == 1 and len(configured_roots) > 1 and roots[0] == commonpath(configured_roots):
        # The built-in collection parent means the existing configured members,
        # in their sealed order; it is not itself a single LeRobot dataset.
        roots = configured_roots
        paths["dataset_root"] = roots[0]
    for root in roots:
        directory = Path(root)
        if directory.is_dir() and not (directory / "meta/info.json").is_file():
            raise ValueError(f"{root} 是数据父目录，不是单个 LeRobot 数据集；请识别目录并应用选中数据集")
    if len(set(roots)) != len(roots):
        raise ValueError("数据目录不能重复（含指向同一位置的链接）")
    if roots[0] != paths["dataset_root"]:
        raise ValueError("dataset_root 必须与 dataset_roots 的第一项一致")
    specs = tuple(
        replace(
            config.data.lerobot_datasets[0],
            root=root,
            repo_id=values["repo_id"] if len(roots) == 1 else f"{values['repo_id']}_part{i:03d}",
            weight=1.0,
        )
        for i, root in enumerate(roots)
    )
    data = replace(
        config.data,
        repo_id=values["repo_id"],
        lerobot_datasets=specs,
        assets=replace(config.data.assets, assets_dir=paths["assets_dir"], asset_id=values["asset_id"]),
        **({"extra_delta_transform": action_semantics == "delta" and not native_flash} if delta_available else {}),
    )
    name = config.name
    if action_semantics != source_semantics:
        old, new = source_semantics, action_semantics
        if f"_{old}_" in name:
            name = name.replace(f"_{old}_", f"_{new}_", 1)
        elif name.endswith(f"_{old}"):
            name = f"{name[: -len(old)]}{new}"
        else:
            name = f"{name}_{new}"
    scheduled = {
        key: tuple(values[key]) if key == "save_steps_before" else values[key]
        for key in SCHEDULE_FIELDS
        if key in values
    }
    result = replace(
        config,
        name=name,
        **{key: values[key] for key in TRAIN_INTS},
        **scheduled,
        exp_name=values["exp_name"],
        project_name=values["project_name"],
        data=data,
        model=replace(
            config.model,
            action_horizon=values["action_horizon"],
            rtc_max_delay=values.get("rtc_max_delay", config.model.rtc_max_delay),
        ),
        lr_schedule=replace(config.lr_schedule, **{key: values[key] for key in LR_FIELDS}),
        optimizer=replace(config.optimizer, **{key: values[key] for key in OPT_FIELDS}),
        weight_loader=replace(config.weight_loader, params_path=weight_path),
        sampling_mode=values["sampling_mode"],
        sampling_groups=groups,
        resume=False,
        overwrite=False,
        wandb_enabled=True,
        policy_metadata={
            **{key: value for key, value in config.policy_metadata.items() if key != "dataset_roots"},
            **(
                {"training_action_semantics": "delta_arm_joint_target_absolute_hand"}
                if action_semantics == "delta" and not native_flash
                else {"training_action_semantics": "absolute_joint_target"}
                if action_semantics != source_semantics
                else {}
            ),
            "dataset_root": paths["dataset_root"],
            **({"dataset_roots": roots} if len(roots) > 1 else {}),
            "dataset_repo_id": values["repo_id"],
            "dataset_version": values["dataset_version"],
            "source_datasets": values["sources"],
        },
    )
    if source_inputs is not None:
        from openpi.training.flash_inputs import CAMERAS
        from openpi.training.flash_inputs import FlashInputView
        from openpi.training.flash_inputs import input_contract

        selected = {key: values.get(key, original) for key, original in source_inputs.items()}
        count = selected["video_views"]
        if type(count) is not int or count not in (3, 4):
            raise ValueError("FLASH 图像路数必须为 3 或 4")
        if selected != source_inputs and values["asset_id"] == config.data.assets.asset_id:
            raise ValueError("切换 Prompt / 图像输入必须使用新的 asset_id")
        base = config.data.base_config
        view = FlashInputView(
            **{f.name: getattr(base, f.name) for f in fields(train_config.DataConfig)},
            prompt_mode=selected["prompt_mode"],
            global_prompt=selected["global_prompt"],
        )
        keys = tuple(CAMERAS)[:count]
        result = replace(
            result,
            data=replace(result.data, base_config=view),
            model=replace(result.model, image_keys=keys),
            name=f"{result.name}_{selected['prompt_mode']}_rgb{count}" if selected != source_inputs else result.name,
            policy_metadata={
                **result.policy_metadata,
                "camera_keys": [CAMERAS[k] for k in keys],
                "visual_tokens": count * 256,
                "prompt_mode": selected["prompt_mode"],
                "prompt_source": "fixed_global_prompt"
                if selected["prompt_mode"] == "global"
                else "annotations/subtasks/coarse or meta/tasks.jsonl",
                "prompt_example": selected["global_prompt"],
                "offline_roi_uses_future_annotation": count == 4,
            }
            if selected != source_inputs
            else result.policy_metadata,
        )
        input_contract(result)
    validate_config(result)
    if result.policy_metadata.get("algorithm") in ("flash", "flash_reference"):
        from openpi.training.flash_loader import validate_prefetch_workers
        from openpi.training.flash_native import bind_stats

        validate_prefetch_workers(result.num_workers)
        result = bind_stats(result)
    return result


def personal_path(module: str, owner: str, exp_name: str) -> Path:
    source_path(module)
    identifier(owner, "用户名")
    identifier(exp_name, "实验名称")
    task = module.split(".")[2]
    root = common.repository_root().resolve()
    destination = root / "training_configs/experiments" / task / "template" / owner / f"{exp_name}.py"
    if not destination.resolve().is_relative_to(root):
        raise ValueError("个人配置目录不能通过符号链接指向仓库之外")
    return destination


def personal_source(module: str, owner: str, values: dict) -> str:
    config = apply_overrides(source_config(module), values)
    identifier(owner, "用户名")
    path = source_path(module)
    source = path.read_text()
    values = config_values(config)
    metadata = {
        "ui_owner": owner,
        "ui_baseline": module,
        "ui_baseline_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }
    return (
        "# UI 保存的个人配置；来源源码独立保存，避免依赖其他个人文件。\n"
        "from dataclasses import replace\n"
        "from scripts.training_ui_config import apply_overrides, config_from_source\n"
        f"_SOURCE = {source!r}\n"
        f"_SOURCE_MODULE = {module!r}\n"
        f"_SOURCE_FILE = {str(path)!r}\n"
        f"_UI_VALUES = {pprint.pformat(values, width=100, sort_dicts=False)}\n"
        f"_UI_METADATA = {metadata!r}\n\n"
        "def build_config():\n"
        "    original = config_from_source(_SOURCE, _SOURCE_MODULE, _SOURCE_FILE)\n"
        "    config = apply_overrides(original, _UI_VALUES)\n"
        "    return replace(config, policy_metadata={**config.policy_metadata, **_UI_METADATA})\n"
    )
