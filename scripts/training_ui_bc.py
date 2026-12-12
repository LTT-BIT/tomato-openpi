# ruff: noqa: RUF001
"""Prepare immutable demo/DAgger inputs in a stoppable UI child process, without training."""

import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import math
from pathlib import Path

from openpi.training.bc_finetune import DEFAULT_METHOD
from openpi.training.bc_finetune import METHODS
from scripts import training_ui_config as editor
from training_configs import common

BASELINE = "training_configs.experiments.tomato_sharpa.baseline.tomato_fr3_sharpa_fullft_v1"
CONFIG_NAME = "pi05_sharpa_demo_dagger_bc_delta_v1"
REASONS = ("F01_early", "F02_retry", "F03_roll")
TUNING = (*editor.TRAIN_INTS, *editor.LR_FIELDS, *editor.OPT_FIELDS, "weight_path", "project_name", "action_horizon")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def selected_bc_roots(roots, reasons):
    """Select complete, provenance-labelled deliveries; never silently include a mixed package."""
    from openpi.training.dagger_bc import ALIGNED_PROFILE
    from openpi.training.dagger_bc import expand_bc_roots

    result = []
    for root in expand_bc_roots(roots):
        info = json.loads((root / "meta/info.json").read_text())
        if info.get("output_profile") != ALIGNED_PROFILE:
            raise ValueError(f"无法按原因筛选旧版 DAgger 数据：{root}")
        episodes = [json.loads(row) for row in (root / "meta/episodes.jsonl").read_text().splitlines() if row.strip()]
        if not episodes:
            raise ValueError(f"DAgger 数据没有 episode：{root}")
        found = set()
        for episode in episodes:
            path = root / f"processing/episode_{episode['episode_index']:06d}.json"
            try:
                reason = json.loads(path.read_text())["reason_code"]
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"无法读取 DAgger 样本原因：{path}") from exc
            if reason not in REASONS:
                raise ValueError(f"DAgger 样本原因不受支持：{path}：{reason}")
            found.add(reason)
        if found & set(reasons):
            if not found <= set(reasons):
                raise ValueError(f"单个 DAgger 数据集包含已选和未选的混合类别，无法安全筛选：{root}")
            result.append(root)
    if not result:
        raise ValueError("所选 DAgger 类别没有匹配的数据")
    return result


def validate_request(request):
    editor.identifier(request["owner"], "负责人")
    values = request["values"]
    editor.identifier(values["exp_name"], "实验名称")
    options = request["bc"]
    reasons = options.get("reasons")
    if reasons is not None and (not isinstance(reasons, list) or not reasons or any(r not in REASONS for r in reasons) or len(set(reasons)) != len(reasons)):
        raise ValueError("请至少选择一种有效的 DAgger 样本类别")
    if options.get("training_method", DEFAULT_METHOD) not in METHODS:
        raise ValueError("未知的 DAgger 训练方式")
    for role in ("demo", "bc"):
        roots = options[role]
        if not isinstance(roots, list) or not roots or any(not isinstance(p, str) or not p.strip() for p in roots):
            raise ValueError("请分别选择示范和 DAgger 数据目录（每行一个）")
        for root in roots:
            if not Path(root).expanduser().is_dir():
                raise ValueError(f"数据目录不存在：{root}")
    if type(options["video_views"]) is not int or options["video_views"] not in (3, 4):
        raise ValueError("请选择三路或四路 RGB")
    for role in ("demo", "bc"):
        weight = options[f"{role}_weight"]
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("示范和 DAgger 采样权重必须是有限正数")
    count = options.get("expected_demo_episodes")
    if count is not None and (type(count) is not int or count <= 0):
        raise ValueError("示范条数应为空（自动统计）或正整数")
    if request.get("wandb_mode") not in ("online", "offline"):
        raise ValueError("请选择 W&B online 或 offline")
    if type(request.get("allow_busy", False)) is not bool:
        raise ValueError("allow_busy 必须是布尔值")
    if type(request.get("stats_batch_size", 512)) is not int or request.get("stats_batch_size", 512) <= 0:
        raise ValueError("统计 batch 必须是正整数")
    if values.get("rtc_max_delay", 0) != 0 or values.get("paper_trial", "none") != "none":
        raise ValueError("DAgger BC 当前只支持普通 π0.5、RTC=0")
    source = editor.source_config(BASELINE)
    tuning = {key: values[key] for key in TUNING if key in values}
    checked = editor.apply_overrides(source, {**editor.config_values(source), **tuning, "exp_name": values["exp_name"]})
    return replace(checked, name=CONFIG_NAME, checkpoint_base_dir=str(common.sharpa_checkpoint_root()))


def prepare_run(directory):
    from openpi.training.bc_finetune import apply_method
    from openpi.training.bc_finetune import configure
    from openpi.training.bc_finetune import inspect_expert
    from openpi.training.bc_finetune import is_base
    from openpi.training.dagger_bc import VERSION
    from openpi.training.dagger_bc import digest
    from openpi.training.dagger_bc import expand_bc_roots
    from openpi.training.dagger_bc import inventory
    from scripts.prepare_sharpa_bc import prepare
    from scripts.prepare_sharpa_bc import publish_new_text
    from scripts.run_training import preflight
    from scripts.training_ui import atomic_json

    state = json.loads((directory / "state.json").read_text())
    request = state["bc_request"]
    validate_request(request)
    options, root = request["bc"], common.repository_root()
    demo = [str(Path(p).expanduser().resolve(strict=True)) for p in options["demo"]]
    reasons = options.get("reasons")
    bc = [str(p) for p in (selected_bc_roots(options["bc"], reasons) if reasons is not None else expand_bc_roots(options["bc"]))]
    sources = [
        {"root": p, "role": role, "files": inventory(Path(p), videos=True)}
        for role, paths in (("demo", demo), ("bc", bc))
        for p in paths
    ]
    count = options.get("expected_demo_episodes")
    if count is None:
        count = sum(json.loads((Path(p) / "meta/info.json").read_text())["total_episodes"] for p in demo)
    key = fingerprint(
        {
            "sources": sources,
            "reasons": sorted(reasons) if reasons is not None else None,
            "version": VERSION,
            "views": options["video_views"],
            "horizon": request["values"]["action_horizon"],
            "expected_demo_episodes": count,
            "implementation": {
                p: digest(root / p) for p in ("src/openpi/training/dagger_bc.py", "scripts/prepare_sharpa_bc.py")
            },
        }
    )
    cache = root / "logs/training_ui/bc_inputs"
    cache.mkdir(parents=True, exist_ok=True)
    # Serialize identical inputs through freezing and statistics. The parent can stop this child even while it waits.
    with (cache / f"{key}.lock").open("a") as lock:
        print("核对数据内容，等待同一数据版本的准备任务…", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = cache / f"{key}.json"
        name = f"bc_{key}"
        owner = request["owner"]
        source_path = root / f"training_configs/experiments/tomato_sharpa/template/{owner}/{name}.py"
        reused = manifest.is_file() and source_path.is_file()
        if not manifest.exists():
            print("冻结当前示范和 DAgger 样本，生成独立数据版本…", flush=True)
            prepare(
                demo=demo,
                bc=bc,
                output=manifest,
                owner=owner,
                experiment=name,
                expected_demo_episodes=count,
                video_views=options["video_views"],
                horizon=request["values"]["action_horizon"],
            )
        record = json.loads(manifest.read_text())
        if [{k: row[k] for k in ("root", "role", "files")} for row in record["sources"]] != sources:
            raise ValueError("准备期间样本发生变化，请等待数据发布完成后重新准备")
        # Another owner may reuse the same immutable manifest without rewriting it.
        if not source_path.exists():
            publish_new_text(
                source_path,
                "from training_configs.experiments.tomato_sharpa.subtasks.sharpa_dagger_bc import build_config as build_bc\n"
                f"\ndef build_config():\n    return build_bc({str(manifest)!r}, expected_sha256={digest(manifest)!r})\n",
            )
        source_module = ".".join(source_path.relative_to(root).with_suffix("").parts)
        config = editor.source_config(source_module)
        method = options.get("training_method", DEFAULT_METHOD)
        params_path = request["values"]["weight_path"]
        audit_path, audit_sha = "", ""
        if not is_base(params_path):
            print("核对已有专家 checkpoint、原 LoRA 与归一化…", flush=True)
            expert = inspect_expert(params_path, apply_method(config, method))
            params_path = expert["params_path"]
            audit_path = str(cache / f"expert_{fingerprint(expert)}.json")
            if not Path(audit_path).exists():
                publish_new_text(Path(audit_path), json.dumps(expert, indent=2))
            audit_sha = digest(audit_path)
        config = configure(config, method, params_path, audit_path, audit_sha)
        values = editor.config_values(config)
        values.update({k: request["values"][k] for k in TUNING if k in request["values"] and k != "weight_path"})
        values["exp_name"] = request["values"]["exp_name"]
        for group in values["sampling_groups"]:
            group["weight"] = options[f"{group['name']}_weight"]
        config = editor.apply_overrides(config, values)
        # Save the selected recipe as a personal module; identity includes data and parameter changes.
        recipe = f"{values['exp_name']}_bc_{fingerprint({'data': key, 'values': values})[:16]}"
        path = source_path.with_name(recipe + ".py")
        source = editor.personal_source(source_module, owner, values)
        if path.exists():
            if path.read_text() != source:
                raise ValueError("已保存的个人配置发生变化，请更换实验名称")
        else:
            publish_new_text(path, source)
        norm = Path(config.data.assets.assets_dir) / config.data.assets.asset_id
        preflight(config, require_norm=False)
        if not norm.exists():
            print(
                "保留专家 checkpoint 原归一化统计…" if audit_path else "计算当前数据版本的联合归一化统计…", flush=True
            )
            config.data.compute_normalization(config, batch_size=request.get("stats_batch_size", 512))
            statistics = "已保留专家原统计" if audit_path else "已重新计算"
        else:
            statistics = "已验证，可复用"
        audit = preflight(config)
        editor.source_config(source_module)  # Also reject samples changed during statistics computation.
        print(f"数据与统计准备完成：{statistics}；尚未启动训练", flush=True)
        result = {
            "module": ".".join(path.relative_to(root).with_suffix("").parts),
            "config_path": str(path),
            "config_sha256": digest(path),
            "values": editor.config_values(config),
            "checkpoint_dir": str(config.checkpoint_dir),
            "manifest": str(manifest),
            "input_fingerprint": key,
            "selected_reasons": sorted(reasons) if reasons is not None else None,
            "reused_inputs": reused,
            "norm_dir": str(norm),
            "statistics": statistics,
            "training_method": method,
            "initialization": audit_path or "pi05_base",
            "data": audit,
        }
        atomic_json(directory / "bc_result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-directory", required=True, type=Path)
    print(json.dumps(prepare_run(parser.parse_args().job_directory), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
