# ruff: noqa: RUF001
"""Loopback-only training dashboard and detached job supervisor (no extra dependencies)."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
import traceback
from urllib.parse import parse_qs
from urllib.parse import urlsplit
import uuid
from zoneinfo import ZoneInfo

from training_configs import common

TERMINAL = {"completed", "failed", "stopped", "interrupted"}
CHILDREN = []


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def ui_root():
    return common.repository_root() / "logs/training_ui"


def atomic_json(path, value):
    from openpi.shared.local_storage import atomic_write_json

    atomic_write_json(path, value)


@contextmanager
def submit_lock():
    ui_root().mkdir(parents=True, exist_ok=True)
    with (ui_root() / ".submit.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def job_directory(job_id):
    if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
        raise ValueError("无效的任务 ID")
    return ui_root() / job_id


def process_identity(pid):
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(") ", 1)[1].split()
        return None if text[0] == "Z" else text[19]
    except (OSError, ValueError, IndexError):
        return None


def attach_cli_job(manifest_path, console_path, pid):
    """Register an existing CLI run for read-only monitoring; never spawn training."""
    root = common.repository_root().resolve()
    manifest_path, console_path = Path(manifest_path).resolve(), Path(console_path).resolve()
    for path in (manifest_path, console_path):
        if not path.is_relative_to(root / "logs") or not path.is_file():
            raise ValueError("CLI manifest and console must be existing repository logs")
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]["fields"]
    identity = process_identity(pid)
    command = Path(f"/proc/{int(pid)}/cmdline").read_bytes().split(b"\0")
    if not identity or b"scripts.run_training" not in command or config["exp_name"].encode() not in command:
        raise ValueError("PID must identify the existing matching CLI training process")
    if str(manifest_path) not in console_path.read_text(errors="replace"):
        raise ValueError("Console does not belong to this run manifest")
    job_id = uuid.uuid5(uuid.NAMESPACE_URL, str(manifest_path)).hex
    directory = job_directory(job_id)
    with submit_lock():
        if directory.exists():
            existing = read_job(job_id)
            if existing.get("external_manifest") != str(manifest_path):
                raise ValueError("Conflicting UI attachment")
            return existing
        directory.mkdir()
        (directory / "console.log").symlink_to(console_path)
        try:
            created_at = (
                datetime.strptime(manifest["started_at"], "%Y%m%d_%H%M%S_%f")
                .replace(tzinfo=ZoneInfo("Asia/Shanghai"))
                .isoformat(timespec="seconds")
            )
        except ValueError:
            created_at = manifest["started_at"]
        source = manifest.get("experiment_source", {})
        config_path = source.get("original_path", "") if isinstance(source, dict) else source
        state = {
            "id": job_id,
            "host": socket.gethostname(),
            "status": "running",
            "stage": "训练中 · CLI只读",
            "created_at": created_at,
            "updated_at": now(),
            "exp_name": config["exp_name"],
            "checkpoint_dir": manifest["checkpoint_dir"],
            "config_path": config_path,
            "resolved_config": manifest["config"],
            "external_manifest": str(manifest_path),
            "child_pid": int(pid),
            "child_start": identity,
            "read_only": True,
        }
        atomic_json(directory / "state.json", state)
    return state


def external_job_state(state):
    manifest = json.loads(Path(state["external_manifest"]).read_text())
    status = manifest.get("status")
    if status == "training_completed":
        status, stage = "completed", "训练完成 · CLI只读"
    elif status == "failed":
        status, stage = "failed", "训练失败 · CLI只读"
    elif state.get("host") == socket.gethostname() and process_identity(state["child_pid"]) == state["child_start"]:
        status, stage = "running", "训练中 · CLI只读"
    else:
        status, stage = "interrupted", "CLI进程已退出，请检查日志"
    config = manifest["config"]["fields"]
    return {
        **state,
        "status": status,
        "stage": f"{stage} · batch{config['batch_size']} · {config['num_train_steps']}步",
        "updated_at": now(),
    }


def read_job(job_id):
    path = job_directory(job_id) / "state.json"
    state = json.loads(path.read_text())
    if state.get("external_manifest"):
        return external_job_state(state)
    if (
        state["status"] not in TERMINAL
        and state.get("host") == socket.gethostname()
        and state.get("worker_start")
        and process_identity(state["worker_pid"]) != state["worker_start"]
    ):
        child_alive = state.get("child_start") and process_identity(state.get("child_pid")) == state["child_start"]
        state = {
            **state,
            "status": "orphaned" if child_alive else "interrupted",
            "error": "管理进程已退出，训练子进程仍在运行" if child_alive else "后台进程已退出；查看日志后可续训",
            "updated_at": now(),
        }
    return state


def jobs():
    records = [read_job(path.parent.name) for path in ui_root().glob("*/state.json")]
    return sorted(records, key=lambda row: row["created_at"], reverse=True)


def gpu_inventory():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"gpus": [], "error": f"读取 nvidia-smi 失败: {error}"}
    gpus = []
    for row in csv.reader(result.stdout.splitlines()):
        index, device_uuid, name, total, used, util = (v.strip() for v in row)

        def number(value):
            try:
                return int(value)
            except ValueError:
                return None

        gpus.append(
            {
                "index": index,
                "uuid": device_uuid,
                "name": name,
                "total_mb": number(total),
                "used_mb": number(used),
                "utilization": number(util),
            }
        )
    return {"gpus": gpus, "error": None}


def validate_devices(selected, config):
    if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected):
        raise ValueError("请选择至少一张 GPU，不能重复")
    inventory = gpu_inventory()
    available = {gpu["uuid"]: gpu for gpu in inventory["gpus"]}
    if any(device not in available for device in selected):
        raise ValueError(inventory["error"] or "选中的 GPU 已不可用，请刷新 GPU 列表")
    if config.batch_size % len(selected) or len(selected) % config.fsdp_devices:
        raise ValueError("batch_size 必须能被 GPU 数量整除；GPU 数量必须能被 fsdp_devices 整除")


def gpu_blocker(selected):
    """Fail closed on missing devices, unavailable counters or an unreadable process list."""
    try:
        inventory = gpu_inventory()
        available = {gpu["uuid"]: gpu for gpu in inventory["gpus"]}
        if inventory["error"] or not set(selected) <= available.keys():
            return "无法确认所选 GPU 状态，等待重试"
        devices = [available[key] for key in selected]
        if any(gpu["used_mb"] is None or gpu["utilization"] is None for gpu in devices):
            return "显存或利用率未知，等待重试"
        busy = [gpu["index"] for gpu in devices if gpu["used_mb"] > 1024 or gpu["utilization"] > 5]
        if busy:
            return "仍在使用的 GPU " + ", ".join(busy)
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        for row in csv.reader(result.stdout.splitlines()):
            if not row:
                continue
            device, pid = (v.strip() for v in row)
            if device not in available or not pid.isdigit():
                return "无法识别 GPU 计算进程，等待重试"
            if device in selected:
                return f"GPU {available[device]['index']} 仍有计算进程"
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        return "GPU 查询失败，等待重试"
    return None


def earlier_job(state):
    # Tickets are assigned under submit_lock before publishing the worker. Older
    # supervisors without a ticket keep their reservation until they finish.
    for other in jobs():
        if other["id"] == state["id"] or other["status"] in TERMINAL or other["host"] != state["host"]:
            continue
        if not set(state["gpus"]).intersection(other.get("gpus", [])):
            continue
        if (other.get("queue_ticket", 0), other["id"]) < (state.get("queue_ticket", 0), state["id"]):
            return other["exp_name"]
    return None


def wait_for_gpus(directory, state):
    consecutive = 0
    state.pop("child_pid", None)
    state.pop("child_start", None)
    while True:
        if (directory / "stop").exists():
            raise StopRequestedError
        previous = earlier_job(state)
        reason = f"等待前序任务 {previous}" if previous else gpu_blocker(state["gpus"])
        consecutive = 0 if reason else consecutive + 1
        if consecutive == 3:
            return
        stage = reason or f"所选 GPU 全部空闲，连续确认 {consecutive}/3"
        if state["stage"] != stage:
            state.update(status="waiting_gpu", stage=stage, updated_at=now())
            atomic_json(directory / "state.json", state)
            print(f"[{now()}] 排队中 · {stage}", flush=True)
        for _ in range(10):
            if (directory / "stop").exists():
                raise StopRequestedError
            time.sleep(1)


def build_request(request):
    from scripts import training_ui_config as config_ui

    module, owner, values = request["baseline"], request["owner"], request["values"]
    config = config_ui.apply_overrides(config_ui.source_config(module), values)
    path = config_ui.source_path(module)
    if request.get("source_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != request["source_sha256"]:
        raise ValueError("来源配置已修改，请重新选择并核对参数")
    if config_ui.changed_parameters(module, values):
        path = config_ui.personal_path(module, owner, config.exp_name)
    if request.get("wandb_mode") not in ("online", "offline"):
        raise ValueError("请选择 W&B online 或 offline")
    if type(request.get("auto_norm", True)) is not bool:
        raise ValueError("auto_norm 必须是布尔值")
    stats_batch = request.get("stats_batch_size", 512)
    if type(stats_batch) is not int or stats_batch <= 0:
        raise ValueError("统计 batch 必须是正整数")
    return config, path


def preview(request, *, check_data=False):
    from openpi.training.reproducibility import serialize_config
    from scripts import training_ui_config as config_ui
    from scripts.run_training import preflight

    config, path = build_request(request)
    result = {
        "config_path": str(path),
        "creates_config": bool(config_ui.changed_parameters(request["baseline"], request["values"])),
        "changed_parameters": config_ui.changed_parameters(request["baseline"], request["values"]),
        "checkpoint_dir": str(config.checkpoint_dir),
        "norm_dir": str(Path(config.data.assets.assets_dir) / config.data.assets.asset_id),
        "config": json.loads(serialize_config(config)),
    }
    if check_data:
        result["data"] = preflight(config, require_norm=False)
        norm = Path(result["norm_dir"])
        if (norm / "norm_stats.json").is_file():
            result["data"] = preflight(config)
            result["statistics"] = "已验证，可复用"
        elif norm.exists():
            raise ValueError(f"统计目录已存在但不完整，请选一个新的 asset_id: {norm}")
        else:
            result["statistics"] = (
                "缺少统计，启动时自动计算" if request.get("auto_norm", True) else "缺少统计，启动会失败"
            )
    return result


def launch_worker(state):
    directory = job_directory(state["id"])
    directory.mkdir(parents=True, exist_ok=True)
    try:
        return spawn_worker(directory, state)
    except OSError as error:
        state.update(status="failed", error=str(error))
        atomic_json(directory / "state.json", state)
        raise


def spawn_worker(directory, state):
    if "values" in state:
        atomic_json(
            directory / "run.json",
            {
                "module": state["module"],
                "config_sha256": state["config_sha256"],
                "values": state["values"],
            },
        )
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    with (directory / "console.log").open("ab", buffering=0) as stream:
        child = subprocess.Popen(
            [
                "bash",
                str(common.repository_root() / "scripts/python.sh"),
                "-u",
                "-m",
                "scripts.training_ui",
                "--worker",
                state["id"],
            ],
            cwd=common.repository_root(),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    state.update(worker_pid=child.pid, worker_start=process_identity(child.pid))
    if state["worker_start"] is None:
        raise OSError("后台进程启动失败，请查看 console.log")
    atomic_json(directory / "state.json", state)
    CHILDREN.append(child)
    # Reap completed children while retaining supervision when the UI itself is closed.
    CHILDREN[:] = [process for process in CHILDREN if process.poll() is None]
    (directory / "ready").touch()
    return state


def start_job(request):
    from openpi.training.reproducibility import serialize_config
    from scripts import training_ui_config as config_ui

    config, path = build_request(request)
    metadata = config.policy_metadata
    if metadata.get("subtask_variant") == "in_hand_b_coarse" and not metadata.get("bundle_sha256"):
        raise FileNotFoundError("请准备 204 条四路训练包并设置 PI05_IN_HAND204_BUNDLE")
    with submit_lock():
        validate_devices(request.get("gpus"), config)
        if any(job["status"] not in TERMINAL and job["checkpoint_dir"] == str(config.checkpoint_dir) for job in jobs()):
            raise ValueError("同一实验已有任务正在运行，请更换实验名称")
        if config.checkpoint_dir.exists():
            raise ValueError("实验 checkpoint 已存在；请换实验名，或从任务记录续训")
        creates_config = bool(config_ui.changed_parameters(request["baseline"], request["values"]))
        if creates_config:
            source = config_ui.personal_source(request["baseline"], request["owner"], request["values"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as stream:
                stream.write(source)
        else:
            source = path.read_text()
        module = ".".join(path.relative_to(common.repository_root()).with_suffix("").parts)
        state = {
            "id": uuid.uuid4().hex,
            "host": socket.gethostname(),
            "status": "queued",
            "queue_ticket": time.monotonic_ns(),
            "stage": "等待数据校验",
            "created_at": now(),
            "updated_at": now(),
            "baseline": request["baseline"],
            "creates_config": creates_config,
            "values": config_ui.config_values(config),
            "resolved_config": json.loads(serialize_config(config)),
            "owner": request["owner"],
            "exp_name": config.exp_name,
            "module": module,
            "config_path": str(path),
            "config_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "checkpoint_dir": str(config.checkpoint_dir),
            "gpus": request["gpus"],
            "wandb_mode": request["wandb_mode"],
            "auto_norm": request.get("auto_norm", True),
            "stats_batch_size": request.get("stats_batch_size", 512),
            "resume": False,
        }
        return launch_worker(state)


def start_bc_job(request, *, prepare_only=False):
    from scripts.training_ui_bc import validate_request

    config = validate_request(request)
    with submit_lock():
        if not prepare_only:
            validate_devices(request.get("gpus"), config)
            if config.checkpoint_dir.exists():
                raise ValueError("实验 checkpoint 已存在；请换实验名，或从任务记录续训")
        if any(job["status"] not in TERMINAL and job["checkpoint_dir"] == str(config.checkpoint_dir) for job in jobs()):
            raise ValueError("同一实验已有任务正在运行，请更换实验名称")
        state = {
            "id": uuid.uuid4().hex,
            "host": socket.gethostname(),
            "status": "queued",
            "queue_ticket": time.monotonic_ns(),
            "stage": "等待冻结示范与 DAgger 数据",
            "created_at": now(),
            "updated_at": now(),
            "bc_request": request,
            "prepare_only": prepare_only,
            "owner": request["owner"],
            "exp_name": config.exp_name,
            "config_path": "数据准备后自动生成",
            "checkpoint_dir": str(config.checkpoint_dir),
            "gpus": [] if prepare_only else request["gpus"],
            "wandb_mode": request["wandb_mode"],
            "auto_norm": True,
            "stats_batch_size": request.get("stats_batch_size", 512),
            "resume": False,
        }
        return launch_worker(state)


def resume_job(request):
    with submit_lock():
        original = read_job(request["id"])
        if original.get("read_only"):
            raise ValueError("CLI接入任务仅供查看，请使用原CLI入口续训")
        if original.get("bc_request") and (original.get("prepare_only") or "module" not in original):
            raise ValueError("请在示范＋DAgger入口重新准备，自动检查当前样本变化")
        if original.get("host") != socket.gethostname():
            raise ValueError("请在原训练服务器的 UI 中恢复任务")
        if original["status"] not in TERMINAL or original["status"] == "completed":
            raise ValueError("只能重试失败、停止或中断的任务")
        path = Path(original["config_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != original["config_sha256"]:
            raise ValueError("配置文件已修改，不能直接续训；请新建实验")
        config = job_config(original)
        if any(job["status"] not in TERMINAL and job["checkpoint_dir"] == original["checkpoint_dir"] for job in jobs()):
            raise ValueError("同一实验已有任务正在运行")
        selected = request.get("gpus", original["gpus"])
        validate_devices(selected, config)
        # A failed preflight has no checkpoint: retry from scratch. Existing checkpoints use strict resume.
        resume = Path(original["checkpoint_dir"]).exists()
        if resume and not any(
            path.is_dir() and path.name.isdigit() for path in Path(original["checkpoint_dir"]).iterdir()
        ):
            raise ValueError("实验目录已创建但尚无 checkpoint，请使用新的实验名称启动")
        state = {
            **original,
            "id": uuid.uuid4().hex,
            "status": "queued",
            "queue_ticket": time.monotonic_ns(),
            "stage": "准备恢复" if resume else "准备重试",
            "created_at": now(),
            "updated_at": now(),
            "resume": resume,
            "gpus": selected,
            "parent_job": original["id"],
        }
        for key in ("error", "worker_pid", "worker_start", "child_pid", "child_start", "returncode"):
            state.pop(key, None)
        return launch_worker(state)


def stop_job(job_id):
    state = read_job(job_id)
    if state.get("read_only"):
        raise ValueError("CLI接入任务仅供查看，不由UI接管进程")
    if state.get("host") != socket.gethostname():
        raise ValueError("请在原训练服务器的 UI 中停止任务")
    if state["status"] in TERMINAL:
        raise ValueError("该任务已结束")
    # Only the recorded, still-identical process group from this job may be signalled.
    if (
        state["status"] == "orphaned"
        and process_identity(state["child_pid"]) == state["child_start"]
        and os.getpgid(state["child_pid"]) == state["child_pid"]
    ):
        os.killpg(state["child_pid"], signal.SIGTERM)
    (job_directory(job_id) / "stop").touch()
    return {"message": "已请求停止；保留已有 checkpoint，不保证保存当前尚未完成的步数"}


class StopRequestedError(Exception):
    pass


class GpuBusyError(Exception):
    pass


def run_stage(directory, state, label, command, env):
    state.update(status="running", stage=label, updated_at=now())
    atomic_json(directory / "state.json", state)
    if (directory / "stop").exists():
        raise StopRequestedError
    print(f"\n[{now()}] {label}", flush=True)
    if env.get("JAX_PLATFORMS") == "cpu":
        # Leave CPU priority and BLAS capacity for active trainers during preparation.
        command = ["nice", "-n", "10", *command]
        env = {**env, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    child = subprocess.Popen(
        command, cwd=common.repository_root(), env=env, stdin=subprocess.DEVNULL, start_new_session=True
    )
    state.update(child_pid=child.pid, child_start=process_identity(child.pid))
    atomic_json(directory / "state.json", state)
    try:
        while child.poll() is None:
            if (directory / "stop").exists():
                raise StopRequestedError
            time.sleep(0.3)
        if child.returncode == 75 and (directory / "gpu-retry").is_file():
            (directory / "gpu-retry").unlink()
            raise GpuBusyError
        if child.returncode:
            raise RuntimeError(f"{label}失败，退出码 {child.returncode}；请查看下方日志")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def job_overrides(state):
    if "values" not in state:  # Older UI records remain usable.
        return []
    return ["--ui-run", str(job_directory(state["id"]) / "run.json")]


def job_config(state):
    from scripts.run_training import resolve_experiment

    return resolve_experiment(state["module"], job_overrides(state))


def prepare_input_environment(config):
    """Bind the selected experiment's optional RGB cache in this worker."""
    from openpi.training.current_rgb import CurrentRgbView

    metadata = config.policy_metadata or {}
    report = metadata.get("input_acceptance_report")
    if report:
        from scripts.tomato_in_hand204_run import checked_config

        bundle = Path(metadata["dataset_root"]).parent
        cache = Path(metadata["rgb_frame_cache"])
        checked_config(bundle, cache, Path(report))
    else:
        os.environ.pop("PI05_INPUT_EXECUTION_MIGRATION", None)
        cache = None
        if (
            metadata.get("subtask_variant") == "in_hand_b_coarse" or metadata.get("task_profile") == "truss_in_hand"
        ) and (isinstance(config.data.base_config, CurrentRgbView)):
            root = os.environ.get("PI05_RGB_FRAME_CACHE") or metadata.get("rgb_frame_cache")
            if root and (Path(root).expanduser() / "manifest.json").is_file():
                cache = Path(root).expanduser().resolve()
        if cache is None:
            os.environ.pop("PI05_RGB_FRAME_CACHE", None)
        else:
            os.environ["PI05_RGB_FRAME_CACHE"] = str(cache)
            print(f"RGB cache candidate: {cache}; incompatible streams use source video", flush=True)


def worker(job_id):
    directory = job_directory(job_id)
    # The creator publishes the PID before releasing this handshake.
    for _ in range(100):
        if (directory / "ready").exists():
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("UI 未完成任务登记")
    state = read_job(job_id)

    def stop_signal(_signum, _frame):
        (directory / "stop").touch()

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    try:
        if state.get("bc_request") and not state["resume"]:
            cpu_env = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
            run_stage(
                directory,
                state,
                "冻结数据、生成配置与归一化统计",
                [
                    "bash",
                    str(common.repository_root() / "scripts/python.sh"),
                    "-u",
                    "-m",
                    "scripts.training_ui_bc",
                    "--job-directory",
                    str(directory),
                ],
                cpu_env,
            )
            state.update(json.loads((directory / "bc_result.json").read_text()))
            atomic_json(
                directory / "run.json",
                {"module": state["module"], "config_sha256": state["config_sha256"], "values": state["values"]},
            )
            atomic_json(directory / "state.json", state)
            if state.get("prepare_only"):
                state.update(status="completed", stage="数据与统计准备完成，未启动训练")
                return
        path = Path(state["config_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != state["config_sha256"]:
            raise ValueError("保存后配置被修改，请新建实验")
        config = job_config(state)
        overrides = job_overrides(state)
        prepare_input_environment(config)
        python = ["bash", str(common.repository_root() / "scripts/python.sh"), "-u", "-m"]
        cpu_env = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
        # Metadata validation is in a separate process so stop remains responsive.
        run_stage(
            directory,
            state,
            "校验数据",
            [*python, "scripts.training_ui", "--validate-module", state["module"], *overrides],
            cpu_env,
        )
        norm = Path(config.data.assets.assets_dir) / config.data.assets.asset_id
        if not (norm / "norm_stats.json").is_file():
            if not state["auto_norm"] or state["resume"]:
                raise ValueError("缺少归一化统计；续训不能重新生成统计")
            run_stage(
                directory,
                state,
                "计算归一化统计",
                [
                    *python,
                    "scripts.compute_experiment_norm",
                    state["module"],
                    *overrides,
                    "--stats-batch-size",
                    str(state["stats_batch_size"]),
                ],
                cpu_env,
            )
        run_stage(
            directory,
            state,
            "核对数据与统计",
            [*python, "scripts.run_training", state["module"], *overrides, "--check"],
            cpu_env,
        )
        from scripts.training_environment import CUDA_SETTINGS
        from scripts.training_environment import cuda_environment

        env = cuda_environment(state["gpus"])
        state["training_environment"] = {key: env[key] for key in (*CUDA_SETTINGS, "CUDA_VISIBLE_DEVICES")}
        env["PI05_UI_QUEUE_JOB"] = job_id
        command = [*python, "scripts.run_training", state["module"], *overrides, "--wandb-mode", state["wandb_mode"]]
        if state["resume"]:
            command.append("--resume")
        while True:
            wait_for_gpus(directory, state)
            if hashlib.sha256(path.read_bytes()).hexdigest() != state["config_sha256"]:
                raise ValueError("准备或排队过程中配置被修改，请新建实验")
            if not state["resume"] and Path(state["checkpoint_dir"]).exists():
                raise ValueError("排队期间已出现同名 checkpoint，请更换实验名称")
            try:
                run_stage(directory, state, "训练中", command, env)
            except GpuBusyError:
                print("训练前复查发现 GPU 不可用，重新排队", flush=True)
            else:
                break
        state.update(status="completed", stage="训练完成")
    except StopRequestedError:
        state.update(status="stopped", stage="已停止")
    except Exception as error:
        traceback.print_exc()
        state.update(status="failed", error=str(error))
    finally:
        state["updated_at"] = now()
        atomic_json(directory / "state.json", state)


def browse(path):
    directory = Path(path or common.repository_root()).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError("目录不存在或不可访问，请填写训练服务器上的路径")
    entries = [
        {"name": child.name, "path": str(child)}
        for child in sorted(directory.iterdir(), key=lambda item: item.name.lower())
        if not child.name.startswith(".") and child.is_dir() and os.access(child, os.R_OK | os.X_OK)
    ]
    return {
        "path": str(directory),
        "parent": str(directory.parent),
        "entries": entries[:500],
        "truncated": len(entries) > 500,
    }


def detect_sampling_groups(request):
    from scripts import training_ui_config as config_ui
    from scripts.training_ui_groups import detect_bundle_groups
    from scripts.training_ui_groups import detect_groups

    config = config_ui.source_config(request["baseline"])
    if getattr(config.data.base_config, "task_view", None) is not None:
        raise ValueError("当前配置有任务或阶段筛选，请按有效训练 episode 手动填写分组；自动读取目前用于全数据训练")
    roots = request.get("dataset_roots", [request["dataset_root"]])
    trial = request.get("paper_trial", config_ui.selected_trial(config))
    if trial not in ("none", "t1", "t2", "t3"):
        raise ValueError("未知的归一化与噪声组合")
    horizon = request.get("action_horizon", config.model.action_horizon) if trial != "none" else None
    if trial != "none" and (type(horizon) is not int or horizon < 1):
        raise ValueError("动作 horizon 必须是正整数")
    if config.policy_metadata.get("subtask_variant") == "in_hand_b_coarse":
        root = config.data.lerobot_datasets[0].root
        if [Path(path).expanduser().resolve() for path in roots] != [Path(root).resolve()]:
            raise ValueError("请使用已冻结的 204 条训练包读取 A/B 分组")
        return detect_bundle_groups(
            root,
            config.policy_metadata["bundle_sha256"],
            horizon=horizon or 1,
        )
    if len(roots) > 1:
        from scripts.training_ui_datasets import dataset_groups

        return dataset_groups(roots, horizon=horizon)
    if horizon is not None:
        return detect_groups(request["dataset_root"], horizon=horizon)
    return detect_groups(request["dataset_root"])


def handler_class(token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *args):
            pass  # Do not log the session URL or credentials.

        def reply(self, value, status=200, content_type="application/json; charset=utf-8"):
            body = (
                value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def authenticated(self):
            return secrets.compare_digest(self.headers.get("X-Training-Token", ""), token)

        def do_GET(self):  # noqa: N802
            url = urlsplit(self.path)
            static = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
            }
            if url.path in static:
                filename, kind = static[url.path]
                return self.reply(
                    (Path(__file__).parent / "training_ui_web" / filename).read_bytes(), content_type=kind
                )
            if not self.authenticated():
                return self.reply({"error": "请使用启动终端中带 token 的完整地址打开页面"}, 403)
            try:
                from scripts import training_ui_config as config_ui

                query = {key: value[0] for key, value in parse_qs(url.query).items()}
                if url.path == "/api/baselines":
                    tomato_sources = {entry["id"] for entry in config_ui.experiment_catalog()}
                    tomato = config_ui.DEFAULT_AB_MODULE if config_ui.DEFAULT_AB_MODULE in tomato_sources else None
                    default = os.environ.get("PI05_UI_DEFAULT_BASELINE")
                    value = {
                        "baselines": config_ui.experiment_catalog(),
                        "personal": config_ui.personal_catalog(),
                        "gpu_queue": True,
                        "repository": str(common.repository_root()),
                        "python": sys.executable,
                        "host": socket.gethostname(),
                        "server_label": os.environ.get("PI05_UI_SERVER_LABEL", socket.gethostname()),
                        "tomato_baseline": tomato,
                        "default_baseline": default or tomato,
                    }
                elif url.path == "/api/baseline":
                    value = config_ui.defaults(query["id"])
                elif url.path == "/api/gpus":
                    value = gpu_inventory()
                elif url.path == "/api/browse":
                    value = browse(query.get("path"))
                elif url.path == "/api/jobs":
                    value = jobs()
                elif url.path == "/api/job":
                    value = read_job(query["id"])
                    path = job_directory(query["id"]) / "console.log"
                    with path.open("rb") as stream:
                        stream.seek(max(0, path.stat().st_size - 64 * 1024))
                        value["log"] = stream.read().decode(errors="replace")
                else:
                    return self.reply({"error": "接口不存在"}, 404)
                return self.reply(value)
            except (ValueError, KeyError, TypeError, OSError) as error:
                return self.reply({"error": str(error)}, 400)

        def do_POST(self):  # noqa: N802
            if not self.authenticated() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.reply({"error": "未授权或请求格式不正确"}, 403)
            try:
                from scripts import training_ui_config as config_ui

                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    raise ValueError("请求大小无效")
                request = json.loads(self.rfile.read(length))
                path = urlsplit(self.path).path
                if path in ("/api/bc/prepare", "/api/bc/start"):
                    result = start_bc_job(request, prepare_only=path.endswith("/prepare"))
                elif path == "/api/dataset-release":
                    result = config_ui.defaults(request["id"], dataset_manifest=request["path"])
                elif path == "/api/preview":
                    result = preview(request)
                elif path == "/api/sampling-groups":
                    result = detect_sampling_groups(request)
                elif path == "/api/discover-datasets":
                    from scripts.training_ui_datasets import discover_datasets

                    result = discover_datasets(request["roots"])
                elif path == "/api/check":
                    result = preview(request, check_data=True)
                elif path == "/api/start":
                    result = start_job(request)
                elif path == "/api/resume":
                    result = resume_job(request)
                elif path == "/api/stop":
                    result = stop_job(request["id"])
                else:
                    return self.reply({"error": "接口不存在"}, 404)
                return self.reply(result)
            except Exception as error:
                return self.reply({"error": str(error)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--validate-module", help=argparse.SUPPRESS)
    parser.add_argument("--ui-run", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--attach-manifest", type=Path)
    parser.add_argument("--attach-console", type=Path)
    parser.add_argument("--attach-pid", type=int)
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    common.configure_environment()
    if args.attach_manifest:
        if args.attach_console is None or args.attach_pid is None:
            parser.error("CLI接入需要 --attach-console 和 --attach-pid")
        print(
            json.dumps(attach_cli_job(args.attach_manifest, args.attach_console, args.attach_pid), ensure_ascii=False)
        )
        return
    if args.worker:
        worker(args.worker)
        return
    if args.validate_module:
        from scripts.run_training import preflight
        from scripts.run_training import resolve_experiment

        print(
            json.dumps(
                preflight(
                    resolve_experiment(args.validate_module, ["--ui-run", str(args.ui_run)] if args.ui_run else []),
                    require_norm=False,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    token = secrets.token_urlsafe(32)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_class(token))
    server.daemon_threads = True
    print(f"训练 UI：http://127.0.0.1:{server.server_port}/#token={token}", flush=True)
    print(
        "远程使用时，用 VS Code 转发端口，或在本地运行 ssh -N -L 本地端口:127.0.0.1:服务端口 服务器。打开带 token 的地址。",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
