"""Exercise UI config persistence, job isolation and process control without GPU training."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request
from urllib.request import urlopen

import numpy as np
import pytest

from openpi import transforms
from scripts import run_training
from scripts import training_ui as ui
from scripts import training_ui_config as editor
from training_configs import common

REAL_LAUNCH_WORKER = ui.launch_worker
BASE = "training_configs.experiments.tomato_wuji.baseline.tomato_fr3_lora_v1"


@pytest.mark.parametrize("entry", editor.baseline_catalog(), ids=lambda entry: entry["id"].split(".")[-1])
def test_all_baseline_defaults_roundtrip_and_personal_snapshot(entry):
    module = entry["id"]
    baseline = editor.baseline_config(module)
    assert baseline.weight_loader.params_path == (
        "/mnt/data/train_platform/weights/pi05/pi05_base/params"
        if baseline.policy_metadata.get("algorithm") in ("flash", "flash_reference")
        else common.SERVER_BASE_PARAMS
    )
    values = editor.defaults(module)["values"]
    restored = editor.apply_overrides(baseline, values)
    assert restored == baseline
    values = {**values, "exp_name": "alice_ui_trial", "batch_size": 4, "peak_lr": 1e-5}
    scope = {}
    exec(compile(editor.personal_source(module, "alice", values), "personal.py", "exec"), scope)
    saved = scope["build_config"]()
    assert saved.exp_name == "alice_ui_trial"
    assert saved.batch_size == 4
    assert saved.lr_schedule.peak_lr == 1e-5
    assert saved.model == baseline.model
    assert saved.freeze_filter == baseline.freeze_filter
    assert saved.data.base_config == baseline.data.base_config
    assert saved.policy_metadata["ui_baseline"] == module
    assert editor.baseline_config(module) == baseline


@pytest.mark.parametrize(
    "change",
    [
        {"batch_size": True},
        {"batch_size": 0},
        {"num_workers": -1},
        {"peak_lr": float("nan")},
        {"decay_steps": 1000},
        {"action_horizon": 0},
        {"rtc_max_delay": -1},
        {"rtc_max_delay": 50},
        {"rtc_max_delay": True},
        {"rtc_max_delay": 1.5},
        {"exp_name": "../escape"},
        {"asset_id": "../escape"},
        {"asset_id": "/escape"},
        {"sources": []},
        {"model": "unknown"},
        {"save_before_step": 100},
    ],
)
def test_invalid_edits_fail_before_saving(change):
    values = {**editor.defaults(BASE)["values"], **change}
    with pytest.raises((ValueError, TypeError)):
        editor.apply_overrides(editor.baseline_config(BASE), values)


@pytest.mark.parametrize(
    "entry", [e for e in editor.baseline_catalog() if "fullft" in e["id"] and ".flash." not in e["id"]]
)
def test_rtc_fullft_ui_and_cli_preserve_dataset_and_trainable_scope(entry):
    module = entry["id"]
    baseline = editor.baseline_config(module)
    values = {**editor.defaults(module)["values"], "rtc_max_delay": 10, "exp_name": "rtc_fullft_test"}
    assert editor.changed_parameters(module, values) == ["rtc_max_delay"]
    scope = {}
    exec(compile(editor.personal_source(module, "alice", values), "personal.py", "exec"), scope)
    saved = scope["build_config"]()
    assert saved.model.rtc_max_delay == 10
    assert saved.freeze_filter == baseline.freeze_filter
    assert saved.data == baseline.data  # Includes normalization assets and English prompt handling.
    assert saved.checkpoint_dir != baseline.checkpoint_dir
    assert editor.baseline_config(module).model.rtc_max_delay == 0
    resolved = run_training.resolve_experiment(module, ["--model.rtc-max-delay", "10", "--exp-name", "rtc_cli"])
    assert resolved.model.rtc_max_delay == 10
    run_training.validate_config(resolved)
    legacy = {key: value for key, value in editor.defaults(module)["values"].items() if key != "rtc_max_delay"}
    assert editor.apply_overrides(baseline, legacy) == baseline


@pytest.mark.parametrize(("task", "dimension", "second_arm"), [("tomato_wuji", 54, 27), ("tomato_sharpa", 58, 29)])
@pytest.mark.parametrize("method", ["lora", "fullft"])
def test_ui_delta_selection_preserves_arm_and_hand_semantics(task, dimension, second_arm, method):
    module = next(entry["id"] for entry in editor.baseline_catalog() if entry["task"] == task and method in entry["id"])
    original = editor.baseline_config(module)
    defaults = editor.defaults(module)
    assert defaults["protocol"]["actions"] == "absolute"
    assert defaults["protocol"]["delta_available"]
    values = {**defaults["values"], "action_semantics": "delta", "asset_id": "ui_delta_test"}
    assert editor.changed_parameters(module, values) == ["action_semantics"]
    config = editor.apply_overrides(original, values)
    assert config.data.extra_delta_transform
    assert "delta" in config.name
    assert "absolute" not in config.name
    assert config.policy_metadata["training_action_semantics"] == "delta_arm_joint_target_absolute_hand"
    assert config.data.assets.asset_id == "ui_delta_test"
    _, vectors = config.data.create_vector_transforms(config.model)
    assert isinstance(vectors.inputs[-1], transforms.DeltaActions)
    assert isinstance(vectors.outputs[0], transforms.AbsoluteActions)
    state = np.arange(dimension, dtype=np.float32)
    absolute = np.stack((state + 2, state + 3))
    delta = vectors.inputs[-1]({"state": state, "actions": absolute.copy()})["actions"]
    for start in (0, second_arm):
        np.testing.assert_allclose(delta[:, start : start + 7], [[2] * 7, [3] * 7])
    np.testing.assert_allclose(delta[:, 7:second_arm], absolute[:, 7:second_arm])
    np.testing.assert_allclose(delta[:, second_arm + 7 :], absolute[:, second_arm + 7 :])
    restored = vectors.outputs[0]({"state": state, "actions": delta.copy()})["actions"]
    np.testing.assert_allclose(restored, absolute)
    scope = {}
    exec(compile(editor.personal_source(module, "alice", values), "personal.py", "exec"), scope)
    saved = scope["build_config"]()
    assert saved.data == config.data
    assert saved.name == config.name
    assert saved.policy_metadata["training_action_semantics"] == config.policy_metadata["training_action_semantics"]
    assert editor.baseline_config(module) == original


def test_ui_delta_rejects_old_stats_and_unsupported_tasks():
    baseline = editor.baseline_config(BASE)
    values = editor.defaults(BASE)["values"]
    with pytest.raises(ValueError, match="新的 asset_id"):
        editor.apply_overrides(baseline, {**values, "action_semantics": "delta"})
    with pytest.raises(ValueError, match="只能选择"):
        editor.apply_overrides(baseline, {**values, "action_semantics": "unknown"})
    legacy = {key: value for key, value in values.items() if key != "action_semantics"}
    assert editor.apply_overrides(baseline, legacy) == baseline
    cup = next(entry["id"] for entry in editor.baseline_catalog() if entry["task"] == "cup_grasping")
    assert not editor.defaults(cup)["protocol"]["delta_available"]
    with pytest.raises(ValueError, match="仅番茄"):
        editor.apply_overrides(
            editor.baseline_config(cup),
            {**editor.defaults(cup)["values"], "action_semantics": "delta", "asset_id": "new"},
        )


def test_grouped_sampling_and_data_identity_are_saved():
    values = {
        **editor.defaults(BASE)["values"],
        "dataset_root": "/tmp/new-ui-dataset",
        "repo_id": "team/new",
        "dataset_version": "new_v1",
        "sources": ["capture_20261014"],
        "sampling_mode": "weighted_replacement",
        "sampling_groups": [
            {"name": "A", "episodes": [0, 2], "weight": 7},
            {"name": "B", "episodes": [1], "weight": 3},
        ],
    }
    source = editor.personal_source(BASE, "alice", values)
    scope = {}
    exec(compile(source, "personal.py", "exec"), scope)
    config = scope["build_config"]()
    assert config.data.repo_id == config.policy_metadata["dataset_repo_id"] == "team/new"
    assert config.data.lerobot_datasets[0].root == config.policy_metadata["dataset_root"] == "/tmp/new-ui-dataset"
    assert config.policy_metadata["source_datasets"] == ["capture_20261014"]
    assert [group.weight for group in config.sampling_groups] == [7, 3]
    assert config.sampling_groups[0].episodes == (0, 2)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    catalog = editor.baseline_catalog()
    for entry in catalog:
        source = common.repository_root() / entry["file"]
        destination = tmp_path / entry["file"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    monkeypatch.setattr(editor, "baseline_catalog", lambda: catalog)
    monkeypatch.setattr(common, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        ui,
        "gpu_inventory",
        lambda: {
            "gpus": [
                {"uuid": "GPU-test0", "index": "0", "name": "test", "total_mb": 80000, "used_mb": 0, "utilization": 0},
                {
                    "uuid": "GPU-test1",
                    "index": "1",
                    "name": "test",
                    "total_mb": 80000,
                    "used_mb": 20000,
                    "utilization": 90,
                },
            ],
            "error": None,
        },
    )
    values = editor.defaults(BASE)["values"]
    values["exp_name"] = "alice_test_ui"
    values["peak_lr"] = 1e-5
    return {
        "baseline": BASE,
        "owner": "alice",
        "values": values,
        "gpus": ["GPU-test0"],
        "auto_norm": True,
        "wandb_mode": "offline",
        "stats_batch_size": 8,
    }


@pytest.fixture
def fake_launch(monkeypatch):
    def launch(state):
        directory = ui.job_directory(state["id"])
        directory.mkdir(parents=True)
        state.update(worker_pid=os.getpid(), worker_start=ui.process_identity(os.getpid()))
        ui.atomic_json(directory / "state.json", state)
        if "values" in state:
            ui.atomic_json(
                directory / "run.json",
                {
                    **{k: state[k] for k in ("module", "config_sha256", "values")},
                    "semantic_contract": run_training.ui_semantic_contract(state["resolved_config"]),
                },
            )
        (directory / "ready").touch()
        (directory / "console.log").touch()
        return state

    monkeypatch.setattr(ui, "launch_worker", launch)


def test_launch_saves_personal_file_without_mutating_baseline(workspace, fake_launch):
    state = ui.start_job(workspace)
    source = Path(state["config_path"]).read_bytes()
    assert state["module"].endswith("template.alice.alice_test_ui")
    assert hashlib.sha256(source).hexdigest() == state["config_sha256"]
    assert state["wandb_mode"] == "offline"
    second = ui.start_job({**workspace, "values": {**workspace["values"], "exp_name": "another"}})
    assert ui.earlier_job(second) == state["exp_name"]
    assert ui.earlier_job(state) is None
    separate = ui.start_job(
        {**workspace, "values": {**workspace["values"], "exp_name": "separate"}, "gpus": ["GPU-test1"]}
    )
    assert ui.earlier_job(separate) is None
    with pytest.raises(ValueError, match="同一实验已有任务"):
        ui.start_job({**workspace, "gpus": ["GPU-test1"], "allow_busy": True})
    state["status"] = "completed"
    ui.atomic_json(ui.job_directory(state["id"]) / "state.json", state)
    with pytest.raises(FileExistsError):
        ui.start_job({**workspace, "gpus": ["GPU-test1"], "allow_busy": True})


def test_ui_delta_launch_records_mode_and_independent_statistics(workspace, fake_launch):
    original = editor.defaults(BASE)["values"]
    workspace["values"] = {
        **original,
        "exp_name": "alice_delta_trial",
        "asset_id": "alice_delta_trial_stats",
        "action_semantics": "delta",
    }
    state = ui.start_job(workspace)
    assert state["creates_config"]
    assert "template.alice.alice_delta_trial" in state["module"]
    assert state["values"]["action_semantics"] == "delta"
    assert state["values"]["asset_id"] == "alice_delta_trial_stats"
    resolved = editor.config_from_source(Path(state["config_path"]).read_text(), state["module"], state["config_path"])
    assert resolved.data.extra_delta_transform
    assert resolved.policy_metadata["training_action_semantics"] == "delta_arm_joint_target_absolute_hand"
    record = json.loads((ui.job_directory(state["id"]) / "run.json").read_text())
    assert record["values"]["action_semantics"] == "delta"


def test_config_path_rejects_escape_and_symlink(workspace, tmp_path):
    with pytest.raises(ValueError, match="用户名"):
        editor.personal_path(BASE, "../bob", "trial")
    task = tmp_path / "training_configs/experiments/tomato_wuji/template"
    task.mkdir(parents=True)
    (task / "alice").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="符号链接"):
        editor.personal_path(BASE, "alice", "trial")


def test_gpu_validation(workspace, monkeypatch):
    config = editor.baseline_config(BASE)
    for selected in ([], ["missing"], ["GPU-test0", "GPU-test0"]):
        with pytest.raises(ValueError, match="GPU"):
            ui.validate_devices(selected, config)
    with pytest.raises(ValueError, match="整除"):
        ui.validate_devices(["GPU-test0"], replace(config, fsdp_devices=2))
    ui.validate_devices(["GPU-test0", "GPU-test1"], config)
    monkeypatch.setattr(ui, "gpu_inventory", lambda: {"gpus": [], "error": "nvidia-smi missing"})
    with pytest.raises(ValueError, match="nvidia-smi missing"):
        ui.validate_devices(["GPU-test0"], config)


def test_preflight_missing_and_existing_norm(workspace, monkeypatch):
    config, _ = ui.build_request(workspace)
    calls = []
    monkeypatch.setattr(
        run_training, "preflight", lambda config, require_norm=True: calls.append(require_norm) or {"frames": 2}
    )
    result = ui.preview(workspace, check_data=True)
    assert "自动计算" in result["statistics"]
    assert calls == [False]
    norm = Path(result["norm_dir"])
    norm.mkdir(parents=True)
    with pytest.raises(ValueError, match="不完整"):
        ui.preview(workspace, check_data=True)
    (norm / "norm_stats.json").write_text("{}")
    result = ui.preview(workspace, check_data=True)
    assert "可复用" in result["statistics"]
    assert calls[-2:] == [False, True]

    def invalid(config, *, require_norm=True):
        if require_norm:
            raise ValueError("statistics mismatch")
        return {}

    monkeypatch.setattr(run_training, "preflight", invalid)
    with pytest.raises(ValueError, match="mismatch"):
        ui.preview(workspace, check_data=True)


def test_worker_sequences_cpu_preparation_and_gpu_training(workspace, fake_launch, monkeypatch):
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
    config, _ = ui.build_request(workspace)
    state = ui.start_job(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda module: config)
    calls = []
    monkeypatch.setattr(
        ui, "run_stage", lambda directory, state, label, command, env: calls.append((label, command, env))
    )
    monkeypatch.setattr(ui, "wait_for_gpus", lambda *_: None)
    ui.worker(state["id"])
    assert [row[0] for row in calls] == ["校验数据", "计算归一化统计", "核对数据与统计", "训练中"]
    assert all(row[2]["JAX_PLATFORMS"] == "cpu" and row[2]["CUDA_VISIBLE_DEVICES"] == "" for row in calls[:-1])
    assert calls[-1][2]["JAX_PLATFORMS"] == "cuda"
    assert calls[-1][2]["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
    assert calls[-1][2]["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.90"
    assert calls[-1][2]["CUDA_VISIBLE_DEVICES"] == "GPU-test0"
    assert calls[-1][1][-2:] == ["--wandb-mode", "offline"]
    assert ui.read_job(state["id"])["status"] == "completed"
    assert ui.read_job(state["id"])["training_environment"] == {
        "JAX_PLATFORMS": "cuda",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.90",
    }


def test_worker_failure_never_reaches_training(workspace, fake_launch, monkeypatch):
    config, _ = ui.build_request(workspace)
    state = ui.start_job(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda module: config)
    calls = []

    def fail(directory, state, label, command, env):
        calls.append(label)
        raise ValueError("invalid dataset")

    monkeypatch.setattr(ui, "run_stage", fail)
    monkeypatch.setattr(ui, "wait_for_gpus", lambda *_: None)
    ui.worker(state["id"])
    assert calls == ["校验数据"]
    assert ui.read_job(state["id"])["status"] == "failed"


def test_resume_checks_config_and_keeps_original_parameters(workspace, fake_launch, monkeypatch):
    config, _ = ui.build_request(workspace)
    state = ui.start_job(workspace)
    state["status"] = "failed"
    ui.atomic_json(ui.job_directory(state["id"]) / "state.json", state)
    monkeypatch.setattr(run_training, "load_experiment", lambda module: config)
    restored = ui.resume_job({"id": state["id"]})
    assert restored["module"] == state["module"]
    assert restored["resume"] is False  # No checkpoint yet: retry preflight.
    restored["status"] = "failed"
    ui.atomic_json(ui.job_directory(restored["id"]) / "state.json", restored)
    config.checkpoint_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="尚无 checkpoint"):
        ui.resume_job({"id": state["id"]})
    (config.checkpoint_dir / "1000").mkdir()
    restored = ui.resume_job({"id": state["id"]})
    assert restored["resume"] is True
    Path(state["config_path"]).write_text("# modified")
    with pytest.raises((ValueError, KeyError)):
        ui.resume_job({"id": state["id"]})


def test_shared_disk_foreign_host_not_marked_dead(workspace, fake_launch):
    state = ui.start_job(workspace)
    state.update(host="another-host", worker_start="different")
    ui.atomic_json(ui.job_directory(state["id"]) / "state.json", state)
    assert ui.read_job(state["id"])["status"] == "queued"
    with pytest.raises(ValueError, match="原训练服务器"):
        ui.stop_job(state["id"])
    state["host"] = socket.gethostname()
    ui.atomic_json(ui.job_directory(state["id"]) / "state.json", state)
    assert ui.read_job(state["id"])["status"] == "interrupted"


def test_run_stage_stops_owned_process_group(tmp_path):
    state = {"status": "queued"}
    pid_file = tmp_path / "child_pid"
    code = f"import os,time,pathlib; pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(30)"

    def request_stop():
        for _ in range(200):
            if pid_file.exists():
                (tmp_path / "stop").touch()
                return
            time.sleep(0.01)

    thread = threading.Thread(target=request_stop)
    thread.start()
    with pytest.raises(ui.StopRequestedError):
        ui.run_stage(tmp_path, state, "test", [sys.executable, "-c", code], os.environ.copy())
    thread.join()
    assert ui.process_identity(int(pid_file.read_text())) is None


def test_http_requires_token_and_json_for_mutations(workspace, monkeypatch):
    requests = []
    monkeypatch.setattr(ui, "start_job", lambda payload: requests.append(payload) or {"status": "queued"})
    server = ui.ThreadingHTTPServer(("127.0.0.1", 0), ui.handler_class("test-token"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(url, timeout=5) as response:
            assert b"app.js" in response.read()
        with pytest.raises(HTTPError) as error:
            urlopen(url + "/api/baselines", timeout=5)
        assert error.value.code == 403
        headers = {"X-Training-Token": "test-token", "Content-Type": "application/json"}
        monkeypatch.setattr(ui, "workspace_revision", lambda: {"branch": "train-rtc-paper-delta", "commit": "test"})
        with urlopen(Request(url + "/api/baselines", headers=headers), timeout=5) as response:
            assert json.load(response)["revision"]["commit"] == "test"
        with urlopen(Request(url + "/api/start", data=b"{}", headers=headers), timeout=5) as response:
            assert json.load(response)["status"] == "queued"
        assert requests == [{}]
        with pytest.raises(HTTPError):
            urlopen(Request(url + "/api/start", data=b"{}", headers={"Content-Type": "application/json"}), timeout=5)
        assert requests == [{}]
        with urlopen(Request(url + "/api/baseline?id=" + BASE, headers=headers), timeout=5) as response:
            assert json.load(response)["values"]["batch_size"] == 8
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_group_detection_endpoint_requires_token_and_returns_errors(monkeypatch):
    def detect(payload):
        if payload["dataset_root"] == "/missing":
            raise ValueError("missing provenance")
        return {"groups": [{"name": "A", "episodes": [0, 2]}]}

    monkeypatch.setattr(ui, "detect_sampling_groups", detect)
    server = ui.ThreadingHTTPServer(("127.0.0.1", 0), ui.handler_class("test-token"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/api/sampling-groups"
    headers = {"Content-Type": "application/json"}
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url, data=b'{"dataset_root":"/data"}', headers=headers), timeout=5)
        assert error.value.code == 403
        headers["X-Training-Token"] = "test-token"
        with urlopen(Request(url, data=b'{"dataset_root":"/data"}', headers=headers), timeout=5) as response:
            assert json.load(response)["groups"][0]["episodes"] == [0, 2]
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url, data=b'{"dataset_root":"/missing"}', headers=headers), timeout=5)
        assert error.value.code == 400
        assert json.load(error.value)["error"] == "missing provenance"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_group_detection_rejects_filtered_task_view(monkeypatch):
    config = editor.baseline_config(BASE)
    from openpi.training.config import TaskDataConfig
    from openpi.training.task_view import TaskView

    config = replace(config, data=replace(config.data, base_config=TaskDataConfig(task_view=TaskView())))
    monkeypatch.setattr(editor, "source_config", lambda _: config)
    with pytest.raises(ValueError, match="episode"):
        ui.detect_sampling_groups({"baseline": BASE, "dataset_root": "/unused"})


def test_living_training_child_keeps_gpu_reserved_after_supervisor_exit(workspace, fake_launch):
    state = ui.start_job(workspace)
    state.update(worker_start="dead-supervisor", child_pid=os.getpid(), child_start=ui.process_identity(os.getpid()))
    ui.atomic_json(ui.job_directory(state["id"]) / "state.json", state)
    assert ui.read_job(state["id"])["status"] == "orphaned"
    second = ui.start_job({**workspace, "values": {**workspace["values"], "exp_name": "another"}})
    assert ui.earlier_job(second) == state["exp_name"]


def test_reuse_records_each_run_without_new_personal_file(workspace, fake_launch):
    workspace["values"] = {**editor.defaults(BASE)["values"], "exp_name": "reuse_one", "dataset_root": "/tmp/data_one"}
    first = ui.start_job(workspace)
    assert first["creates_config"] is False
    assert first["module"] == BASE
    assert not list((common.repository_root() / "training_configs/experiments").glob("*/template/*/*.py"))
    record = json.loads((ui.job_directory(first["id"]) / "run.json").read_text())
    assert record["values"]["dataset_root"] == "/tmp/data_one"
    first["status"] = "completed"
    ui.atomic_json(ui.job_directory(first["id"]) / "state.json", first)
    workspace["values"].update(exp_name="reuse_two", dataset_root="/tmp/data_two")
    second = ui.start_job(workspace)
    assert second["id"] != first["id"]
    assert second["checkpoint_dir"] != first["checkpoint_dir"]
    assert second["config_sha256"] == first["config_sha256"]
    assert ui.job_config(second).data.lerobot_datasets[0].root == "/tmp/data_two"
    assert record["values"]["exp_name"] == "reuse_one"


def test_personal_discovery_fresh_load_and_copy_preserve_custom_settings(workspace):
    path = editor.personal_path(BASE, "alice", "handwritten")
    path.parent.mkdir(parents=True)
    path.write_text(
        f"from {BASE} import build_config as base\n"
        "from dataclasses import replace\n"
        "def build_config():\n"
        "    c = base()\n"
        "    return replace(c, batch_size=4, model=replace(c.model, max_token_len=128))\n"
    )
    module = ".".join(path.relative_to(common.repository_root()).with_suffix("").parts)
    assert module in {entry["id"] for entry in editor.personal_catalog()}
    assert editor.defaults(module)["values"]["batch_size"] == 4
    path.write_text(path.read_text().replace("batch_size=4", "batch_size=2"))
    assert editor.defaults(module)["values"]["batch_size"] == 2
    values = editor.defaults(module)["values"]
    assert editor.changed_parameters(module, {**values, "exp_name": "next", "dataset_root": "/tmp/relocated"}) == []
    assert editor.changed_parameters(module, {**values, "peak_lr": 1e-5}) == ["peak_lr"]
    first = editor.personal_path(module, "alice", "copy_one")
    first.write_text(editor.personal_source(module, "alice", {**values, "peak_lr": 1e-5}))
    first_module = ".".join(first.relative_to(common.repository_root()).with_suffix("").parts)
    second_values = {**editor.defaults(first_module)["values"], "batch_size": 8}
    scope = {}
    exec(editor.personal_source(first_module, "alice", second_values), scope)
    copied = scope["build_config"]()
    assert copied.model.max_token_len == 128
    assert copied.batch_size == 8
    assert copied.lr_schedule.peak_lr == 1e-5
    assert editor.source_config(module).batch_size == 2


def test_run_override_matches_all_stages_and_resume(workspace, fake_launch, monkeypatch):
    workspace["values"] = {
        **editor.defaults(BASE)["values"],
        "exp_name": "run_override",
        "dataset_root": "/tmp/relocated",
    }
    state = ui.start_job(workspace)
    config = ui.job_config(state)
    assert config.exp_name == "run_override"
    assert config.policy_metadata["dataset_root"] == config.data.lerobot_datasets[0].root == "/tmp/relocated"
    calls = []
    monkeypatch.setattr(ui, "run_stage", lambda directory, state, label, command, env: calls.append(command))
    monkeypatch.setattr(ui, "wait_for_gpus", lambda *_: None)
    ui.worker(state["id"])
    assert len(calls) == 4
    assert all(
        "--ui-run" in command and str(ui.job_directory(state["id"]) / "run.json") in command for command in calls
    )
    state["status"] = "failed"
    ui.atomic_json(ui.job_directory(state["id"]) / "state.json", state)
    resumed = ui.resume_job({"id": state["id"]})
    assert ui.job_config(resumed) == config
    path = Path(resumed["config_path"])
    path.write_text(path.read_text() + "\n# changed\n")
    assert ui.job_config(resumed) == config  # Comments do not change training semantics.
    record_path = ui.job_directory(resumed["id"]) / "run.json"
    record = json.loads(record_path.read_text())
    record["semantic_contract"]["model"]["fields"]["action_dim"] += 1
    ui.atomic_json(record_path, record)
    with pytest.raises(ValueError, match="semantic"):
        ui.job_config(resumed)


def test_source_change_after_form_load_is_rejected(workspace):
    workspace["source_sha256"] = editor.defaults(BASE)["source_sha256"]
    path = editor.source_path(BASE)
    path.write_text(path.read_text() + "\n# edited\n")
    with pytest.raises(ValueError, match="来源配置已修改"):
        ui.build_request(workspace)


def test_personal_catalog_skips_broken_and_external_files(workspace, tmp_path):
    directory = tmp_path / "training_configs/experiments/tomato_wuji/template/alice"
    directory.mkdir(parents=True)
    (directory / "broken.py").write_text("def broken(")
    (directory / "helper.py").write_text("VALUE = 1")
    (directory / "external.py").symlink_to(Path(__file__).resolve())
    assert editor.personal_catalog() == []


@pytest.mark.parametrize(
    ("mode", "beta", "name"),
    [
        ("global_quantile", 0.0, "T0"),
        ("timestamp_zscore_arms", 0.0, "T1"),
        ("global_quantile", 0.5, "T2"),
        ("timestamp_zscore_arms", 0.5, "T3"),
        ("global_zscore_arms", 0.0, "TG"),
    ],
)
def test_personal_labels_explain_historical_methods_without_execution(tmp_path, mode, beta, name):
    source = (
        f"from openpi.training.delta_paper_experiment import build_experiment\n"
        f"def build_config():\n    raise RuntimeError('must not execute')\n"
        f"    return build_experiment(mode={mode!r}, beta={beta!r}, batch_size=512)\n"
    )
    description = editor.personal_presentation(source, "delta_paper_normal480_t3_b512", tmp_path)
    assert name in description["label"]
    assert "480 集" in description["label"]
    assert "Batch 512" in description["label"]
    assert not description["available"]
    assert "train-rtc-paper-delta" in description["unavailable_reason"]


def test_nested_ui_names_preserve_latest_batch_and_configuration_file(tmp_path):
    original = "from openpi.training.delta_paper_experiment import build_experiment\ndef build_config():\n    return build_experiment(mode='timestamp_zscore_arms', beta=0.5)"
    inner = f"_SOURCE = {original!r}\n_UI_VALUES = {{'batch_size': 256}}\ndef build_config(): pass"
    source = f"_SOURCE = {inner!r}\n_UI_VALUES = {{'batch_size': 512}}\ndef build_config(): pass"
    result = editor.personal_presentation(source, "long_no_block_one_run", tmp_path)
    assert "Batch 512" in result["label"]
    assert "311 集" in result["label"]
    assert "已保存的运行配置" in result["description"]
    dependency = tmp_path / "src/openpi/training/delta_paper_experiment.py"
    dependency.parent.mkdir(parents=True)
    dependency.touch()
    assert editor.personal_presentation(source, "long_no_block_one_run", tmp_path)["available"]


def test_collection_parent_reuses_members_and_rejects_unknown_parent(workspace, tmp_path):
    config = editor.baseline_config(BASE)
    parent = tmp_path / "collection"
    roots = [parent / "B", parent / "A"]
    for root in roots:
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text("{}")
    config = replace(
        config,
        data=replace(
            config.data,
            lerobot_datasets=tuple(replace(config.data.lerobot_datasets[0], root=str(root)) for root in roots),
        ),
    )
    values = editor.config_values(config)
    values.pop("dataset_roots")
    values["dataset_root"] = str(parent)
    result = editor.apply_overrides(config, values)
    assert [s.root for s in result.data.lerobot_datasets] == list(map(str, roots))
    assert result.policy_metadata["dataset_root"] == str(roots[0])
    assert result.data.assets.asset_id == config.data.assets.asset_id
    other = tmp_path / "unknown_parent"
    other.mkdir()
    with pytest.raises(ValueError, match="数据父目录"):
        editor.apply_overrides(config, {**values, "dataset_root": str(other)})


@pytest.mark.parametrize("preset", ["flash_fullft", "flash_options", "reference_fullft"])
@pytest.mark.parametrize(
    ("workers", "override", "expected"),
    [(2, None, "multiprocess"), (2, "legacy", "multiprocess"), (2, "multiprocess", "multiprocess"), (0, None, None)],
)
def test_flash_ui_records_and_forwards_effective_input_pipeline(
    workspace, fake_launch, monkeypatch, preset, workers, override, expected
):
    if override is None:
        monkeypatch.delenv("FLASH_INPUT_PIPELINE", raising=False)
    else:
        monkeypatch.setenv("FLASH_INPUT_PIPELINE", override)
    module = (
        "training_configs.experiments.tomato_sharpa.flash.tomato_fr3_sharpa_"
        + ("flash_fullft" if preset == "flash_options" else preset)
        + "_v1"
    )
    values = {
        **editor.defaults(module)["values"],
        "exp_name": "flash_loader_test",
        "batch_size": 2,
        "fsdp_devices": 1,
        "num_workers": workers,
    }
    if preset == "flash_options":
        values.update(
            action_semantics="delta", flash_timestamp=True, flash_correlation_beta=0.5, asset_id="flash_options"
        )
    request = {**workspace, "baseline": module, "values": values}
    if expected is None:
        with pytest.raises(ValueError, match="num_workers >= 1"):
            ui.start_job(request)
        assert not ui.jobs()
        return
    config, _ = ui.build_request(request)
    state = ui.start_job(request)
    monkeypatch.setattr(run_training, "load_experiment", lambda module: config)
    calls = []
    monkeypatch.setattr(ui, "run_stage", lambda directory, state, label, command, env: calls.append((label, env)))
    monkeypatch.setattr(ui, "wait_for_gpus", lambda *_: None)
    ui.worker(state["id"])
    saved = ui.read_job(state["id"])
    assert saved["status"] == "completed", saved.get("error")
    assert calls[-1][0] == "训练中"
    assert calls[-1][1]["FLASH_INPUT_PIPELINE"] == expected
    assert saved["training_environment"]["FLASH_INPUT_PIPELINE"] == expected
    assert calls[-1][1]["JAX_PLATFORMS"] == "cuda"


def test_gpu_blocker_checks_every_selected_card_and_fails_closed(workspace, monkeypatch):
    inventory = ui.gpu_inventory()
    monkeypatch.setattr(ui, "gpu_inventory", lambda: inventory)
    result = subprocess.CompletedProcess([], 0, "GPU-test1, 345\n")
    monkeypatch.setattr(ui.subprocess, "run", lambda *_a, **_kw: result)
    selected = ["GPU-test0", "GPU-test1"]
    assert ui.gpu_blocker(["GPU-test0"]) is None
    assert ui.gpu_blocker(selected)
    second = inventory["gpus"][1]
    second.update(used_mb=0, utilization=0)
    assert "计算进程" in ui.gpu_blocker(selected)
    result.stdout = ""
    assert ui.gpu_blocker(selected) is None
    for key, value in (("used_mb", 1025), ("utilization", 6), ("used_mb", None), ("utilization", None)):
        second[key] = value
        assert ui.gpu_blocker(selected)
        second[key] = 0
    result.stdout = "not a valid process list"
    assert ui.gpu_blocker(selected)
    inventory["gpus"].pop()
    assert ui.gpu_blocker(selected)


def test_cancel_gpu_wait_does_not_launch(workspace, fake_launch, monkeypatch):
    config, _ = ui.build_request(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda _module: config)
    state = ui.start_job({**workspace, "gpus": ["GPU-test1"], "allow_busy": True})
    stages = []
    monkeypatch.setattr(ui, "run_stage", lambda _d, _s, label, *_args: stages.append(label))

    def stop(_seconds):
        assert ui.read_job(state["id"])["status"] == "waiting_gpu"
        ui.stop_job(state["id"])

    monkeypatch.setattr(ui.time, "sleep", stop)
    ui.worker(state["id"])
    assert ui.read_job(state["id"])["status"] == "stopped"
    assert stages[-1] == "核对数据与统计"


def test_final_gpu_guard_refuses_new_occupant(workspace, fake_launch, monkeypatch):
    config, _ = ui.build_request(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda _module: config)
    state = ui.start_job(workspace)
    monkeypatch.setenv("PI05_UI_QUEUE_JOB", state["id"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test1")
    monkeypatch.setattr(run_training, "preflight", lambda _: {})
    monkeypatch.setattr(run_training, "launch", lambda *_a, **_k: pytest.fail("busy GPU"))
    with pytest.raises(SystemExit) as result:
        run_training.main([state["module"], *ui.job_overrides(state)])
    assert result.value.code == 75
    assert (ui.job_directory(state["id"]) / "gpu-retry").exists()


def test_race_returns_to_queue_without_repeating_preparation(workspace, fake_launch, monkeypatch):
    config, _ = ui.build_request(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda _module: config)
    state = ui.start_job(workspace)
    history = []

    def record(_dir, _state, label, *_args):
        history.append(label)
        if label == "训练中" and history.count(label) == 1:
            raise ui.GpuBusyError

    monkeypatch.setattr(ui, "run_stage", record)
    monkeypatch.setattr(ui, "wait_for_gpus", lambda *_: history.append("wait"))
    ui.worker(state["id"])
    assert ui.read_job(state["id"])["status"] == "completed"
    assert history == ["校验数据", "计算归一化统计", "核对数据与统计", "wait", "训练中", "wait", "训练中"]


def test_queue_requires_three_consecutive_idle_checks(workspace, fake_launch, monkeypatch):
    state = ui.start_job(workspace)
    reasons = iter(["busy", None, None, "busy again", None, None, None])
    checks, sleeps = [], []

    def blocker(devices):
        assert devices == workspace["gpus"]
        value = next(reasons)
        checks.append(value)
        return value

    monkeypatch.setattr(ui, "gpu_blocker", blocker)
    monkeypatch.setattr(ui.time, "sleep", lambda seconds: sleeps.append(seconds))
    ui.wait_for_gpus(ui.job_directory(state["id"]), state)
    assert len(checks) == 7
    assert sleeps == [1] * 60  # Six intervals, ten seconds apart; reset on busy.


def test_resume_goes_to_back_of_overlapping_queue(workspace, fake_launch, monkeypatch):
    config, _ = ui.build_request(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda _: config)
    first = ui.start_job(workspace)
    first["status"] = "stopped"
    ui.atomic_json(ui.job_directory(first["id"]) / "state.json", first)
    second = ui.start_job({**workspace, "values": {**workspace["values"], "exp_name": "second"}})
    retry = ui.resume_job({"id": first["id"]})
    assert retry["queue_ticket"] > second["queue_ticket"] > first["queue_ticket"]
    assert ui.earlier_job(retry) == second["exp_name"]
    assert ui.earlier_job(second) is None


def test_cpu_stage_runs_nice_with_single_thread_limits(tmp_path):
    result = tmp_path / "priority.json"
    code = (
        "import json,os,pathlib; pathlib.Path(" + repr(str(result)) + ").write_text(json.dumps("
        "{'nice':os.nice(0), 'threads':[os.environ[k] for k in "
        "('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')]}))"
    )
    ui.run_stage(
        tmp_path,
        {},
        "CPU preparation",
        [sys.executable, "-c", code],
        {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""},
    )
    value = json.loads(result.read_text())
    assert value["nice"] >= 10
    assert value["threads"] == ["1", "1", "1"]


@pytest.mark.parametrize(("code", "marker", "retry"), [(75, True, True), (75, False, False), (1, True, False)])
def test_only_explicit_pretraining_gpu_rejection_retries(tmp_path, code, marker, retry):
    program = "import pathlib; pathlib.Path('" + str(tmp_path / "gpu-retry") + "').touch();" if marker else ""
    program += f"raise SystemExit({code})"
    with pytest.raises(ui.GpuBusyError if retry else RuntimeError):
        ui.run_stage(tmp_path, {}, "训练中", [sys.executable, "-c", program], os.environ.copy())
    if retry:
        assert not (tmp_path / "gpu-retry").exists()


@pytest.mark.parametrize("change", ["configuration", "checkpoint"])
def test_queue_refuses_configuration_or_checkpoint_changes(workspace, fake_launch, monkeypatch, change):
    config, _ = ui.build_request(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda _: config)
    state = ui.start_job(workspace)
    monkeypatch.setattr(ui, "run_stage", lambda *_: None)

    def change_config(_directory, current):
        if change == "checkpoint":
            Path(current["checkpoint_dir"]).mkdir(parents=True)
        else:
            path = Path(current["config_path"])
            path.write_text(path.read_text() + "\n# changed while waiting\n")

    monkeypatch.setattr(ui, "wait_for_gpus", change_config)
    ui.worker(state["id"])
    assert ui.read_job(state["id"])["status"] == "failed"
    assert ("配置被修改" if change == "configuration" else "同名 checkpoint") in ui.read_job(state["id"])["error"]


def test_failed_resume_worker_does_not_block_later_queue(workspace, fake_launch, monkeypatch):
    config, _ = ui.build_request(workspace)
    monkeypatch.setattr(run_training, "load_experiment", lambda _: config)
    first = ui.start_job(workspace)
    first["status"] = "failed"
    ui.atomic_json(ui.job_directory(first["id"]) / "state.json", first)

    def unavailable(*_args, **_kwargs):
        raise OSError("cannot spawn")

    # Test the real wrapper on retry; fake_launch only replaced launch_worker.
    launch = ui.launch_worker
    monkeypatch.setattr(ui, "launch_worker", REAL_LAUNCH_WORKER)
    monkeypatch.setattr(ui.subprocess, "Popen", unavailable)
    with pytest.raises(OSError, match="cannot spawn"):
        ui.resume_job({"id": first["id"]})
    assert all(job["status"] == "failed" for job in ui.jobs())
    monkeypatch.setattr(ui, "launch_worker", launch)
    following = ui.start_job({**workspace, "values": {**workspace["values"], "exp_name": "following"}})
    assert ui.earlier_job(following) is None
