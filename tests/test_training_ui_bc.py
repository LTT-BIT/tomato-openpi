# ruff: noqa: RUF001
"""UI preparation must version real masked inputs, reuse statistics and never train implicitly."""

import copy
import json
from pathlib import Path
import shutil

import pytest
from test_sharpa_dagger_bc import mixture  # noqa: F401 -- shared real LeRobot fixture

from scripts import training_ui as ui
from scripts import training_ui_bc as bc_ui
from scripts import training_ui_config as editor
from training_configs import common
from training_configs.experiments.tomato_sharpa.baseline.tomato_fr3_sharpa_fullft_v1 import build_config as baseline

REPOSITORY = common.repository_root()


@pytest.fixture
def preparation(mixture, tmp_path, monkeypatch):  # noqa: F811
    config, _ = mixture
    # Keep production source hashing and personal-config discovery active in the isolated repository.
    for name in ("src/openpi/training/dagger_bc.py", "scripts/prepare_sharpa_bc.py"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPOSITORY / name, target)
    source_config = editor.source_config
    monkeypatch.setattr(editor, "source_config", lambda m: baseline() if m == bc_ui.BASELINE else source_config(m))
    return {
        "owner": "tester",
        "values": {**editor.config_values(config), "exp_name": "ui_bc_test"},
        "bc": {
            "demo": [config.data.lerobot_datasets[0].root],
            "bc": [config.data.lerobot_datasets[1].root],
            "video_views": 4,
            "expected_demo_episodes": None,
            "demo_weight": 7,
            "bc_weight": 3,
        },
        "wandb_mode": "offline",
        "stats_batch_size": 4,
    }


def prepare_at(tmp_path, request, label):
    directory = tmp_path / label
    directory.mkdir()
    (directory / "state.json").write_text(json.dumps({"bc_request": request}))
    return bc_ui.prepare_run(directory)


def test_prepare_reuses_statistics_versions_changed_labels_and_preserves_old_inputs(preparation, tmp_path):
    request = preparation
    first = prepare_at(tmp_path, request, "first")
    assert first["statistics"] == "已重新计算"
    assert first["data"]["demo_episodes"] == 1
    assert first["data"]["norm_provenance"] == "verified"
    config = editor.source_config(first["module"])
    assert config.exp_name == request["values"]["exp_name"]
    assert config.batch_size == 2
    assert config.num_train_steps == 4
    assert config.sampling_groups[0].weight == 7
    assert config.sampling_groups[1].weight == 3
    assert {"dataset_root", "rtc_max_delay", "action_semantics"} <= set(editor.locked_fields(config, "none"))
    old_manifest = Path(first["manifest"]).read_bytes()
    old_stats = (Path(first["norm_dir"]) / "norm_stats.json").read_bytes()
    repeated = prepare_at(tmp_path, request, "repeat")
    assert repeated["config_path"] == first["config_path"]
    assert repeated["statistics"] == "已验证，可复用"
    assert repeated["reused_inputs"]

    ratio = copy.deepcopy(request)
    ratio["bc"].update(demo_weight=5, bc_weight=5)
    ratio["values"].update(exp_name="ui_bc_ratio", peak_lr=1e-5)
    second = prepare_at(tmp_path, ratio, "ratio")
    assert second["norm_dir"] == first["norm_dir"]
    assert second["statistics"] == "已验证，可复用"
    config = editor.source_config(second["module"])
    assert config.lr_schedule.peak_lr == 1e-5
    assert [group.weight for group in config.sampling_groups] == [5, 5]

    annotation = Path(request["bc"]["demo"][0]) / "annotations/subtasks/coarse/episode_000000.json"
    record = json.loads(annotation.read_text())
    record["segments"][0]["end_frame"] = 3
    record["segments"][1]["start_frame"] = 3
    annotation.write_text(json.dumps(record))
    changed = prepare_at(tmp_path, request, "changed")
    assert changed["manifest"] != first["manifest"]
    assert changed["norm_dir"] != first["norm_dir"]
    assert changed["statistics"] == "已重新计算"
    assert Path(first["manifest"]).read_bytes() == old_manifest
    assert (Path(first["norm_dir"]) / "norm_stats.json").read_bytes() == old_stats
    with pytest.raises(ValueError, match="changed"):
        editor.source_config(first["module"])

    damaged = Path(changed["norm_dir"]) / "norm_stats.json"
    damaged.write_text(damaged.read_text() + "\n")
    contents = damaged.read_bytes()
    with pytest.raises(ValueError, match="normalization contract changed"):
        prepare_at(tmp_path, request, "damaged")
    assert damaged.read_bytes() == contents


def test_camera_and_horizon_changes_get_new_statistics(preparation, tmp_path):
    first = prepare_at(tmp_path, preparation, "four_views")
    preparation["bc"]["video_views"] = 3
    second = prepare_at(tmp_path, preparation, "three_views")
    preparation["values"]["action_horizon"] = 4
    third = prepare_at(tmp_path, preparation, "horizon")
    assert len({r["norm_dir"] for r in (first, second, third)}) == 3
    assert all(r["statistics"] == "已重新计算" for r in (first, second, third))


def test_prepare_only_worker_never_enters_training_and_records_result(preparation, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "validate_devices", lambda *_a, **_k: pytest.fail("Preparation must not require GPUs"))
    monkeypatch.setattr(ui, "launch_worker", lambda state: state)
    state = ui.start_bc_job(preparation, prepare_only=True)
    directory = ui.job_directory(state["id"])
    directory.mkdir()
    ui.atomic_json(directory / "state.json", state)
    (directory / "ready").touch()
    stages = []

    def run_stage(_directory, _state, label, command, env):
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert "scripts.training_ui_bc" in command
        stages.append(label)
        bc_ui.prepare_run(directory)

    monkeypatch.setattr(ui, "run_stage", run_stage)
    ui.worker(state["id"])
    result = ui.read_job(state["id"])
    assert result["status"] == "completed"
    assert "未启动训练" in result["stage"]
    assert len(stages) == 1
    assert not Path(result["checkpoint_dir"]).exists()
    assert (directory / "run.json").is_file()


def test_explicit_start_prepares_and_checks_statistics_before_training(preparation, monkeypatch):
    from scripts import training_environment

    preparation["gpus"] = ["test-gpu"]
    preparation["values"]["fsdp_devices"] = 1
    monkeypatch.setattr(
        ui,
        "gpu_inventory",
        lambda: {"gpus": [{"uuid": "test-gpu", "used_mb": 50000, "utilization": 100}], "error": None},
    )
    observations = iter(["busy", None, None, "busy", None, None, None])

    def probe(selected):
        assert selected == ["test-gpu"]
        assert stages[-1] == "核对数据与统计"
        return next(observations)

    monkeypatch.setattr(ui, "gpu_blocker", probe)
    monkeypatch.setattr(ui.time, "sleep", lambda _: None)
    monkeypatch.setattr(ui, "launch_worker", lambda state: state)
    monkeypatch.setattr(ui, "job_config", lambda state: editor.source_config(state["module"]))
    monkeypatch.setattr(
        training_environment,
        "cuda_environment",
        lambda _gpus: {"CUDA_VISIBLE_DEVICES": "test-gpu", **training_environment.CUDA_SETTINGS},
    )
    state = ui.start_bc_job(preparation)
    directory = ui.job_directory(state["id"])
    directory.mkdir()
    ui.atomic_json(directory / "state.json", state)
    (directory / "ready").touch()
    stages = []

    def run_stage(_directory, current, label, command, _env):
        if "scripts.training_ui_bc" in command:
            bc_ui.prepare_run(directory)
        else:
            norm = Path(current["norm_dir"])
            assert (norm / "norm_stats.json").is_file()
            assert current["data"]["norm_provenance"] == "verified"
            if label == "训练中":
                assert command[-2:] == ["--wandb-mode", "offline"]
                assert not list(observations)
                assert _env["PI05_UI_QUEUE_JOB"] == state["id"]
        stages.append(label)

    monkeypatch.setattr(ui, "run_stage", run_stage)
    ui.worker(state["id"])
    assert ui.read_job(state["id"])["status"] == "completed"
    assert stages == ["冻结数据、生成配置与归一化统计", "校验数据", "核对数据与统计", "训练中"]


@pytest.mark.parametrize("change", ["count", "ratio", "rtc", "stats", "views"])
def test_reject_invalid_bc_inputs_before_enqueuing(preparation, change):
    request = copy.deepcopy(preparation)
    if change == "count":
        request["bc"]["expected_demo_episodes"] = True
    elif change == "ratio":
        request["bc"]["bc_weight"] = float("nan")
    elif change == "rtc":
        request["values"]["rtc_max_delay"] = 1
    elif change == "stats":
        request["stats_batch_size"] = 0
    else:
        request["bc"]["video_views"] = True
    with pytest.raises(ValueError, match="正整数|有限正数|RTC=0|RGB"):
        bc_ui.validate_request(request)


def test_stopped_preparation_never_runs_later_stages(preparation, monkeypatch):
    monkeypatch.setattr(ui, "launch_worker", lambda state: state)
    state = ui.start_bc_job(preparation, prepare_only=True)
    directory = ui.job_directory(state["id"])
    directory.mkdir()
    ui.atomic_json(directory / "state.json", state)
    (directory / "ready").touch()

    def stopped(*_args):
        raise ui.StopRequestedError

    monkeypatch.setattr(ui, "run_stage", stopped)
    ui.worker(state["id"])
    assert ui.read_job(state["id"])["status"] == "stopped"
    assert not (directory / "bc_result.json").exists()
    assert not Path(state["checkpoint_dir"]).exists()


def test_reason_filter_uses_episode_provenance_and_rejects_mixed_or_unknown(tmp_path, monkeypatch):
    from openpi.training import dagger_bc

    roots = []
    for name, reasons in [("early", ["F01_early"]), ("retry", ["F02_retry"]), ("roll", ["F03_roll"])]:
        root = tmp_path / name
        (root / "meta").mkdir(parents=True)
        (root / "processing").mkdir()
        (root / "meta/info.json").write_text(json.dumps({"output_profile": dagger_bc.ALIGNED_PROFILE}))
        (root / "meta/episodes.jsonl").write_text(
            "\n".join(json.dumps({"episode_index": i}) for i in range(len(reasons)))
        )
        for i, reason in enumerate(reasons):
            (root / f"processing/episode_{i:06d}.json").write_text(json.dumps({"reason_code": reason}))
        roots.append(root)
    monkeypatch.setattr(dagger_bc, "expand_bc_roots", lambda _: roots)
    assert bc_ui.selected_bc_roots([str(tmp_path)], ["F02_retry"]) == [roots[1]]
    assert bc_ui.selected_bc_roots([str(tmp_path)], ["F01_early", "F03_roll"]) == [roots[0], roots[2]]
    (roots[1] / "meta/episodes.jsonl").write_text('{"episode_index": 0}\n{"episode_index": 1}\n')
    (roots[1] / "processing/episode_000001.json").write_text(json.dumps({"reason_code": "F01_early"}))
    with pytest.raises(ValueError, match="混合类别"):
        bc_ui.selected_bc_roots([str(tmp_path)], ["F02_retry"])
    (roots[1] / "processing/episode_000001.json").write_text(json.dumps({"reason_code": "F04_other"}))
    with pytest.raises(ValueError, match="不受支持"):
        bc_ui.selected_bc_roots([str(tmp_path)], ["F02_retry"])


def test_reason_selection_validation(preparation):
    for reasons in ([], ["F04_other"], ["F02_retry", "F02_retry"]):
        preparation["bc"]["reasons"] = reasons
        with pytest.raises(ValueError, match="类别"):
            bc_ui.validate_request(preparation)


def test_reason_selection_changes_versions_and_reuses_identical_selection(preparation, tmp_path, monkeypatch):
    # Hold the delivery fixed to verify that the selection itself participates in versioning.
    monkeypatch.setattr(bc_ui, "selected_bc_roots", lambda roots, _reasons: [Path(p) for p in roots])
    preparation["bc"]["reasons"] = ["F02_retry"]
    retry = prepare_at(tmp_path, preparation, "retry")
    repeated = prepare_at(tmp_path, preparation, "retry_again")
    preparation["bc"]["reasons"] = ["F01_early", "F02_retry"]
    expanded = prepare_at(tmp_path, preparation, "expanded")
    assert retry["input_fingerprint"] == repeated["input_fingerprint"]
    assert repeated["statistics"] == "已验证，可复用"
    assert retry["input_fingerprint"] != expanded["input_fingerprint"]
    assert retry["norm_dir"] != expanded["norm_dir"]
    assert expanded["statistics"] == "已重新计算"
