import sys, os, json, hashlib, datetime, dataclasses, time, subprocess, shutil
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
J = Path(os.environ["RECAP_POLICY_RUN_DIR"])
P = CODE / "training_configs/experiments/tomato_sharpa/recap"
V = Path(os.environ.get("PI05_RECAP_EXPERIENCE", "/home/mengxiang/workspace/training_runtimes/conditions-v3"))
F = Path("/home/mengxiang/workspace/code/tomato-openpi-sharpa/checkpoints/pi05_franka_sharpa_recap_v3_lora") / J.name
S = F.with_name("smoke5_" + F.name)


def read(path):
    return json.loads(Path(path).read_text())


def put(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp" + str(os.getpid()))
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve(workers, gpus, smoke=False, resume=False):
    from training_configs.experiments.tomato_sharpa.recap.policy_config import build_config
    from scripts.train import should_save_checkpoint

    ref = read(P / "b32_s20000.json")
    assert sha(V / "frames.parquet") == "cc70887248a02979773d4e09ac21c17c84503183e03eae320bcc2305e8507364"
    assert sha(V / "manifest.json") == "e07d2664374f84fe7f015d8627299d90962690bd6355ba9bcf827031b82b1cc8"
    meta = read(V / "manifest.json")
    plan = meta["config"]
    assert plan["checkpoint"] == ref["base_checkpoint"] and plan["checkpoint"].endswith("/15000")
    assert (
        sha(plan["norm_file"])
        == ref["norm_sha256"]
        == "a623ccc815822fe086d66e8c2ce6f65d0f948189bb28ca49fb875506e95f5386"
    )
    assert (
        plan["discount_per_step"] == 1 - 1 / 300
        and plan["takeover_cost"] == 150
        and plan["early_pre_window"] == "advantage"
    )
    assert gpus in (8, 4, 2) and workers in (24, 32)
    c = build_config(devices=gpus)
    assert c.batch_size == 32 and c.num_train_steps == 20000 and c.model.advantage_condition_dropout == 0.3
    assert c.sampling_mode == "epoch_shuffle" and not c.sampling_groups and c.data_seed == 42001
    assert (
        dataclasses.asdict(c.lr_schedule) == ref["lr_schedule"] and dataclasses.asdict(c.optimizer) == ref["optimizer"]
    )
    assert not os.environ.get("PI05_RGB_FRAME_CACHE")
    notes = {
        "intentional_difference_from_main": "Freeze vision encoder and all projections. Train only VLM rank 16 and action expert rank 32 LoRA. This deliberately differs from main LoRA which also trains vision and projections.",
        "next_round_only": "recap_experience_policy.py:222-225 currently runs pipeline twice. Later share image, action and normalization work and tokenize prompts separately. No change this run.",
        "RGB_cache": False,
        "sample_budget": 640000,
    }
    c = dataclasses.replace(
        c,
        exp_name=(S if smoke else F).name,
        num_workers=workers,
        save_interval=2500,
        keep_period=2500,
        save_before_step=1,
        save_steps_before=(),
        save_interval_after=2500,
        overwrite=False,
        resume=resume,
        wandb_enabled=not smoke,
        policy_metadata={**c.policy_metadata, **notes},
    )
    assert [i + 1 for i in range(20000) if should_save_checkpoint(c, i, 0)] == list(range(2500, 20001, 2500))
    assert c.checkpoint_dir == (S if smoke else F).resolve()
    return c


def inventory(path):
    return {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def seal(path):
    step = int(path.name)
    assert (path / "_CHECKPOINT_METADATA").is_file() and (path / "params").is_dir() and (path / "train_state").is_dir()
    file = J / f"{path.parent.name}-{step}-SHA256.json"
    hashes = inventory(path)
    if file.exists():
        assert read(file) == hashes
    else:
        put(file, hashes)
    return dict(step=step, path=str(path), files=len(hashes), manifest=str(file), sha256=sha(file))


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def select():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu,uuid", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    free = []
    for x in raw.splitlines():
        i, m, used, u, uuid = map(str.strip, x.split(","))
        if "RTX PRO 5000 72GB" in m and int(used) == int(u) == 0 and uuid not in busy:
            free.append(i)
    return free, raw


def selected_workers():
    a, b = [read(J / f"loader-{w}.json") for w in (24, 32)]
    assert a["row_identity_sha256"] == b["row_identity_sha256"]
    assert all(x["warmup_samples"] + x["measured_samples"] == 2048 for x in (a, b))
    return max([a, b], key=lambda x: x["aggregate_fps"])
