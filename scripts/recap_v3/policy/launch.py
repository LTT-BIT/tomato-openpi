from scripts.recap_v3.policy.common32 import *
import signal, fcntl

runpy = "/mnt/data/public_tools/training/environments/pi05/20261014/run-python"
frozen = str(CODE)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Explicit opt-in launcher; never invoked during archival")
    parser.add_argument("mode", choices=["smoke", "formal"])
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    if args.mode == "smoke":
        J.mkdir(parents=True, exist_ok=True)
        assert not (J / "running.json").exists() and not F.exists() and not S.exists()
    lock = open(J / "job.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    smoke = sys.argv[1] == "smoke"
    if smoke:
        assert not F.exists()
        idle, raw = select()
        qty = next(n for n in [8, 4, 2] if len(idle) >= n)
        ids = idle[:qty]
        put(J / "device-selection.json", dict(raw=raw, ids=ids, time=now()))
    else:
        result = read(J / "smoke-result.json")
        ids = result["devices"]
        assert result["passed"] and result["projected_hours"] <= 10 and not F.exists()
        put(
            J / "approved-launch.json",
            dict(
                smoke_sha256=sha(J / "smoke-result.json"),
                time=now(),
                global_batch=32,
                num_train_steps=20000,
                devices=ids,
                workers=selected_workers()["workers"],
                override="user authorized after smoke if projection <= 10 h",
            ),
        )
    mode = "smoke" if smoke else "formal"
    for attempt in range(3):
        free, raw = select()
        assert set(ids).issubset(free), raw
        tok = mode + "-" + str(time.time_ns())
        env = dict(
            os.environ,
            JAX_PLATFORMS="cuda",
            CUDA_VISIBLE_DEVICES=",".join(ids),
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            WANDB_MODE="offline",
            WANDB_DIR=str(J),
            WANDB_CACHE_DIR=str(J / "wandb-cache"),
            WANDB_DATA_DIR=str(J / "wandb-data"),
            PI05_LAUNCH_ID=tok,
            JAX_COMPILATION_CACHE_DIR=str(J / "jax-cache"),
            HF_DATASETS_DISABLE_PROGRESS_BARS="1",
            PYTHONWARNINGS="ignore",
        )
        env.pop("PI05_RGB_FRAME_CACHE", None)
        log = J / (tok + ".log")
        with log.open("x") as target:
            p = subprocess.Popen(
                [runpy, frozen, "-u", "-m", "scripts.recap_v3.policy.train32", mode, tok],
                env=env,
                stdout=target,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            state = dict(
                pid=p.pid,
                driver_pid=os.getpid(),
                token=tok,
                mode=mode,
                started=now(),
                devices=ids,
                workers=selected_workers()["workers"],
                log=str(log),
            )
            put(J / "running.json", state)
            peak = {i: 0 for i in ids}
            last = time.time()
            while p.poll() is None:
                try:
                    lines = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=5,
                    )
                    for line in lines.splitlines():
                        i, m, u = map(str.strip, line.split(","))
                        if i in ids:
                            peak[i] = max(peak[i], int(m))
                    if time.time() - last > 5:
                        put(J / (tok + "-gpu.json"), dict(peak=peak, now=now(), current=lines))
                        last = time.time()
                except Exception as e:
                    print(e, flush=True)
                time.sleep(0.4 if smoke else 2)
            code = p.wait()
            state.update(exit_code=code, finished=now(), peak_MiB=peak)
            put(J / (tok + "-exit.json"), state)
            print(json.dumps(state), flush=True)
        if code == 0:
            if not smoke:
                assert (J / "trained.json").exists()
            return
        tail = log.read_text(errors="replace")[-2500:]
        print(tail, flush=True)
        if (
            smoke
            or attempt == 2
            or any(
                s in tail
                for s in [
                    "FloatingPointError",
                    "OSError",
                    "AssertionError",
                    "ValueError",
                    "out of memory",
                    "RESOURCE_EXHAUSTED",
                    "disk space",
                    "No space left",
                ]
            )
        ):
            break
        saved = (
            sorted(
                [int(x.name) for x in F.iterdir() if x.name.isdigit() and (J / f"checkpoint-{x.name}.json").exists()]
            )
            if F.exists()
            else []
        )
        if not saved:
            break
        last = saved[-1]
        ck = read(J / f"checkpoint-{last}.json")
        if seal(F / str(last)) != ck:
            break
        mode = "resume"
        time.sleep(8)
    raise RuntimeError("Stopped after failure. See attempt log.")


if __name__ == "__main__":
    main()
