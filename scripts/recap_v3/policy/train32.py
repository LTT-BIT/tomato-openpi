from scripts.recap_v3.policy.common32 import *
import functools, itertools, contextlib


def param_hash(state):
    from flax import traverse_util
    import numpy as np

    result = {}
    for k, x in traverse_util.flatten_dict(state.params.to_pure_dict(), sep="/").items():
        a = np.asarray(x)
        result[k] = hashlib.sha256(a.tobytes()).hexdigest()
    return result


def digest(state):
    import numpy as np, jax

    h = hashlib.sha256()
    for leaf in jax.tree.leaves(state):
        a = np.asarray(leaf)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def run():
    smoke = sys.argv[1] == "smoke"
    resume = sys.argv[1] == "resume"
    token = sys.argv[2]
    assert sys.argv[1] in ["smoke", "formal", "resume"]
    import jax, numpy as np, wandb
    from flax import traverse_util
    from scripts import train
    from openpi.training import sharding, checkpoints, tracking, data_loader as dl, reproducibility as rp
    from scripts.recap_v3.policy.inputs32 import load, groups
    from scripts.recap_v3.policy.metrics_step import train_step

    dev = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(dev) == jax.device_count() and all(x.platform == "gpu" for x in jax.devices())
    w = selected_workers()
    c = resolve(w["workers"], len(dev), smoke, resume)
    if not smoke:
        proof = read(J / "smoke-result.json")
        assert proof["devices"] == dev and proof["passed"] and proof["projected_hours"] <= 10
        assert proof["training_files"] == {
            n: sha(SCRIPTS / n) for n in ["train32.py", "inputs32.py", "metrics_step.py", "common32.py"]
        }
        assert read(J / "approved-launch.json")["smoke_sha256"] == sha(J / "smoke-result.json")
    print("initializing", now(), dev, c.checkpoint_dir, flush=True)
    mesh = sharding.make_mesh(len(dev))
    data_s = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rep_s = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rng, init = jax.random.split(jax.random.key(c.seed))
    init = jax.random.key(c.model_seed)
    assert sha(Path(train.__file__)) == "03439edb8183eeba59e39a856fa96f913f49234cd4383d7eea393cc9fc2ec725"
    manager, resuming = checkpoints.initialize_checkpoint_dir(
        c.checkpoint_dir, keep_period=2500, overwrite=False, resume=resume
    )
    try:
        loader, plan, roles, labels, pre, rep = load(c, data_s, resume)
        print("loader created", now(), flush=True)
        state, param_s = train.init_train_state(c, init, mesh, resume=resume)
        if resume:
            state = checkpoints.restore_state(manager, state, loader)
        jax.block_until_ready(state)
        offset = int(state.step)
        if not resume:
            assert offset == 0
        else:
            assert offset > 0 and offset == manager.latest_step() and offset % 2500 == 0
        trainable = sorted(traverse_util.flatten_dict(state.params.filter(c.trainable_filter).to_pure_dict(), sep="/"))
        assert len(trainable) == 20 and all("lora" in k for k in trainable)
        before = param_hash(state) if smoke or not resume else None
        if not smoke and not resume:
            assert before == read(J / "smoke-start.json")
        if smoke:
            put(J / "smoke-start.json", before)
        print("model ready", now(), "step", offset, flush=True)
        step_fn = jax.jit(
            functools.partial(train_step, c),
            in_shardings=(rep_s, param_s, data_s),
            out_shardings=(param_s, rep_s),
            donate_argnums=(1,),
        )
        loader.seek(offset)
        it = iter(loader)
        sampler = loader._data_loader.plan_sampler
        assert np.array_equal(list(itertools.islice(iter(sampler), 32)), plan[offset * 32 : offset * 32 + 32])
        log = J / (token + ".jsonl")
        with (
            contextlib.nullcontext() if smoke else tracking.session(c, resuming=resume, start_step=offset),
            log.open("x", buffering=1) as fp,
        ):
            print("starting real CPU workers", now(), flush=True)
            with dl._cpu_worker_environment():
                batch = next(it)
            jax.block_until_ready(batch)
            print("first batch ready", now(), flush=True)
            recent = []
            origin = time.monotonic()
            clock = origin
            for k in range(offset, 5 if smoke else 20000):
                if k != offset:
                    batch = next(it)
                    jax.block_until_ready(batch)
                start = time.monotonic()
                assert len(batch) == 4 and batch[1].shape == (32, 50, 58) and np.all(np.asarray(batch[2]) == 1)
                with sharding.set_mesh(mesh):
                    state, info = step_fn(rng, state, batch)
                jax.block_until_ready((state, info))
                out = jax.device_get(info)
                rows = plan[k * 32 : (k + 1) * 32]
                gr = groups(rows, roles, labels, out)
                end = time.monotonic()
                row = dict(
                    step=k + 1,
                    time=now(),
                    loss=float(out["loss"]),
                    grad=float(out["grad_norm"]),
                    sec=end - clock,
                    wait=start - clock,
                    compute=end - start,
                    groups=gr,
                )
                clock = end
                fp.write(json.dumps(row, allow_nan=False) + "\n")
                recent.append(row)
                if len(recent) > 200:
                    recent.pop(0)
                if smoke or k < 5 or (k + 1) % 20 == 0:
                    j = {
                        "step": k + 1,
                        "token": token,
                        "time": row["time"],
                        "step_s": row["sec"],
                        "loss": row["loss"],
                        "grad": row["grad"],
                        "wall_s": end - origin,
                        "workers": w["workers"],
                        "devices": dev,
                    }
                    print(json.dumps(j), flush=True)
                    put(J / ("smoke-progress.json" if smoke else "progress.json"), j)
                if not smoke and (k + 1) % 10 == 0:
                    loginfo = {
                        "loss": np.mean([x["loss"] for x in recent[-10:]]),
                        "grad_norm": row["grad"],
                        "data_wait_s": row["wait"],
                        "step_s": row["sec"],
                    }
                    for key in gr:
                        total, count, sampled = np.sum([x["groups"][key] for x in recent[-10:]], axis=0)
                        if count:
                            loginfo["loss_by_group/" + key] = total / count
                        loginfo["valid/" + key] = count
                        loginfo["samples/" + key] = sampled
                    wandb.log(loginfo, step=k + 1)
                if not smoke and (k + 1) % 100 == 0:
                    if shutil.disk_usage(F.parent).free < 16 * 1024**3:
                        raise OSError("insufficient free disk space")
                if not smoke and k + 1 == 200:
                    a = recent[1:]
                    ss = np.mean([x["sec"] for x in a])
                    put(
                        J / "step200.json",
                        dict(
                            devices=dev,
                            workers=w["workers"],
                            batch_size=32,
                            time=now(),
                            loss_finite=True,
                            loss_mean=float(np.mean([x["loss"] for x in a])),
                            seconds_per_step=ss,
                            wait_fraction=np.mean([x["wait"] for x in a]) / ss,
                            remaining_h=ss * 19800 / 3600,
                        ),
                    )
                if not smoke and train.should_save_checkpoint(c, k, offset):
                    fp.flush()
                    os.fsync(fp.fileno())
                    checkpoints.save_state(manager, state, loader, k + 1)
                    manager.wait_until_finished()
                    put(J / f"checkpoint-{k + 1}.json", seal(F / str(k + 1)))
                    print("saved", k + 1, now(), flush=True)
                    clock = time.monotonic()
            if smoke:
                after = param_hash(state)
                changed = sorted(k for k in before if before[k] != after[k])
                assert changed == trainable
                assert int(state.step) == 5
                h = digest(state)
                checkpoints.save_state(manager, state, loader, 5)
                manager.wait_until_finished()
                rest = checkpoints.restore_state(manager, state, loader, 5)
                jax.block_until_ready(rest)
                assert int(rest.step) == 5 and digest(rest) == h
                next_batch = next(it)
                expected = digest(next_batch)
                loader.seek(5)
                assert np.array_equal(list(itertools.islice(iter(sampler), 32)), plan[160:192])
                with dl._cpu_worker_environment():
                    actual = digest(next(iter(loader)))
                assert actual == expected
                mean = float(np.mean([x["sec"] for x in recent[1:]]))
                projected = max(mean, 32 / w["aggregate_fps"]) * 20000 / 3600
                result = dict(
                    passed=True,
                    devices=dev,
                    workers=w["workers"],
                    batch_size=32,
                    fsdp=len(dev),
                    steps=5,
                    stable_mean_s=mean,
                    projected_hours=projected,
                    wait_s=float(np.mean([x["wait"] for x in recent[1:]])),
                    step_times=[x["sec"] for x in recent],
                    losses=[x["loss"] for x in recent],
                    gradients=[x["grad"] for x in recent],
                    changed_lora_leaves=changed,
                    frozen_leaves=len(before) - len(changed),
                    state_sha256=h,
                    restored_equal=True,
                    next_batch_sha256=actual,
                    next_batch_equal=True,
                    next_position=160,
                    checkpoint=seal(S / "5"),
                    preflight=pre,
                    sampling=rep,
                    training_files={
                        n: sha(SCRIPTS / n) for n in ["train32.py", "inputs32.py", "metrics_step.py", "common32.py"]
                    },
                    notes=c.policy_metadata,
                    finished=now(),
                )
                put(J / "smoke-result.json", result)
                print("SMOKE PASS", mean, projected, flush=True)
            else:
                assert int(state.step) == 20000
                assert manager.all_steps() == list(range(2500, 20001, 2500))
                put(
                    J / "trained.json",
                    dict(
                        steps=20000,
                        lr_last=float(c.lr_schedule.create()(19999)),
                        time=now(),
                        coverage=loader.sampling_progress(20000),
                        last_state_step=int(state.step),
                    ),
                )
    finally:
        manager.close()


if __name__ == "__main__":
    run()
