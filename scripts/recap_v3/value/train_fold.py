from scripts.recap_v3.value.common import *
import os, time, argparse
import jax, jax.numpy as jnp, flax.nnx as nnx, optax
from flax import serialization
from openpi.training.recap_crossfit import episode_folds, split_fold, near_batches

assert all(d.platform == "cpu" for d in jax.devices())


class Head(nnx.Module):
    def __init__(self, dim, seed):
        rngs = nnx.Rngs(seed)
        self.hidden = nnx.Linear(dim, 256, rngs=rngs)
        self.out = nnx.Linear(256, 1, rngs=rngs)

    def __call__(self, x, key=None, training=False):
        h = jax.nn.gelu(self.hidden(x.astype(jnp.float32)))
        if training:
            h = jnp.where(jax.random.bernoulli(key, 0.8, h.shape), h / 0.8, 0.0)
        return self.out(h)[..., 0]


def run(f):
    start = time.time()
    out = BASE / f"fold-{f}"
    out.mkdir()
    meta, t = inputs()
    o = meta["config"]["head"]
    seed = 0
    labels = episode_folds(t, seed)
    train, inner, outer = split_fold(t, labels, f, seed, o["inner_validation_fraction"])
    uid = np.asarray(t["episode_uid"])
    old = {
        "train_uids": sorted(set(uid[train])),
        "inner_validation_uids": sorted(set(uid[inner])),
        "outer_test_uids": sorted(set(uid[outer])),
    }
    for name, mask in [("train_uids", train), ("inner_validation_uids", inner), ("outer_test_uids", outer)]:
        assert sorted(set(uid[mask])) == old[name]
    x, extra, stage, vocab = causal_x(meta, t)
    ids = np.flatnonzero(train)
    sums = np.zeros(2106, np.float64)
    squares = np.zeros(2106, np.float64)
    for a in range(0, len(ids), 8192):
        block = x[ids[a : a + 8192]].astype(np.float64)
        sums += block.sum(0)
        squares += np.square(block).sum(0)
    mean = sums / len(ids)
    var = np.maximum(squares / len(ids) - mean * mean, 0)
    scale = np.maximum(np.sqrt(var), 1e-6)
    np.savez(out / "normalization.npz", mean=mean, variance=var, scale=scale, training_rows=ids)
    # Mean/std are fit on this fold's training rows only.
    for a in range(0, len(x), 8192):
        x[a : a + 8192] = (x[a : a + 8192] - mean) / scale
    x = np.concatenate([x, extra], axis=1)
    del extra, block
    assert x.shape == (len(t), 2112) and np.isfinite(x).all()
    target = np.asarray(t["return_target"], np.float32)
    near = np.asarray(t["value_near_takeover"], bool)
    config = {
        "base_source_commit": COMMIT,
        "implementation_sha256": sha(__file__),
        "fold": f,
        "seed": seed,
        "head_seed": seed + f,
        "input_dim": 2112,
        "hidden_dim": 256,
        "outputs": 1,
        "base_features": 2106,
        "causal_extra": {
            "elapsed": "source_frame_index/9672 retained 30Hz step count; not divided by final episode length",
            "stage_vocabulary": vocab,
            "unknown_stage_prefix_reencoded_cpu": 537,
        },
        "standardization": "original 2106 dimensions only; train rows only; time /9672 and one-hot retained as defined",
        "normalization_sha256": sha(out / "normalization.npz"),
        "optimizer": "AdamW",
        "learning_rate": 1e-4 / 3,
        "weight_decay": 0.01,
        "decay_mask": "all parameters",
        "dropout": 0.2,
        "dropout_location": "after hidden GELU; disabled for validation/OOF",
        "batch_size": 256,
        "near_quota": 64,
        "max_epochs": 100,
        "patience": 10,
        "min_delta": 1e-6,
        "huber_delta": 1.0,
        "MC_gamma": GAMMA,
        "MC_bootstrap": False,
        "single_training_change_from_v2": "discounted MC target only",
        "C": 150,
        "early_pre_window": "advantage",
        "backend": "CPU",
        "feature_sha256": read(CACHE / "features-full349/manifest.json")["feature_sha256"],
        "fold_plan": old,
        "causal_overlay_sha256": sha(BASE / "causal-overlay/features.npy"),
    }
    put(out / "config.json", config)
    head = Head(2112, seed + f)
    opt = nnx.Optimizer(head, optax.adamw(1e-4 / 3, weight_decay=0.01))
    basekey = jax.random.key(20261211 + f)

    @nnx.jit
    def update(h, op, a, b, key):
        def loss(model):
            return optax.huber_loss(model(a, key=key, training=True), b, delta=1.0).mean()

        loss, grad = nnx.value_and_grad(loss)(h)
        op.update(grad)
        return loss

    forward = nnx.jit(lambda h, a: h(a, training=False))

    def predict(indices):
        vals = np.empty(len(indices), np.float32)
        for i in range(0, len(indices), 1024):
            ix = indices[i : i + 1024]
            batch = x[ix]
            batch = (
                np.concatenate([batch, np.repeat(batch[-1:], 1024 - len(batch), axis=0)], axis=0)
                if len(batch) < 1024
                else batch
            )
            vals[i : i + len(ix)] = np.asarray(forward(head, jnp.asarray(batch)))[: len(ix)]
        return vals

    inner_ids = np.flatnonzero(inner)
    best = float("inf")
    bad = 0
    best_epoch = None
    step = 0
    for ep in range(100):
        if bad >= 10:
            break
        total_loss = 0.0
        batches = 0
        for ix in near_batches(train, near, 256, 0.25, seed, f, ep):
            assert int(near[ix].sum()) == 64 and train[ix].all()
            key = jax.random.fold_in(basekey, step)
            loss = update(head, opt, jnp.asarray(x[ix]), jnp.asarray(target[ix]), key)
            step += 1
            total_loss += float(loss)
            batches += 1
        pred = predict(inner_ids)
        err = np.abs(pred - target[inner_ids])
        score = float(np.where(err <= 1, 0.5 * err**2, err - 0.5).mean())
        assert np.isfinite(score)
        improve = score < best - 1e-6
        if improve:
            best = score
            best_epoch = ep + 1
            bad = 0
        else:
            bad += 1
        directory = out / f"epoch-{ep + 1:03d}"
        directory.mkdir()
        state = {
            "epoch": ep + 1,
            "step": step,
            "best_loss": best,
            "best_epoch": best_epoch,
            "bad_epochs": bad,
            "fold": f,
            "dropout_key_base": 20261211 + f,
        }
        (directory / "checkpoint.msgpack").write_bytes(
            serialization.to_bytes(
                jax.device_get({"head": nnx.state(head).to_pure_dict(), "optimizer": nnx.state(opt).to_pure_dict()})
            )
        )
        put(directory / "state.json", state)
        put(
            directory / "_SUCCESS",
            {"checkpoint_sha256": sha(directory / "checkpoint.msgpack"), "state_sha256": sha(directory / "state.json")},
        )
        row = {
            **state,
            "inner_validation_huber": score,
            "train_huber_mean": total_loss / batches,
            "train_huber_last": float(loss),
            "near_fraction": 0.25,
            "batches": batches,
            "elapsed_s": time.time() - start,
        }
        with (out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        put(out / "progress.json", row)
        print(json.dumps(row), flush=True)
    selected = out / f"epoch-{best_epoch:03d}"
    payload = serialization.msgpack_restore((selected / "checkpoint.msgpack").read_bytes())
    st = nnx.state(head)
    st.replace_by_pure_dict(payload["head"])
    nnx.update(head, st)
    test_ids = np.flatnonzero(outer)
    pred = predict(test_ids)
    assert np.isfinite(pred).all()
    np.save(out / "oof_indices.npy", test_ids)
    np.save(out / "oof_values.npy", pred)
    put(
        out / "report.json",
        {
            "status": "COMPLETE",
            "fold": f,
            "trained_epochs": state["epoch"],
            "best_epoch": best_epoch,
            "best_inner_validation_huber": best,
            "stop_reason": "patience" if bad >= 10 else "max_epochs",
            "last_completed_epoch": state["epoch"],
            "steps": step,
            "elapsed_s": time.time() - start,
            "checkpoint_sha256": sha(selected / "checkpoint.msgpack"),
            "outer_MAE": float(np.abs(pred - target[test_ids]).mean()),
            "outer_RMSE": float(np.sqrt(np.mean((pred - target[test_ids]) ** 2))),
            "OOF_values_sha256": sha(out / "oof_values.npy"),
            "normalization_training_frames": len(ids),
            "near_sampling_exact": True,
            "backend": "CPU",
            "normalization_zero_variance_columns": int((var < 1e-12).sum()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, required=True)
    run(p.parse_args().fold)
