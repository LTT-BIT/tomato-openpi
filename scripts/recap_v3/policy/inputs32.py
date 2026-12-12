from scripts.recap_v3.policy.common32 import *
import numpy as np


class Provenance:
    # Add dataset identifier required only by the reproducibility CSV writer.
    def __init__(self, src, repo):
        self.src = src
        self.repo = repo

    def __len__(self):
        return len(self.src)

    def source_identity(self):
        meta, ids = self.src.source_identity()
        return {**meta, "repo_id": self.repo}, ids


def load(c, shard, resume):
    from openpi.training import data_loader as dl, reproducibility as rp

    print("validating inputs", now(), flush=True)
    pre = c.data.preflight(c)
    loader = dl.create_data_loader(c, sharding=shard, shuffle=True)
    src = loader._source_dataset
    sampler = loader._data_loader.plan_sampler
    plan = sampler.indices
    assert len(plan) == 640000 and len(np.unique(plan)) == 640000
    print("writing or checking reproducibility", now(), flush=True)
    rep = rp.prepare_run(c, loader.data_config(), Provenance(src, loader.data_config().repo_id), plan, resuming=resume)
    t = src.table
    role = np.asarray(t["role"])
    hum = np.asarray(t["is_human"], bool)
    policy = np.asarray(t["is_policy"], bool)
    assert not np.any(hum & policy & (role == "dagger"))
    code = np.where(role == "demo", 0, np.where(policy, 1, np.where(hum, 2, 3))).astype("int8")
    labels = np.asarray(t["condition"].fill_null(-1), np.int8)
    assert np.all(np.isin(labels, [-1, 0, 1]))
    return loader, plan, code, labels, pre, rep


def groups(rows, role, labels, out):
    v = np.asarray(out["samples"], float)
    active = np.asarray(out["active"], bool)
    drop = np.asarray(out["drop"], bool)
    assert v.shape == active.shape == drop.shape == (32,)
    if not np.isfinite(v).all() or not np.isfinite([out[k] for k in ("loss", "grad_norm", "param_norm")]).all():
        raise FloatingPointError("Nonfinite loss or gradient")
    assert np.all(v[~active] == 0) and np.isclose(v.mean(), out["loss"], rtol=3e-6, atol=1e-7)
    r = role[rows]
    l = labels[rows]
    d = drop & (l != -1)
    masks = {
        "demo": r == 0,
        "dagger_policy": r == 1,
        "human": r == 2,
        "other": r == 3,
        "positive": l == 1,
        "negative": l == 0,
        "unconditioned": l == -1,
        "dropped": d,
        "seen_positive": (l == 1) & ~d,
        "seen_negative": (l == 0) & ~d,
        "seen_unconditioned": (l == -1) | d,
    }
    return {k: [float(v[m & active].sum()), int((m & active).sum()), int(m.sum())] for k, m in masks.items()}
