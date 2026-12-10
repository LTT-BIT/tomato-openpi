"""Single-head MC Huber fitting and post-Value diagnostics for v2."""

import json
from pathlib import Path

from flax import serialization
import flax.nnx as nnx
import jax
import numpy as np
import optax

from openpi.models.recap_value import ScalarValueHead
from openpi.models.recap_value import encode_observation
from openpi.training.recap import digest
from openpi.training.recap_experience_policy import ExperienceDataset
from openpi.training.recap_experience_policy import checkpoint_config
from openpi.training.recap_experience_policy import checkpoint_data
from openpi.training.recap_experience_policy import load_experience


def new_output(output, meta):
    output = Path(output).resolve()
    protected = [Path(meta["config"]["local_root"]), Path(meta["config"]["checkpoint"])]
    protected += [Path(e["root"]) for e in meta["episodes"]]
    if output.exists() or any(output.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("A new directory outside source datasets/checkpoint is required")
    output.mkdir(parents=True)
    return output


def gpu_gate(approved):
    if not approved:
        raise ValueError("GPU resource report and explicit authorization required before execution")
    import socket

    if socket.gethostname() != "dsw-933214-549498ff47-n978s":
        raise ValueError("This validation command is restricted to server 29")
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise ValueError("Select exactly one previously confirmed idle GPU via CUDA_VISIBLE_DEVICES")


def extract(inputs, output, *, batch_size=8, approved=False):
    gpu_gate(approved)
    meta, table = load_experience(inputs)
    output = new_output(output, meta)
    plan = meta["config"]
    base = checkpoint_config(plan)
    from openpi.models.model import Observation
    from openpi.models.model import restore_params

    backbone = base.model.load(restore_params(Path(plan["checkpoint"]) / "params"), remove_extra_params=False)
    backbone.eval()
    data = checkpoint_data(plan, base.model)
    from dataclasses import replace

    data = replace(
        data, recap_experience_root=str(inputs), recap_experience_manifest_sha256=digest(Path(inputs) / "manifest.json")
    )
    dataset = ExperienceDataset(data, base.model, features_only=True)
    features = np.lib.format.open_memmap(
        output / "features.npy", mode="w+", dtype=np.float32, shape=(len(dataset), plan["head"]["input_dim"])
    )
    encode = nnx.jit(encode_observation)
    for start in range(0, len(dataset), batch_size):
        samples = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        n = len(samples)
        samples += [samples[-1]] * (batch_size - n)
        batch = jax.tree.map(lambda *a: np.stack(a), *samples)
        features[start : start + n] = np.asarray(encode(backbone, Observation.from_dict(batch)))[:n]
        if not np.isfinite(features[start : start + n]).all():
            raise ValueError("Nonfinite VLA features")
        features.flush()
        print(json.dumps({"completed": start + n, "total": len(dataset)}), flush=True)
    from openpi.training.recap_features import checkpoint_identity

    manifest = {
        "schema": "recap-experience-features-v2",
        "backbone_sha256": checkpoint_identity(Path(plan["checkpoint"]) / "params"),
        "rows": len(table),
        "experience_manifest_sha256": digest(Path(inputs) / "manifest.json"),
        "checkpoint": plan["checkpoint"],
        "norm_sha256": plan["norm_sha256"],
        "conditioned": False,
        "prompt_field": "stage_prompt",
        "dagger_prompt_source": "recorded_stage mapping with explicit stage_filled audit",
        "feature_sha256": digest(output / "features.npy"),
        "preprocessing": "checkpoint in_hand204_b_crop + named canonical source aliases",
        "episode_uids": sorted(set(table["episode_uid"].to_pylist())),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "_SUCCESS").write_text(digest(output / "manifest.json"))
    return manifest


def load_cache(cache, inputs):
    meta, table = load_experience(inputs)
    cache = Path(cache)
    c = json.loads((cache / "manifest.json").read_text())
    if (
        (cache / "_SUCCESS").read_text() != digest(cache / "manifest.json")
        or c["schema"] != "recap-experience-features-v2"
        or c["experience_manifest_sha256"] != digest(Path(inputs) / "manifest.json")
        or c["checkpoint"] != meta["config"]["checkpoint"]
        or c["norm_sha256"] != meta["config"]["norm_sha256"]
        or c["conditioned"]
        or c.get("prompt_field") != "stage_prompt"
        or digest(cache / "features.npy") != c["feature_sha256"]
    ):
        raise ValueError("Feature cache provenance differs")
    x = np.load(cache / "features.npy", mmap_mode="r")
    if x.shape != (len(table), meta["config"]["head"]["input_dim"]) or not np.isfinite(x).all():
        raise ValueError("Incomplete feature coverage")
    identity = c["backbone_sha256"]
    if len(identity) != 64 or any(ch not in "0123456789abcdef" for ch in identity):
        raise ValueError("Explicit frozen backbone fingerprint required")
    # Fitting the small Head locally needs only this sealed cache and MC table,
    # not the remote 12GB backbone or the original videos.
    return x, meta, table, c


def create_head(options, seed):
    head = ScalarValueHead(options["input_dim"], hidden_dim=options["hidden_dim"], rngs=nnx.Rngs(seed))
    optimizer = nnx.Optimizer(head, optax.adam(options["learning_rate"]))
    return head, optimizer


def save_state(output, head, optimizer, state):
    Path(output, "checkpoint.msgpack").write_bytes(
        serialization.to_bytes(
            jax.device_get({"head": nnx.state(head).to_pure_dict(), "optimizer": nnx.state(optimizer).to_pure_dict()})
        )
    )
    Path(output, "sampling_state.json").write_text(json.dumps(state))


def restore_state(root, head, optimizer):
    payload = serialization.msgpack_restore(Path(root, "checkpoint.msgpack").read_bytes())
    for obj, key in ((head, "head"), (optimizer, "optimizer")):
        state = nnx.state(obj)
        state.replace_by_pure_dict(payload[key])
        nnx.update(obj, state)
    return json.loads(Path(root, "sampling_state.json").read_text())


def fit(cache, inputs, output, *, seed=0, resume=None, approved=False, device="cpu"):
    if device == "gpu":
        gpu_gate(approved)
    elif device != "cpu" or any(d.platform != "cpu" for d in jax.devices()):
        raise ValueError("CPU fitting requires JAX_PLATFORMS=cpu; GPU use requires explicit approval")
    x, meta, table, c = load_cache(cache, inputs)
    output = new_output(output, meta)
    from openpi.training.recap_crossfit import fit_crossfit

    return fit_crossfit(x, meta, table, c, cache, inputs, output, seed, resume)


def value_metrics(table, predictions, validation, *, n=50, denom=9672):
    """Paired residual = (V[t+n]-V[t]) - (G[t+n]-G[t]), never cross episodes."""
    v = np.asarray(predictions, float)
    g = np.asarray(table["return_target"], float)
    uid = np.asarray(table["episode_uid"])
    validation = np.asarray(validation, bool)
    if v.shape != g.shape or not np.isfinite(v).all() or not validation.any():
        raise ValueError("Aligned predictions and nonempty validation required")
    errors = v - g
    i = np.arange(max(len(v) - n, 0))
    j = i + n
    valid = (uid[i] == uid[j]) & validation[i] & validation[j]
    residual = errors[j[valid]] - errors[i[valid]]
    std = float(np.std(residual)) if len(residual) else None
    mae = float(np.mean(np.abs(errors[validation])))
    rmse = float(np.sqrt(np.mean(errors[validation] ** 2)))
    return {
        "validation_frames": int(validation.sum()),
        "validation_mae": mae,
        "validation_rmse": rmse,
        "paired_residual_definition": "(V(t+50)-V(t))-(G(t+50)-G(t)); same episode, validation only",
        "paired_residual_pairs": len(residual),
        "paired_residual_std": std,
        "fifty_step_scale": 50 / denom,
        "takeover_scale": 150 / denom,
        "std_over_fifty_step_scale": None if std is None else std / (50 / denom),
        "std_over_takeover_scale": None if std is None else std / (150 / denom),
    }
