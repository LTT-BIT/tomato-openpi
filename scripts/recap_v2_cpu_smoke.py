"""CPU-only real LeRobot/preprocessing/strict weight audit; no real VLA extraction."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa

from openpi.models.model import restore_params
from openpi.models.recap_value import train_step
from openpi.training.recap import digest
from openpi.training.recap_experience_policy import ExperienceDataset
from openpi.training.recap_experience_policy import checkpoint_config
from openpi.training.recap_experience_policy import checkpoint_data
from openpi.training.recap_experience_policy import load_experience
from openpi.training.recap_experience_policy import strict_fullft_to_lora
from openpi.training.recap_experience_value import create_head
from openpi.training.recap_experience_value import new_output
from openpi.training.recap_experience_value import restore_state
from openpi.training.recap_experience_value import save_state


def smoke(inputs, output, *, check_weights=False):
    if any(d.platform != "cpu" for d in jax.devices()):
        raise ValueError("Set JAX_PLATFORMS=cpu")
    meta, table = load_experience(inputs)
    output = new_output(output, meta)
    plan = meta["config"]
    base = checkpoint_config(plan)
    data = checkpoint_data(plan, base.model)
    data = replace(data, recap_experience_root=str(inputs))
    dataset = ExperienceDataset(data, base.model, features_only=True)
    demos = [i for i, e in enumerate(meta["episodes"]) if e["role"] == "demo"][:2]
    daggers = [i for i, e in enumerate(meta["episodes"]) if e["role"] == "dagger"][:2]
    starts = np.r_[0, dataset.ends[:-1]]
    valid = np.asarray(table["action_valid"], bool)
    indices = []
    for i in demos + daggers:
        candidates = np.flatnonzero(valid[starts[i] : dataset.ends[i]])
        indices.append(int(starts[i] + candidates[min(10, len(candidates) - 1)]))
    states = []
    rows = []
    for i in indices:
        raw, ep = dataset.raw(i)
        sample = dataset[i]
        assert sample["state"].shape == (58,)
        assert sample["actions"].shape == (50, 58)
        assert len(sample["image"]) == 4
        assert np.isfinite(sample["actions"]).all()
        states.append(sample["state"])
        rows.append(
            {
                "episode_uid": ep["episode_uid"],
                "role": ep["role"],
                "frame": int(dataset.frame_ids[i, 1]),
                "image_shapes": {k: list(v.shape) for k, v in sample["image"].items()},
                "norm_sha256": digest(plan["norm_file"]),
            }
        )
    policy_checks = []
    original = dataset.table
    for label in (None, 0, 1):
        dataset.table = original.set_column(
            original.column_names.index("condition"), "condition", pa.array([label] * len(original), type=pa.int8())
        )
        dataset.features_only = False
        for i in indices:
            sample = dataset[i]
            assert sample["bc_action_weight"].shape == (50, 58)
            assert sample["bc_action_weight"].sum() > 0
            same = np.array_equal(sample["tokenized_prompt"], sample["unconditioned_tokenized_prompt"])
            assert same == (label is None)
        policy_checks.append(
            {
                "synthetic_condition": label,
                "samples": len(indices),
                "action_supervision_preserved": True,
                "stage_only_tokens_available": True,
            }
        )
    dataset.table = original
    dataset.features_only = True
    # Head contract only: zero prefix explicitly replaces expensive VLA encoding.
    # These are NOT real VLA features and are never published as a feature cache.
    x = jnp.asarray(np.concatenate([np.zeros((len(states), 2048)), states], axis=1), jnp.float32)
    y = jnp.asarray(np.asarray(table["return_target"])[indices], jnp.float32)
    options = plan["head"]
    head, optimizer = create_head(options, 0)
    update = nnx.jit(lambda h, o: train_step(h, o, x, y, jnp.ones(len(x), bool), objective="return"))
    before = np.asarray(head(x))
    loss = update(head, optimizer)
    assert np.isfinite(loss)
    assert not np.array_equal(before, np.asarray(head(x)))
    save_state(output, head, optimizer, {"completed_epochs": 0, "step": 1})
    restored, optimizer2 = create_head(options, 99)
    restore_state(output, restored, optimizer2)
    np.testing.assert_array_equal(head(x), restored(x))
    update(head, optimizer)
    update(restored, optimizer2)
    for a, b in zip(jax.tree.leaves(nnx.state(head)), jax.tree.leaves(nnx.state(restored)), strict=True):
        np.testing.assert_array_equal(a, b)
    report = {
        "cpu_only": True,
        "formal_training_started": False,
        "actual_vla_features_extracted": False,
        "prefix_stub": "zeros; head contract smoke only, not a valid feature cache",
        "actual_lerobot_samples": rows,
        "in_memory_condition_contract_tests": policy_checks,
        "head_forward_backward_save_resume": True,
        "loss": float(loss),
    }
    if check_weights:
        full = restore_params(Path(plan["checkpoint"]) / "params", restore_type=np.ndarray)
        lora = checkpoint_config(plan, lora=True)
        ref = nnx.eval_shape(lambda: nnx.state(lora.model.create(jax.random.key(0))).to_pure_dict())
        loaded = strict_fullft_to_lora(full, ref)
        import flax.traverse_util

        old = flax.traverse_util.flatten_dict(full, sep="/")
        new = flax.traverse_util.flatten_dict(loaded, sep="/")
        for key, v in old.items():
            np.testing.assert_array_equal(v.astype(new[key].dtype), new[key])
        adapters = [k for k in new if k not in old]
        assert adapters
        assert all("lora" in k for k in adapters)
        assert all(np.all(new[k] == 0) for k in adapters if k.endswith("lora_b"))
        report["fullft_lora"] = {
            "base_leaves": len(old),
            "adapter_leaves": len(adapters),
            "all_base_values_preserved": True,
            "all_lora_b_zero": True,
            "random_base_completion": False,
        }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--check-weights", action="store_true")
    a = p.parse_args()
    smoke(a.inputs, a.output, check_weights=a.check_weights)
