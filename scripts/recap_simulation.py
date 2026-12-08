"""Bounded real-VLA offline chain simulation. Never starts formal training/robot IO."""

import argparse
import json
from pathlib import Path

from flax import serialization
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.models.recap_value import ScalarValueHead
from openpi.models.recap_value import encode_observation
from openpi.models.recap_value import scalar_loss
from openpi.models.recap_value import train_step
from openpi.training.recap import digest
from openpi.training.recap import read_feedback
from openpi.training.recap import verify_v1
from openpi.training.recap_features import checkpoint_identity
from openpi.training.recap_features import load_backbone
from openpi.training.recap_head import load_features
from openpi.training.recap_inputs import ObservationTransform
from openpi.training.recap_inputs import V1Reader
from openpi.training.recap_inputs import observation_batch
from openpi.training.recap_policy import conditioned_actions
from openpi.training.recap_policy import policy_loss


def simulate(v1, features, params, model_spec, norm_file, output, *, source_map=None):
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    protected = Path(v1).resolve().parent.parent
    if output.resolve().is_relative_to(protected) or output.resolve().is_relative_to(Path(params).resolve()):
        raise ValueError("Simulation must not write into source datasets/checkpoints")
    x, uids, frames, metadata = load_features(features)
    if not 2 <= len(x) <= 64:
        raise ValueError("Offline diagnostic is explicitly bounded to 2..64 selected real rows")
    reader = V1Reader(v1, source_map=source_map)
    fingerprint = reader.fingerprint
    if metadata["source_manifest_sha256"] != fingerprint or checkpoint_identity(params) != metadata["backbone_sha256"]:
        raise ValueError("Simulation cache/VLA source identity mismatch")
    if (
        digest(norm_file) != metadata["norm_sha256"]
        or json.loads(Path(model_spec).read_text()) != metadata["model_spec"]
    ):
        raise ValueError("Simulation preprocessing identity differs from cache")
    backbone, config, spec = load_backbone(params, model_spec)
    transform = ObservationTransform(config, norm_file, use_quantiles=spec["use_quantile_norm"])
    try:
        feedback, _ = read_feedback(v1)
        labels = {
            (u, f): v
            for u, f, v in zip(
                feedback["episode_uid"].to_pylist(),
                feedback["source_frame_index"].to_pylist(),
                feedback["quality_label"].to_pylist(),
                strict=True,
            )
        }
        target = np.array([labels[(str(u), int(f))] for u, f in zip(uids, frames, strict=True)], np.float32)
        known = np.isfinite(target)
        if set(target[known]) != {0, 1}:
            raise ValueError("Simulation needs both real feedback classes")
        head = ScalarValueHead(x.shape[1], rngs=nnx.Rngs(73))
        optimizer = nnx.Optimizer(head, optax.adam(1e-4))
        initial = float(scalar_loss(head, jnp.asarray(x), jnp.asarray(target), jnp.asarray(known)))
        update = nnx.jit(train_step)
        for _ in range(8):
            update(head, optimizer, jnp.asarray(x), jnp.asarray(target), jnp.asarray(known))
        final = float(scalar_loss(head, jnp.asarray(x), jnp.asarray(target), jnp.asarray(known)))
        scores = np.asarray(head(jnp.asarray(x)))
        payload = serialization.to_bytes(jax.device_get(nnx.state(head).to_pure_dict()))
        restored = ScalarValueHead(x.shape[1], rngs=nnx.Rngs(74))
        state = nnx.state(restored)
        state.replace_by_pure_dict(serialization.msgpack_restore(payload))
        nnx.update(restored, state)
        np.testing.assert_array_equal(scores, np.asarray(restored(jnp.asarray(x))))
        position = reader.row_by_key[(str(uids[0]), int(frames[0]))]
        raw = reader.observation(position, config.image_keys)
        direct_count = metadata.get("batch_size", 1)
        direct_raw = [
            reader.observation(reader.row_by_key[(str(u), int(f))], config.image_keys)
            for u, f in zip(uids[:direct_count], frames[:direct_count], strict=True)
        ]
        direct_raw += [direct_raw[-1]] * (direct_count - len(direct_raw))
        observation, _ = observation_batch([transform(r) for r in direct_raw])
        direct = np.asarray(nnx.jit(encode_observation)(backbone, observation))[0]
        np.testing.assert_array_equal(direct, x[0])
        policy_row = int(np.flatnonzero(known)[0])
        position = reader.row_by_key[(str(uids[policy_row]), int(frames[policy_row]))]
        raw = reader.observation(position, config.image_keys)
        noise = jax.random.normal(jax.random.key(81), (1, config.action_horizon, 58))
        positive = conditioned_actions(
            backbone, transform, raw, jax.random.key(82), condition=1, noise=noise, delta_arms=spec["delta_arms"]
        )
        negative = conditioned_actions(
            backbone, transform, raw, jax.random.key(82), condition=0, noise=noise, delta_arms=spec["delta_arms"]
        )
        p = transform(raw, condition=1)
        n = transform(raw, condition=0)
        if np.array_equal(p["tokenized_prompt"], n["tokenized_prompt"]):
            raise AssertionError("Condition must reach actual VLA token inputs")
        # Only a forward loss diagnostic on real, existing masked action targets.
        actions, weights = reader.action_window(position, config.action_horizon, delta_arms=spec["delta_arms"])
        batch, action = observation_batch([transform(raw, condition=1, actions=actions)])
        loss = float(
            nnx.jit(policy_loss, static_argnames=("train",))(
                backbone, batch, action, jnp.asarray(weights[None]), jax.random.key(83), train=False
            )
        )
        assert np.isfinite(loss)
        assert loss > 0
        assert np.linalg.norm(positive - negative) > 0
        assert fingerprint == verify_v1(v1)
        assert checkpoint_identity(params) == metadata["backbone_sha256"]
        report = {
            "status": "PASSED",
            "scope": "real-VLA offline chain diagnostic; no physics/robot loop",
            "source_manifest_sha256": fingerprint,
            "backbone_sha256": metadata["backbone_sha256"],
            "cache_scope": metadata.get("scope"),
            "real_frames": len(x),
            "feature_shape": list(x.shape),
            "single_value_head_outputs": 1,
            "diagnostic_head_updates": 8,
            "head_initial_bce": initial,
            "head_final_bce": final,
            "checkpoint_roundtrip_exact": True,
            "cache_direct_max_abs_error": float(np.max(np.abs(direct - x[0]))),
            "conditional_action_shape": list(positive.shape),
            "conditional_actions_finite": True,
            "same_noise_condition_action_l2": float(np.linalg.norm(positive - negative)),
            "masked_policy_loss": loss,
            "policy_source_frame": int(frames[policy_row]),
            "data_unchanged": True,
            "pretrained_weights_unchanged": True,
            "formal_training_started": False,
            "policy_optimizer_updates": 0,
            "conditioning_test_source": "existing weak feedback; not a learned advantage performance test",
            "performance_claim": "No task-success or policy-improvement claim",
        }
        output.mkdir(parents=True)
        (output / "report.json").write_text(json.dumps(report, indent=2))
        (output / "diagnostic_head.msgpack").write_bytes(payload)
        np.savez(output / "conditional_actions.npz", positive=positive, negative=negative)
        return report
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v1", "features", "params", "model-spec", "norm-file", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--source-map")
    args = parser.parse_args()
    report = simulate(
        args.v1,
        args.features,
        args.params,
        args.model_spec,
        args.norm_file,
        args.output,
        source_map=json.loads(Path(args.source_map).read_text()) if args.source_map else None,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
