"""Bounded offline verification of the standard Local RECAP entry. No actor updates."""

import argparse
import json
from pathlib import Path

from flax import serialization
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyarrow as pa
import pyarrow.parquet as pq

from openpi import transforms
from openpi.models.recap_value import ScalarValueHead
from openpi.models.recap_value import encode_observation
from openpi.models.recap_value import train_step
from openpi.training import config as cfg
from openpi.training import data_loader
from openpi.training.local_recap import AdvantageCondition
from openpi.training.local_recap import LocalRecapDataConfig
from openpi.training.local_recap import PreserveLocalSupervision
from openpi.training.recap import RewardConfig
from openpi.training.recap import digest
from openpi.training.recap import export_advantage
from openpi.training.recap import verify_v1
from openpi.training.recap_dataset import DEFAULT_ROOT
from openpi.training.recap_dataset import published_tree
from openpi.training.recap_features import checkpoint_identity
from openpi.training.recap_features import load_backbone
from openpi.training.recap_head import load_features
from openpi.training.recap_head import predict_head
from openpi.training.recap_inputs import observation_batch
from openpi.training.recap_policy import policy_loss
from openpi.training.recap_td import read_td
from openpi.training.recap_td import targets_from_values


def check(args):
    root, output = Path(args.dataset_root), Path(args.output).absolute()
    if output.exists() or output.resolve().is_relative_to(published_tree(root)):
        raise ValueError("Check output must be new and outside published data")
    output.mkdir(parents=True)
    fingerprint = verify_v1(root)
    cache = Path(args.features)
    x, uids, frames, metadata = load_features(cache)
    if metadata["source_manifest_sha256"] != fingerprint:
        raise ValueError("Use the verified release-bound feature view")
    feedback = pq.read_table(Path(args.feedback) / "feedback.parquet")
    targets = pq.read_table(Path(args.targets) / "targets.parquet")
    target_meta = json.loads((Path(args.targets) / "metadata.json").read_text())
    feedback_meta = json.loads((Path(args.feedback) / "metadata.json").read_text())
    if (
        target_meta["source_manifest_sha256"] != fingerprint
        or feedback_meta["source_manifest_sha256"] != fingerprint
        or digest(Path(args.feedback) / "feedback.parquet") != target_meta["feedback_sha256"]
        or digest(Path(args.targets) / "targets.parquet") != target_meta["targets_sha256"]
    ):
        raise ValueError("Offline targets/feedback identities differ")
    keys = list(zip(uids.tolist(), frames.tolist(), strict=True))
    for table in (feedback, targets):
        if keys != list(zip(table["episode_uid"].to_pylist(), table["source_frame_index"].to_pylist(), strict=True)):
            raise ValueError("Offline frame orders differ")
    quality = np.asarray(feedback["quality_label"], np.float32)
    returns = np.asarray(targets["return_target"], np.float32)
    known = np.asarray(feedback["quality_known"], bool)
    ids = np.concatenate([np.flatnonzero(known & (quality == c))[:32] for c in (0, 1)])
    td = (
        read_td(targets, RewardConfig(**target_meta["reward_config"]))
        if target_meta.get("target_mode") == "nstep_td"
        else None
    )
    if td is not None:
        returns = targets_from_values(td, np.zeros(len(x))).astype(np.float32)
        return_ids = np.concatenate([np.flatnonzero(td.valid & (quality == c))[:32] for c in (0, 1)])
    else:
        return_ids = np.flatnonzero(np.isfinite(returns))[:64]
    if len(ids) != 64 or len(return_ids) != 64:
        raise ValueError("Need bounded real quality/return probes")
    head = ScalarValueHead(x.shape[1], rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(head, optax.adam(1e-4))
    update = nnx.jit(train_step, static_argnames=("objective",))
    losses = []
    for objective, positions, initial_target in [("quality", ids, quality), ("return", return_ids, returns)]:
        target = initial_target
        if objective == "return" and td is not None:
            head.out.kernel.value = jnp.zeros_like(head.out.kernel.value)
            head.out.bias.value = jnp.zeros_like(head.out.bias.value)
            optimizer = nnx.Optimizer(head, optax.adam(1e-4))
        for iteration in range(4):
            if objective == "return" and td is not None and iteration == 2:
                target = targets_from_values(td, predict_head(head, x)).astype(np.float32)
            loss = float(
                update(
                    head,
                    optimizer,
                    jnp.asarray(x[positions]),
                    jnp.asarray(target[positions]),
                    jnp.ones(len(positions), bool),
                    objective=objective,
                )
            )
            if not np.isfinite(loss):
                raise ValueError("Non-finite diagnostic scalar loss")
            losses.append(loss)
    checkpoint = output / "diagnostic-head.msgpack"
    checkpoint.write_bytes(serialization.to_bytes(jax.device_get(nnx.state(head).to_pure_dict())))
    values = np.concatenate([np.asarray(head(jnp.asarray(x[i : i + 2048]))) for i in range(0, len(x), 2048)])
    predictions = output / "diagnostic-values.parquet"
    pq.write_table(
        pa.table({"episode_uid": uids, "source_frame_index": frames, "expected_return": values}), predictions
    )
    predictions.with_suffix(".json").write_text(
        json.dumps(
            {
                "objective": "feedback-return-huber",
                "diagnostic_only": True,
                "target_mode": target_meta.get("target_mode", "terminal_mc"),
                "source_manifest_sha256": fingerprint,
                "targets_sha256": target_meta["targets_sha256"],
                "checkpoint_sha256": digest(checkpoint),
                "prediction_sha256": digest(predictions),
            }
        )
    )
    advantage = output / "diagnostic-advantage"
    export_advantage(args.targets, predictions, advantage)
    expected = digest(advantage / "metadata.json")
    try:
        AdvantageCondition(root, advantage, expected)
    except ValueError as exc:
        if "Diagnostic Advantage" not in str(exc):
            raise
    else:
        raise AssertionError("Diagnostic conditions entered formal training")
    condition = AdvantageCondition(root, advantage, expected, allow_diagnostic=True)
    backbone, model, spec = load_backbone(args.params, args.model_spec)
    if (
        checkpoint_identity(args.params) != metadata["backbone_sha256"]
        or digest(args.norm_file) != metadata["norm_sha256"]
    ):
        raise ValueError("VLA model/normalization identity differs")
    factory = LocalRecapDataConfig(
        repo_id="franka_sharpa/recap-2s",
        lerobot_datasets=(cfg.LeRobotDatasetSpec(repo_id="franka_sharpa/recap-2s", root=str(root)),),
        norm_file=args.norm_file,
        norm_sha256=metadata["norm_sha256"],
        extra_delta_transform=spec["delta_arms"],
        use_quantiles=spec["use_quantile_norm"],
        action_hz=30,
    )
    data = factory.create(output / "assets", model)
    source = data_loader.create_torch_dataset(data, model.action_horizon, model, sampling_mode="epoch_shuffle")
    native = source
    while isinstance(native, data_loader.TransformedDataset):
        native = native._dataset  # noqa: SLF001
    if native.__class__.__name__ != "LeRobotDataset":
        raise AssertionError("Expected standard native LeRobotDataset")
    episodes = {
        e["source_episode_uid"]: e["episode_index"]
        for e in map(json.loads, (root / "meta/episodes.jsonl").read_text().splitlines())
    }
    columns = native.hf_dataset.select_columns(["episode_index", "source_frame_index"]).with_format("numpy")[:]
    row_lookup = {
        k: i
        for i, k in enumerate(
            zip(columns["episode_index"].tolist(), columns["source_frame_index"].tolist(), strict=True)
        )
    }
    positions = np.arange(32)
    rows = [row_lookup[(episodes[str(uids[i])], int(frames[i]))] for i in positions]
    transformed = data_loader.transform_dataset(source, data)
    samples = [transformed[i] for i in rows]
    observation, _ = observation_batch(samples)
    encoded = np.asarray(nnx.jit(encode_observation)(backbone, observation))
    difference = float(np.max(np.abs(encoded - np.asarray(x[positions]))))
    np.testing.assert_array_equal(encoded, np.asarray(x[positions]))
    # Standard DataLoaderImpl produces the established four items plus scalar metadata.
    loader = data_loader.create_torch_data_loader(data, model, model.action_horizon, 2, num_batches=1, num_workers=0)
    batch = next(iter(loader))
    if len(batch) != 4 or batch.recap_supervision["quality_label"].shape != (2,):
        raise AssertionError("Invalid native batch")
    pipeline = transforms.compose(
        [
            *data.repack_transforms.inputs,
            *data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ]
    )
    conditional = PreserveLocalSupervision(pipeline, condition)
    adv = pq.read_table(advantage / "advantage.parquet").to_pydict()
    candidate = None
    for i in ids:
        if adv["advantage_valid"][i]:
            raw = source[row_lookup[(episodes[str(uids[i])], int(frames[i]))]]
            sample = conditional(raw)
            if sample["bc_action_weight"].sum() > 0:
                candidate = sample
                break
    if candidate is None:
        raise AssertionError("No real action-supervised Advantage probe")
    cond_obs, actions = observation_batch([candidate])
    loss = float(
        policy_loss(backbone, cond_obs, actions, jnp.asarray(candidate["bc_action_weight"][None]), jax.random.key(7))
    )
    if not np.isfinite(loss) or loss <= 0:
        raise ValueError("Invalid real conditioned actor loss")
    assert verify_v1(root) == fingerprint
    report = {
        "status": "PASSED",
        "dataset_root": str(root),
        "source_manifest_sha256": fingerprint,
        "frames": len(x),
        "quality_valid": int(known.sum()),
        "negative": int(np.sum(quality == 0)),
        "positive": int(np.sum(quality == 1)),
        "return_valid": int(np.isfinite(returns).sum()),
        "target_mode": target_meta.get("target_mode", "terminal_mc"),
        "td_coverage": target_meta.get("td_coverage"),
        "frozen_bootstrap_refreshed": td is not None,
        "advantage_valid": int(np.sum(adv["advantage_valid"])),
        "feature_shape": list(x.shape),
        "standard_dataset_class": native.__class__.__name__,
        "native_batch_items": len(batch),
        "native_scalar_label_shape": list(batch.recap_supervision["quality_label"].shape),
        "native_encoder_frames": 32,
        "native_encoder_max_abs_error": difference,
        "diagnostic_head_updates": 8,
        "diagnostic_losses": losses,
        "diagnostic_advantage_rejected_by_formal_entry": True,
        "conditioned_actor_loss": loss,
        "actor_optimizer_updates": 0,
        "value_heads": 1,
        "original_data_verified_unchanged": True,
        "formal_training_started": False,
        "cache_binding_sha256": metadata["cache_binding_sha256"],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=DEFAULT_ROOT)
    for name in ("features", "feedback", "targets", "params", "model-spec", "norm-file", "output"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(check(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
