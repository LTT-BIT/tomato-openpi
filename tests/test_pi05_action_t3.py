"""Action-space T3: main's numerics, absolute/delta, full update and recovery."""

from dataclasses import replace
from itertools import product
import json

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_flash_training import prepared as prepared_fixture
from test_flash_training import test_fullft_update_checkpoint_and_rejected_nonfinite as fullft_check
from test_hybrid_training import build_case

from openpi.models.pi0_flash_mamba import ActionOutput
from openpi.shared.flash_delta_t3 import ARMS
from openpi.shared.flash_delta_t3 import MASK
from openpi.shared.flash_delta_t3 import encode
from openpi.training import flash_native as native
from openpi.training.flash_delta_t3_data import load


@pytest.mark.parametrize(
    ("network", "action", "timestamp", "beta"),
    product(("transformer", "mamba"), ("absolute", "delta"), (False, True), (0.0, 0.5)),
)
def test_action_t3_update_restore_and_physical_output(tmp_path, monkeypatch, network, action, timestamp, beta):
    from test_flash_inputs import annotated

    # All 16 combinations use four cameras and stage prompts, including mask data.
    base, _ = annotated(tmp_path)
    config = build_case(base, network, "pi05", action, timestamp=timestamp, beta=beta)
    assert native.preflight(config)["t3_version"] == "pi05-action-t3-time-v1"
    arrays = load(config.model)
    assert arrays["mean"].shape == (50, 58)
    assert arrays["cholesky"].shape == ((2900, 2900) if beta else (0, 0))
    fullft_check(config, monkeypatch, tmp_path, reference=False)
    assert list((tmp_path / "checkpoint").rglob("flash_t3.npz"))


@pytest.mark.parametrize("action", ["absolute", "delta"])
@pytest.mark.parametrize("timestamp", [False, True])
def test_statistics_and_prior_match_independent_action_reference(tmp_path, action, timestamp):
    base = prepared_fixture.__wrapped__(tmp_path)
    config = build_case(base, "mamba", "pi05", action, timestamp=timestamp, beta=0.5)
    data = native.NativeDataset(config)
    arrays = load(config.model)
    targets = []
    for record in data.train:
        for start in range(7, record["rows"] - 51):
            history, target, _, _ = data.window({"id": record["id"], "start": start})
            target = target[2:52]
            if action == "delta":
                target = target - np.where(MASK, history[-1], 0)
            targets.append(target)
    targets = np.asarray(targets, np.float64)
    np.testing.assert_allclose(arrays["mean"], targets.mean(0), atol=1e-6)
    np.testing.assert_allclose(arrays["std"], targets.std(0), atol=1e-6)
    encoded = np.asarray(
        encode(
            targets,
            np.zeros((len(targets), 58)),
            arrays["mean"],
            arrays["std"],
            arrays["low"],
            arrays["high"],
            timestamp=timestamp,
            delta=False,
        )
    )
    hands = np.setdiff1d(np.arange(58), ARMS)
    quantile = (targets - arrays["low"]) / (arrays["high"] - arrays["low"] + 1e-6) * 2 - 1
    np.testing.assert_allclose(encoded[..., hands], quantile[..., hands], atol=1e-5)
    if timestamp:
        # Respect the std floor and serialized FP32 mean for near-constant
        # Delta trajectories; their normalized std is intentionally below 1.
        expected_arms = (targets.astype(np.float32)[..., ARMS] - arrays["mean"][:, ARMS]) / np.maximum(
            arrays["std"][:, ARMS], 1e-4
        )
        np.testing.assert_allclose(encoded[..., ARMS], expected_arms, atol=1e-6)
        scale = np.maximum(arrays["std"][:, ARMS], 1e-4)
        np.testing.assert_allclose(
            encoded[..., ARMS].mean(0), (targets[..., ARMS].mean(0) - arrays["mean"][:, ARMS]) / scale, atol=1e-6
        )
        np.testing.assert_allclose(encoded[..., ARMS].std(0), targets[..., ARMS].std(0) / scale, atol=1e-6)
    # Check covariance entries across times/arms/hands against main's estimator.
    columns = [0, 7, 29, 57, 58, 777, 1500, 2899]
    x = encoded.reshape(len(encoded), 2900)[:, columns].astype(np.float64)
    x -= x.mean(0)
    std = x.std(0)
    x[:, std > 1e-8] /= std[std > 1e-8]
    x[:, std <= 1e-8] = 0
    corr = x.T @ x / len(x)
    np.fill_diagonal(corr, 1)
    expected = 0.5 * corr + 0.5 * np.eye(len(columns))
    selected_rows = arrays["cholesky"][columns]
    np.testing.assert_allclose(selected_rows @ selected_rows.T, expected, atol=2e-5)
    meta = json.loads((native.asset_directory(config) / "flash_t3.json").read_text())
    assert meta["training_windows"] == len(targets)
    assert meta["flatten_order"] == "time-major"
    assert meta["covariance_source"] == "normalized_action_sequence"
    assert meta["output_format"] == "pi05"


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_prior_matches_main_noise_transform(beta):
    class Probe(ActionOutput):
        pass

    probe = Probe()
    probe.beta = beta
    # Block correlation with one off-diagonal entry: ordering is observable.
    chol = jnp.eye(2900).at[58, 0].set(0.4)
    probe.t3_cholesky = nnx.Variable(chol)
    key = jax.random.key(73)
    expected = jax.random.normal(key, (2, 50, 58))
    if beta:
        expected = (expected.reshape(2, 2900) @ chol.T).reshape(2, 50, 58)
    np.testing.assert_array_equal(probe.noise(key, (2, 50, 58)), expected)


@pytest.mark.parametrize("network", ["transformer", "mamba"])
def test_training_and_sampling_both_call_the_action_prior(tmp_path, monkeypatch, network):
    from test_flash_training import shrink_network

    base = prepared_fixture.__wrapped__(tmp_path)
    config = build_case(base, network, "pi05", "delta", timestamp=True, beta=0.5)
    extra = {"mamba": replace(config.model.mamba, dtype="float32")} if network == "mamba" else {}
    model_config = replace(config.model, dtype="float32", max_token_len=8, **extra)
    shrink_network(monkeypatch)
    model = model_config.create(jax.random.key(0))
    calls = []
    original = ActionOutput.noise

    def tracked(self, rng, shape):
        calls.append((np.asarray(jax.random.key_data(rng)), shape))
        return original(self, rng, shape)

    monkeypatch.setattr(ActionOutput, "noise", tracked)
    obs = model_config.fake_obs()
    key = jax.random.key(71)
    model.action_loss(key, obs, jnp.ones((1, 50, 58)))
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], jax.random.key_data(jax.random.split(key, 3)[1]))
    model.normalized_sample(key, obs, num_steps=1)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[1][0], jax.random.key_data(key))
    assert all(shape == (1, 50, 58) for _, shape in calls)
    assert not any(path[0].startswith("t3_") for path in nnx.state(model, nnx.Param).flat_state())


def test_holdout_never_fits_action_t3_and_wrong_assets_rejected(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    base = prepared_fixture.__wrapped__(tmp_path)
    config = build_case(base, "transformer", "pi05", "absolute", timestamp=True, beta=0.5)
    original = load(config.model)
    manifest = json.loads((native.asset_directory(config) / "flash_manifest.json").read_text())
    record = next(r for r in manifest["records"] if r["source_recording_id"] in manifest["validation_sources"])
    table = pq.read_table(record["path"])
    values = np.asarray(table["action"].to_pylist()) + 100
    table = table.set_column(table.schema.get_field_index("action"), "action", pa.array(values.tolist()))
    pq.write_table(table, record["path"])
    changed = replace(config, data=replace(config.data, assets=replace(config.data.assets, asset_id="changed_holdout")))
    native.prepare(changed)
    current = load(native.bind_stats(changed).model)
    for key in original:
        np.testing.assert_array_equal(original[key], current[key])
    for updates in ({"delta": True}, {"timestamp": False}, {"correlation_beta": 0.0}, {"output_format": "flash"}):
        with pytest.raises(ValueError, match="digest"):
            load(replace(config.model, **updates))
    metadata_path = native.asset_directory(config) / "flash_t3.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["flatten_order"] = "dimension-major"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="digest"):
        load(config.model)
