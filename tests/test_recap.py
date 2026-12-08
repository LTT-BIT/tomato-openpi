"""V1 label semantics, scalar quality supervision and masked return mathematics."""

from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi.models.recap_value import ScalarValueHead
from openpi.models.recap_value import encode_observation
from openpi.models.recap_value import scalar_loss
from openpi.models.recap_value import train_step
from openpi.training.recap import CANDIDATES
from openpi.training.recap import LABELS
from openpi.training.recap import VALUE_INDEX
from openpi.training.recap import RewardConfig
from openpi.training.recap import digest
from openpi.training.recap import export_advantage
from openpi.training.recap import global_feedback
from openpi.training.recap import monte_carlo_returns
from openpi.training.recap import n_step_advantage
from openpi.training.recap import prepare_feedback
from openpi.training.recap import prepare_targets
from openpi.training.recap import read_feedback
from openpi.training.recap import rewards
from openpi.training.recap_head import fit_head
from openpi.training.recap_head import save_features
from openpi.training.recap_head import score_head


def test_global_feedback_deduplicates_without_voting_or_unknown_zero():
    labels, valid, conflict = global_feedback(
        [[0, 0, None, None], [1, 1, 1, None], [None] * 4, [0, 1, None, None]],
        np.array([[1, 1, 0, 0], [1, 1, 1, 0], [0] * 4, [1, 1, 0, 0]], bool),
    )
    np.testing.assert_equal(labels, [0, 1, np.nan, np.nan])
    np.testing.assert_equal(valid, [1, 1, 0, 0])
    np.testing.assert_equal(conflict, [0, 0, 0, 1])


@pytest.mark.parametrize(("values", "known"), [([[None]], [[True]]), ([[0]], [[False]]), ([[2]], [[True]])])
def test_invalid_label_contract_rejected(values, known):
    with pytest.raises(ValueError, match="Known"):
        global_feedback(values, np.array(known, bool))


def fixture_v1(tmp_path):
    root = tmp_path / "published/local01/v1"
    for folder in ("samples", "meta", "value", "lineage"):
        (root / folder).mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps({"schema": "local01-evidence-v1", "fps": 30, "source_root": str(tmp_path / "published/full")})
    )
    (root / "meta/protocol.json").write_text("{}")
    keys = {"episode_uid": ["a", "a", "b"], "source_frame_index": [0, 1, 0], "source_timestamp": [10, 20, 30]}
    pq.write_table(
        pa.table(
            {
                **keys,
                "local01_condition": [[0, 0, None, None], [1, 1, None, None], [None] * 4],
                "local01_known": [[True, True, False, False]] * 2 + [[False] * 4],
            }
        ),
        root / LABELS,
    )
    pq.write_table(pa.table({"local01_condition": [0, 1]}), root / CANDIDATES)
    pq.write_table(
        pa.table(
            {
                **keys,
                **{
                    k: ["reference"] * 3
                    for k in ("observation_reference", "state_reference", "task_prompt", "coarse_stage")
                },
            }
        ),
        root / VALUE_INDEX,
    )
    lineage = {
        "episodes": {
            uid: {"dataset": str(tmp_path / "published/full/batch"), "parquet": f"data/episode_{i}.parquet"}
            for i, uid in enumerate(["a", "b"])
        }
    }
    (root / "lineage/source_mapping.json").write_text(json.dumps(lineage))
    (root / "value/episodes.json").write_text(
        json.dumps(
            [
                {
                    "episode_uid": uid,
                    "ending": {"episode_outcome": "success", "is_terminal": None, "is_truncated": None},
                }
                for uid in ["a", "b"]
            ]
        )
    )
    table = pq.read_table(root / VALUE_INDEX).append_column("source_time_gap_after", pa.array([True, False, False]))
    pq.write_table(table, root / VALUE_INDEX)
    pair = tmp_path / "published/RECAP/batch"
    (pair / "data").mkdir(parents=True)
    for i, stamps in enumerate([[10, 20], [30]]):
        pq.write_table(
            pa.table({"source_timestamp_ns": stamps, "recap.value_mask": [True] * len(stamps)}),
            pair / f"data/episode_{i}.parquet",
        )
    (pair / "checksums.sha256").write_text(
        "".join(digest(p) + "  " + p.relative_to(pair).as_posix() + "\n" for p in sorted((pair / "data").iterdir()))
    )
    refresh_manifest(root)
    return root


def refresh_manifest(root):
    files = [p for p in root.rglob("*") if p.is_file() and p.name not in ("manifest.json", "_SUCCESS")]
    manifest = {
        "files": [
            {"path": p.relative_to(root).as_posix(), "size": p.stat().st_size, "sha256": digest(p)} for p in files
        ]
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "_SUCCESS").write_text(json.dumps({"manifest_sha256": digest(root / "manifest.json")}))


def test_v1_prepare_preserves_inputs_nulls_and_single_frame_identity(tmp_path):
    root = fixture_v1(tmp_path)
    before = {p: digest(p) for p in root.rglob("*") if p.is_file()}
    output = tmp_path / "training/feedback"
    report = prepare_feedback(root, output)
    assert report["valid_frames"] == 2
    assert report["unknown_frames"] == 1
    table = pq.read_table(output / "feedback.parquet")
    assert table["quality_label"].to_pylist() == [0.0, 1.0, None]
    assert "body_part" not in table.column_names
    assert "action_reference" not in table.column_names
    assert before == {p: digest(p) for p in before}
    with pytest.raises(ValueError, match="outside"):
        prepare_feedback(root, root.parent / "new")
    with pytest.raises(ValueError, match="outside"):
        prepare_feedback(root, output)


def test_changed_payload_and_misaligned_value_index_rejected(tmp_path):
    root = fixture_v1(tmp_path)
    (root / "meta/protocol.json").write_text("corrupt")
    with pytest.raises(ValueError, match="changed"):
        read_feedback(root)
    (root / "meta/protocol.json").write_text("{}")
    table = pq.read_table(root / VALUE_INDEX).take([1, 0, 2])
    pq.write_table(table, root / VALUE_INDEX)
    refresh_manifest(root)
    with pytest.raises(ValueError, match="alignment"):
        prepare_feedback(root, tmp_path / "training/new")


def test_sparse_rewards_do_not_classify_unknown_and_units_are_explicit():
    cfg = RewardConfig(fps=10)
    result = rewards([0, 1, np.nan, np.nan], [1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], cfg)
    np.testing.assert_allclose(result, [-0.1, 0.1, 0, np.nan])
    cfg = replace(cfg, time_cost_per_second=2, success_bonus=3, failure_penalty=4)
    np.testing.assert_allclose(rewards([np.nan] * 2, [0, 0], [1, 1], [1, 2], cfg), [2.8, -4.2])
    assert cfg.gamma**cfg.fps == pytest.approx(cfg.discount_per_second)


def test_mc_returns_terminal_unknown_end_gap_exclusion_and_uid():
    target = monte_carlo_returns(["a"] * 3 + ["b"] * 2, [1, 2, 3, 4, 5], [0, 0, 1, 0, 0], [0] * 5, 0.5)
    np.testing.assert_equal(target, [2.75, 3.5, 3, np.nan, np.nan])
    np.testing.assert_equal(monte_carlo_returns(["a"] * 3, [1, 2, 3], [0, 0, 1], [0, 1, 0], 1), [np.nan, np.nan, 3])
    np.testing.assert_equal(monte_carlo_returns(["a"] * 3, [1, np.nan, 3], [0, 0, 1], [0] * 3, 1), [np.nan, np.nan, 3])
    with pytest.raises(ValueError, match="contiguous"):
        monte_carlo_returns(["a", "b", "a"], [1] * 3, [0] * 3, [0] * 3, 1)
    with pytest.raises(ValueError, match="Terminal"):
        monte_carlo_returns(["a"] * 2, [1, 2], [1, 0], [0, 0], 1)


def test_advantage_bootstraps_without_inventing_terminal():
    args = (["a"] * 4, [1, 2, 3, 4], [10, 20, 30, 40], [0, 0, 0, 1], [0] * 4)
    np.testing.assert_equal(n_step_advantage(*args, gamma=0.5, steps=2), [-0.5, -6.5, -25, -36])
    # Unknown last ending: full n-step window can bootstrap; short tail is masked.
    result = n_step_advantage(["a"] * 3, [1, 2, 3], [10, 20, 30], [0] * 3, [0] * 3, gamma=1, steps=2)
    np.testing.assert_equal(result, [23, np.nan, np.nan])
    result = n_step_advantage(*args[:-1], [1, 0, 0, 0], gamma=0.5, steps=2)
    assert np.isnan(result[0])


def test_one_scalar_head_unknown_loss_and_real_gradient_update():
    head = ScalarValueHead(3, hidden_dim=8, rngs=nnx.Rngs(7))
    x = jnp.array([[-1, 0, 1], [1, 0, -1]], dtype=jnp.float32)
    assert head(x).shape == (2,)
    known_loss = scalar_loss(head, x[:1], jnp.array([0.0]), jnp.array([True]))
    loss = scalar_loss(head, x, jnp.array([0.0, jnp.nan]), jnp.array([True, False]))
    np.testing.assert_allclose(loss, known_loss)
    # Same feature can have no influence when its label is Unknown.
    grad = jax.grad(lambda features: scalar_loss(head, features, jnp.array([0.0, jnp.nan]), jnp.array([True, False])))(
        x
    )
    np.testing.assert_equal(np.asarray(grad[1]), [0, 0, 0])
    optimizer = nnx.Optimizer(head, optax.adam(0.03))
    initial = float(scalar_loss(head, x, jnp.array([0.0, 1.0]), jnp.array([True, True])))
    for _ in range(20):
        train_step(head, optimizer, x, jnp.array([0.0, 1.0]), jnp.array([True, True]))
    assert float(scalar_loss(head, x, jnp.array([0.0, 1.0]), jnp.array([True, True]))) < initial
    assert np.isfinite(float(scalar_loss(head, x, jnp.array([1.0, 2.0]), jnp.ones(2, bool), objective="return")))


def test_encoder_uses_context_not_actions_and_freezes_gradient():
    def embed(obs):
        return obs.tokens, jnp.array([[True, True, False]]), jnp.zeros(3, bool)

    def llm(inputs, **kwargs):
        assert kwargs["mask"].shape == (1, 3, 3)
        return (inputs[0] * 2, None), None

    backbone = SimpleNamespace(embed_prefix=embed, PaliGemma=SimpleNamespace(llm=llm))
    obs = SimpleNamespace(tokens=jnp.array([[[1.0, 2.0], [3.0, 4.0], [999.0, 999.0]]]), state=jnp.array([[0.5]]))
    np.testing.assert_equal(np.asarray(encode_observation(backbone, obs)), [[4.0, 6.0, 0.5]])
    grad = jax.grad(lambda tokens: encode_observation(backbone, SimpleNamespace(tokens=tokens, state=obs.state)).sum())(
        obs.tokens
    )
    np.testing.assert_equal(np.asarray(grad), np.zeros_like(grad))


def test_feature_fit_checkpoint_and_scoring(tmp_path, monkeypatch):
    class OfflineRun:
        def log(self, *_args, **_kwargs):
            pass

        def finish(self):
            pass

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **_kwargs: OfflineRun()))
    uids = np.repeat([f"uid-{i}" for i in range(30)], 4)
    frames = np.tile(np.arange(4), 30)
    label = (frames % 2).astype(np.float32)
    x = np.stack([label * 2 - 1, frames / 4], axis=1)
    feature = tmp_path / "features.npz"
    save_features(
        feature, x, uids, frames, source_manifest_sha256="a" * 64, backbone_sha256="b" * 64, norm_sha256="c" * 64
    )
    feedback = tmp_path / "feedback"
    feedback.mkdir()
    pq.write_table(
        pa.table(
            {
                "episode_uid": uids,
                "source_frame_index": frames,
                "quality_label": label,
                "quality_known": [True] * len(x),
                "task_prompt": ["Harvest tomatoes into the left basket"] * len(x),
            }
        ),
        feedback / "feedback.parquet",
    )
    (feedback / "metadata.json").write_text(
        json.dumps(
            {
                "schema": "recap-global-feedback-v1",
                "source_manifest_sha256": "a" * 64,
                "feedback_sha256": digest(feedback / "feedback.parquet"),
            }
        )
    )
    output = tmp_path / "run"
    config = fit_head(feature, feedback, output, steps=5, batch_size=16)
    assert not set(config["train_uids"]) & set(config["validation_uids"])
    assert (output / "checkpoint.msgpack").is_file()
    scored = tmp_path / "scores.parquet"
    score_head(feature, output, scored)
    table = pq.read_table(scored)
    assert len(table) == len(x)
    assert np.isfinite(table["quality_score"].to_numpy()).all()
    assert "value" not in table.column_names
    with pytest.raises(FileExistsError):
        score_head(feature, output, scored)
    target_root = tmp_path / "targets"
    target_root.mkdir()
    terminal = frames == 3
    reward = (label * 2 - 1) / 30
    returns = monte_carlo_returns(uids, reward, terminal, np.zeros(len(x), bool), RewardConfig().gamma)
    targets = pa.table(
        {
            "episode_uid": uids,
            "source_frame_index": frames,
            "source_timestamp": frames,
            "reward": reward,
            "return_target": returns,
            "return_valid": [True] * len(x),
            "terminal": terminal,
            "break_after": [False] * len(x),
        }
    )
    pq.write_table(targets, target_root / "targets.parquet")
    from dataclasses import asdict  # noqa: PLC0415

    (target_root / "metadata.json").write_text(
        json.dumps(
            {
                "schema": "recap-scalar-targets-v1",
                "source_manifest_sha256": "a" * 64,
                "feedback_sha256": digest(feedback / "feedback.parquet"),
                "targets_sha256": digest(target_root / "targets.parquet"),
                "reward_config": asdict(RewardConfig()),
            }
        )
    )
    with pytest.raises(ValueError, match="return-trained"):
        export_advantage(target_root, scored, tmp_path / "invalid-advantage")
    value_run = tmp_path / "return-run"
    fit_head(feature, feedback, value_run, steps=3, batch_size=16, target_root=target_root, initialize_head=output)
    value_scores = tmp_path / "value-scores.parquet"
    score_head(feature, value_run, value_scores)
    export_advantage(target_root, value_scores, tmp_path / "advantage")
    advantage = pq.read_table(tmp_path / "advantage/advantage.parquet")
    assert advantage["advantage_valid"].to_pylist() == [True] * len(x)
    assert np.isfinite(advantage["advantage"].to_numpy()).all()


def test_target_artifacts_bind_v1_mask_gaps_and_explicit_endpoint(tmp_path):
    root = fixture_v1(tmp_path)
    feedback = tmp_path / "training/feedback"
    prepare_feedback(root, feedback)
    cfg = RewardConfig()
    output = tmp_path / "training/targets"
    prepare_targets(root, feedback, output, config=cfg, terminal_mode="reviewed-success-last-retained", gap_mode="cut")
    table = pq.read_table(output / "targets.parquet")
    assert table["return_valid"].to_pylist() == [False, True, True]
    assert table["quality_known"].to_pylist() == [True, True, False]
    assert table["return_target"][2].as_py() == 0
    unconfirmed = tmp_path / "training/unconfirmed"
    prepare_targets(root, feedback, unconfirmed, config=cfg, terminal_mode="published", gap_mode="cut")
    assert pq.read_table(unconfirmed / "targets.parquet")["return_target"].null_count == 3
    # An excluded critic state must not enter return loss or bridge into a target.
    pair = tmp_path / "published/RECAP/batch"
    path = pair / "data/episode_0.parquet"
    pq.write_table(pa.table({"source_timestamp_ns": [10, 20], "recap.value_mask": [True, False]}), path)
    (pair / "checksums.sha256").write_text(
        "".join(digest(p) + "  " + p.relative_to(pair).as_posix() + "\n" for p in sorted((pair / "data").iterdir()))
    )
    excluded = tmp_path / "training/excluded"
    prepare_targets(
        root, feedback, excluded, config=cfg, terminal_mode="reviewed-success-last-retained", gap_mode="compressed"
    )
    assert pq.read_table(excluded / "targets.parquet")["return_valid"].to_pylist() == [False, False, True]
