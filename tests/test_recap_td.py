"""Signed-feedback TD coverage without invented terminal states or gap crossings."""

from dataclasses import asdict
import json

from flax import serialization
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi.training.recap import RewardConfig
from openpi.training.recap import digest
from openpi.training.recap import export_advantage
from openpi.training.recap import monte_carlo_returns
from openpi.training.recap_head import fit_head
from openpi.training.recap_head import save_features
from openpi.training.recap_head import score_head
from openpi.training.recap_td import plan_td
from openpi.training.recap_td import read_td
from openpi.training.recap_td import targets_from_values
from openpi.training.recap_td import td_metrics


def test_cut_bootstraps_last_observed_state_without_excluded_reward():
    uid = np.array(["a"] * 5)
    reward = np.array([-1.0, -1.0, np.nan, 1.0, 1.0])
    terminal = np.array([False] * 4 + [True])
    breaks = np.array([False, True, False, False, False])
    td = plan_td(uid, reward, terminal, breaks, gamma=0.5, steps=2)
    np.testing.assert_array_equal(td.valid, [True, False, False, True, True])
    np.testing.assert_array_equal(td.bootstrap_index, [1, -1, -1, -1, -1])
    np.testing.assert_allclose(
        targets_from_values(td, [0, 8, 999, 100, 200]), [3, np.nan, np.nan, 1.5, 1], equal_nan=True
    )
    assert np.isnan(monte_carlo_returns(uid, reward, terminal, breaks, 0.5)[0])
    # Large values across the cut cannot influence the negative-side target.
    assert targets_from_values(td, [0, 8, 999, 99999, 99999])[0] == 3


def test_no_terminal_still_has_signed_td_supervision_and_no_uid_crossing():
    td = plan_td(["a"] * 4 + ["b"], [-1, -1, 1, 1, 999], [False] * 5, [False] * 5, gamma=0.5, steps=2)
    np.testing.assert_allclose(td.reward_return, [-1.5, -0.5, 1, np.nan, np.nan], equal_nan=True)
    assert td.bootstrap_index[2] == 3
    assert not td.valid[3]
    assert not td.valid[4]


def test_td_proof_rejects_cross_uid_bootstrap():
    cfg = RewardConfig()
    uid = ["a", "a", "b", "b"]
    reward = [-1.0, -1.0, 1.0, 1.0]
    terminal = [False] * 4
    breaks = [False] * 4
    td = plan_td(uid, reward, terminal, breaks, gamma=cfg.gamma, steps=cfg.lookahead_steps)
    table = pa.table(
        {
            "episode_uid": uid,
            "reward": reward,
            "terminal": terminal,
            "break_after": breaks,
            "td_reward_return": td.reward_return,
            "td_bootstrap_index": td.bootstrap_index,
            "td_bootstrap_discount": td.bootstrap_discount,
            "td_horizon": td.horizon,
            "td_valid": td.valid,
        }
    )
    read_td(table, cfg)
    bad = table.set_column(
        table.column_names.index("td_bootstrap_index"), "td_bootstrap_index", pa.array([2, -1, 3, -1])
    )
    with pytest.raises(ValueError, match="trajectory proof"):
        read_td(bad, cfg)


def test_fitted_td_head_and_advantage_use_same_operator(tmp_path):
    cfg = RewardConfig(lookahead_steps=2)
    uids = np.repeat([f"uid-{i}" for i in range(30)], 4)
    frames = np.tile(np.arange(4), 30)
    labels = (frames % 2).astype(float)
    features = np.stack([2 * labels - 1, frames / 4], 1).astype(np.float32)
    cache = tmp_path / "features.npz"
    save_features(
        cache, features, uids, frames, source_manifest_sha256="a" * 64, backbone_sha256="b" * 64, norm_sha256="c" * 64
    )
    feedback = tmp_path / "feedback"
    feedback.mkdir()
    pq.write_table(
        pa.table(
            {
                "episode_uid": uids,
                "source_frame_index": frames,
                "quality_label": labels,
                "quality_known": [True] * len(labels),
                "task_prompt": ["Harvest tomatoes"] * len(labels),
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
    quality = tmp_path / "quality"
    fit_head(cache, feedback, quality, steps=2, batch_size=16)
    reward = (2 * labels - 1) / 30
    terminal = frames == 3
    breaks = np.zeros(len(labels), bool)
    td = plan_td(uids, reward, terminal, breaks, gamma=cfg.gamma, steps=cfg.lookahead_steps)
    table = pa.table(
        {
            "episode_uid": uids,
            "source_frame_index": frames,
            "source_timestamp": frames,
            "reward": reward,
            "return_target": monte_carlo_returns(uids, reward, terminal, breaks, cfg.gamma),
            "return_valid": [True] * len(labels),
            "terminal": terminal,
            "break_after": breaks,
            "td_reward_return": td.reward_return,
            "td_bootstrap_index": td.bootstrap_index,
            "td_bootstrap_discount": td.bootstrap_discount,
            "td_horizon": td.horizon,
            "td_valid": td.valid,
        }
    )
    root = tmp_path / "targets"
    root.mkdir()
    pq.write_table(table, root / "targets.parquet")
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "schema": "recap-scalar-targets-v2",
                "target_mode": "nstep_td",
                "source_manifest_sha256": "a" * 64,
                "feedback_sha256": digest(feedback / "feedback.parquet"),
                "targets_sha256": digest(root / "targets.parquet"),
                "reward_config": asdict(cfg),
            }
        )
    )
    value = tmp_path / "value"
    config = fit_head(
        cache,
        feedback,
        value,
        target_root=root,
        initialize_head=quality,
        steps=3,
        batch_size=16,
        bootstrap_refresh_steps=1,
    )
    assert config["value_output_zero_initialized"]
    state = serialization.msgpack_restore((value / "checkpoint.msgpack").read_bytes())
    assert state["bootstrap_snapshot_step"] == 2
    assert state["bootstrap_snapshot"].shape == (len(labels),)
    score = tmp_path / "scores.parquet"
    score_head(cache, value, score)
    export_advantage(root, score, tmp_path / "advantage")
    values = np.asarray(pq.read_table(score)["expected_return"])
    actual = np.asarray(pq.read_table(tmp_path / "advantage/advantage.parquet")["advantage"])
    np.testing.assert_allclose(actual, targets_from_values(td, values) - values, atol=1e-7)
    metrics = td_metrics(td, values, labels, np.ones(len(labels), bool))
    assert metrics["negative"]["samples"] == 60
    assert metrics["positive"]["samples"] == 60


def test_validation_rewards_cannot_enter_training_bootstraps():
    from openpi.training.recap_head import uid_validation

    uids = np.repeat([f"uid-{i}" for i in range(30)], 4)
    validation = np.asarray([uid_validation(u, seed=0) for u in uids])
    terminal = np.tile([False, False, False, True], 30)
    reward = np.tile([-1.0, -1.0, 1.0, 1.0], 30)
    poisoned = reward.copy()
    poisoned[validation] = 100000
    left = plan_td(uids, reward, terminal, np.zeros(len(uids), bool), gamma=0.9, steps=2)
    right = plan_td(uids, poisoned, terminal, np.zeros(len(uids), bool), gamma=0.9, steps=2)
    values = np.arange(len(uids), dtype=float)
    np.testing.assert_array_equal(
        targets_from_values(left, values)[~validation], targets_from_values(right, values)[~validation]
    )
