"""Contracts for the relocated v3 pipeline, with no GPU or original data writes."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.recap_v3.value.common import GAMMA, causal_stage, discounted_mc
from scripts.recap_v3.publish_conditions import published_frames
from openpi.training.recap_td import plan_td

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "training_configs/experiments/tomato_sharpa/recap/v3.json").read_text())


def test_discounted_mc_matches_explicit_episode_sums_and_stops_at_terminal():
    reward = np.array([-1, -151, 0, -1, 0], dtype=float) / 9672
    terminal = np.array([False, False, True, False, True])
    got = discounted_mc(reward, terminal)
    expected = [reward[0] + GAMMA * reward[1], reward[1], 0, reward[3], 0]
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-17)
    assert got[0] != sum(reward[:3])
    with pytest.raises(ValueError):
        discounted_mc(reward, np.zeros(5, bool))


def test_causal_stage_never_uses_future_fill_and_resets_at_episode_boundary():
    table = pa.table(
        {
            "recorded_stage": [None, "pickup", None, None, "return_stem"],
            "stage_prompt": ["future fill"] * 5,
            "role": ["dagger"] * 5,
            "stage_fill_position": ["beginning", None, "middle", "beginning", None],
        }
    )
    meta = {"config": PLAN, "episodes": [{"frames": 3}, {"frames": 2}]}
    ids, vocab, unknown = causal_stage(meta, table)
    assert [vocab[i] for i in ids] == [
        "UNKNOWN",
        PLAN["dagger_stage_prompt_map"]["pickup"],
        PLAN["dagger_stage_prompt_map"]["pickup"],
        "UNKNOWN",
        PLAN["dagger_stage_prompt_map"]["return_stem"],
    ]
    assert unknown.tolist() == [0, 3]


def test_discounted_publisher_preserves_identity_targets_and_unconditioned_rows(tmp_path):
    n = 6
    uid = ["a"] * 3 + ["b"] * 3
    reward = np.array([-1, -151, 0, -1, -1, 0]) / 9672
    terminal = np.array([0, 0, 1, 0, 0, 1], bool)
    td = plan_td(uid, reward, terminal, np.zeros(n, bool), gamma=GAMMA, steps=50)
    table = pa.table(
        {
            "episode_uid": uid,
            "source_frame_index": [0, 1, 2] * 2,
            "reward": reward,
            "return_target": discounted_mc(reward, terminal),
            "stage_filled": [False, False, False, True, False, False],
            "role": ["demo", "dagger", "dagger", "dagger", "dagger", "dagger"],
            "is_human": [False, True, False, False, False, False],
            "is_policy": [True, False, True, True, False, True],
            "action_valid": [True] * n,
            "retry_roll_negative": [False, False, True, False, False, False],
            "early_pre_window": [False] * n,
            "terminal": terminal,
            "break_after": [False] * n,
            "td_reward_return": td.reward_return,
            "td_bootstrap_index": td.bootstrap_index,
            "td_bootstrap_discount": td.bootstrap_discount,
            "td_horizon": td.horizon,
            "td_valid": td.valid,
            "predicted_value": pa.nulls(n, pa.float64()),
            "raw_advantage": pa.nulls(n, pa.float64()),
            "condition": pa.nulls(n, pa.int8()),
            "indicator_source": ["unconditioned"] * n,
            "local01_label": [None, 1, 0, None, None, None],
        }
    )
    score = pa.table({"predicted_value": np.zeros(n, np.float32), "prediction_fold": [0] * 3 + [1] * 3})
    result = published_frames(table, score, PLAN)
    assert result["condition"].to_pylist() == [1, 1, 0, None, None, 1]
    for key in ["episode_uid", "source_frame_index", "return_target", "reward", "local01_label"]:
        assert result[key].equals(table[key])
    one, two = tmp_path / "one.parquet", tmp_path / "two.parquet"
    pq.write_table(result, one, compression="zstd")
    pq.write_table(published_frames(table, score, PLAN), two, compression="zstd")
    assert one.read_bytes() == two.read_bytes()


def test_default_config_binds_published_inputs_and_original_policy_contract():
    ref = json.loads((ROOT / "training_configs/experiments/tomato_sharpa/recap/b32_s20000.json").read_text())
    assert PLAN["discount_per_step"] == ref["value_gamma_per_step"] == GAMMA
    assert not PLAN["MC_bootstrap"] and not ref["auto_start"]
    assert (
        PLAN["conditions_frames_sha256"]
        == ref["conditions_frames_sha256"]
        == "cc70887248a02979773d4e09ac21c17c84503183e03eae320bcc2305e8507364"
    )
    assert PLAN["feature_sha256"] == ref["feature_sha256"]
    assert PLAN["norm_sha256"] == ref["norm_sha256"]
    assert ref["feature_extraction"]["batch"] == 24 and "RTX PRO 5000" in ref["feature_extraction"]["gpu_model"]
    assert ref["batch_size"] == 32 and ref["steps"] == 20000
    assert PLAN["head"]["outputs"] == 1 and PLAN["head"]["input_dim"] == 2112
    assert ref["completed_checkpoint_steps"] == list(range(2500, 20001, 2500))
    assert PLAN["condition_dropout"] == ref["dropout"] == 0.3


def test_sealed_feature_verifier_checks_sha_and_frame_identity(tmp_path):
    from openpi.training.recap import digest
    from scripts.recap_v3.features.verify import verify

    inputs, cache = tmp_path / "inputs", tmp_path / "cache"
    inputs.mkdir()
    cache.mkdir()
    table = pa.table(
        {
            "episode_uid": ["a", "a"],
            "source_frame_index": [0, 1],
            "source_timestamp_ns": [0, 33333333],
            "stage_prompt": ["pickup", "pickup"],
            "stage_filled": [False, False],
        }
    )
    pq.write_table(table, inputs / "frames.parquet")
    cfg = {**PLAN, "head": {**PLAN["head"], "input_dim": 2106}}
    meta = {"schema": "recap-experience-v2", "config": cfg, "frames_sha256": digest(inputs / "frames.parquet")}
    (inputs / "manifest.json").write_text(json.dumps(meta))
    (inputs / "_SUCCESS").write_text(digest(inputs / "manifest.json"))
    np.save(cache / "features.npy", np.zeros((2, 2106), np.float32))
    pq.write_table(
        table.select(["episode_uid", "source_frame_index", "source_timestamp_ns"]), cache / "frame_identity.parquet"
    )
    proof = {
        "schema": "recap-experience-features-v2",
        "experience_manifest_sha256": digest(inputs / "manifest.json"),
        "checkpoint": PLAN["checkpoint"],
        "norm_sha256": PLAN["norm_sha256"],
        "conditioned": False,
        "prompt_field": "stage_prompt",
        "feature_sha256": digest(cache / "features.npy"),
        "frame_identity_sha256": digest(cache / "frame_identity.parquet"),
        "backbone_sha256": "a" * 64,
    }
    (cache / "manifest.json").write_text(json.dumps(proof))
    (cache / "_SUCCESS").write_text(digest(cache / "manifest.json"))
    assert verify(cache, inputs)["frames"] == 2
    # Even self-consistent file hashes cannot excuse an identity permutation.
    pq.write_table(
        table.take([1, 0]).select(["episode_uid", "source_frame_index", "source_timestamp_ns"]),
        cache / "frame_identity.parquet",
    )
    proof["frame_identity_sha256"] = digest(cache / "frame_identity.parquet")
    (cache / "manifest.json").write_text(json.dumps(proof))
    (cache / "_SUCCESS").write_text(digest(cache / "manifest.json"))
    with pytest.raises(AssertionError):
        verify(cache, inputs)
