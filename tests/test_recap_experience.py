"""v2 contracts: MC-only targets, policy-only rank, masks and zero-delta LoRA."""

import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pytest

from openpi.models.model import Observation
from openpi.models.pi0 import drop_advantage_condition
from openpi.models.recap_value import train_step
from openpi.training.local_recap import PreserveLocalSupervision
from openpi.training.recap_experience import advantage_prompt
from openpi.training.recap_experience import conditions
from openpi.training.recap_experience import cost_targets
from openpi.training.recap_experience import monte_carlo_returns
from openpi.training.recap_experience_policy import AdvantagePrompt
from openpi.training.recap_experience_policy import strict_fullft_to_lora
from openpi.training.recap_experience_value import create_head
from openpi.training.recap_experience_value import restore_state
from openpi.training.recap_experience_value import save_state
from openpi.training.recap_experience_value import value_metrics
from openpi.training.recap_td import plan_td

PLAN = json.loads(Path("training_configs/experiments/tomato_sharpa/recap/v2.json").read_text())


def test_costs_use_strict_last_policy_retained_time_and_mc():
    stamps = np.array([1, 2, 1000000000, 1000000001, 9000000000])
    policy = np.array([1, 1, 0, 1, 0], bool)
    events = [
        {"event_key": "a", "human_start_ns": 3},
        {"event_key": "b", "human_start_ns": 4},
        {"event_key": "c", "human_start_ns": 0},
    ]
    reward, count, missing = cost_targets(stamps, policy, events, PLAN)
    np.testing.assert_allclose(reward, np.array([-1, -301, -1, -1, 0]) / 9672)
    assert count.tolist() == [0, 2, 0, 0, 0]
    assert missing == ["c"]
    np.testing.assert_allclose(monte_carlo_returns(["a"] * 5, reward), np.cumsum(reward[::-1])[::-1])
    np.testing.assert_allclose(monte_carlo_returns(["a", "a", "b"], [-1, 0, -2]), [-1, 0, -2])
    changed = {**PLAN, "execute_steps": 1, "n_steps": 1}
    np.testing.assert_array_equal(cost_targets(stamps, policy, events, changed)[0], reward)


def tiny_table():
    n = 10
    uid = np.array(["episode"] * n)
    r = np.array([-1] * 9 + [0]) / 9672
    td = plan_td(uid, r, np.arange(n) == n - 1, np.zeros(n, bool), gamma=1, steps=50)
    return pa.table(
        {
            "episode_uid": uid,
            "stage_prompt": [PLAN["dagger_stage_prompt_map"]["harvest_1"]] * n,
            "stage_filled": np.zeros(n, bool),
            "source_frame_index": np.arange(n),
            "role": ["demo", "dagger", "dagger", "dagger", "dagger", "dagger", "dagger", "dagger", "dagger", "dagger"],
            "is_human": [False, True, False, False, False, False, False, False, False, False],
            "is_policy": [True, False, True, False, True, True, True, True, True, True],
            "action_valid": [True, False, True, True, False, True, True, True, True, True],
            "retry_roll_negative": [False, False, True, False, False, False, False, False, False, False],
            "early_pre_window": [False] * 5 + [True] + [False] * 4,
            "terminal": np.arange(n) == n - 1,
            "break_after": np.zeros(n, bool),
            "reward": r,
            "return_target": monte_carlo_returns(uid, r),
            "td_reward_return": td.reward_return,
            "td_bootstrap_index": td.bootstrap_index,
            "td_bootstrap_discount": td.bootstrap_discount,
            "td_horizon": td.horizon,
            "td_valid": td.valid,
        }
    )


def test_condition_priorities_policy_valid_candidates_and_early_switch():
    table = tiny_table()
    raw, label, source = conditions(table, np.zeros(10), PLAN)
    assert label[:5].tolist() == [1, 1, 0, None, None]
    assert source[3:5].tolist() == ["unconditioned", "unconditioned"]
    assert (label[5:] == 1).sum() == 2  # ceil(5*.3), deterministic ties
    _, label2, source2 = conditions(table, np.zeros(10), {**PLAN, "early_pre_window": "unconditioned"})
    assert label2[5] is None
    assert source2[5] == "unconditioned"
    assert (label2[6:] == 1).sum() == 2
    np.testing.assert_allclose(raw, np.asarray(table["return_target"]))


def test_unknown_and_unconditioned_never_gate_action_loss():
    data = {
        "action": np.ones((50, 58)),
        "recap.local01_condition": np.full(4, -1),
        "recap.local01_known": np.zeros(4, bool),
        "recap.action_mask": np.zeros(58, bool),
        "recap.max_horizon": np.zeros(4, int),
        "source_recap.action_mask": np.ones(58, bool),
        "source_recap.max_horizon": np.array([3, 2, 1, 4]),
        "recap.action_weight": np.full(58, 0.25),
        "quality_label": 0.0,
        "quality_known": False,
        "quality_conflict": False,
        "episode_index": 0,
        "source_frame_index": 0,
    }
    out = PreserveLocalSupervision(lambda d: {"actions": d["action"]}, lambda d: (d, False))(data)
    assert out["bc_action_weight"].sum() == 3 * 7 + 2 * 22 + 7 + 4 * 22
    assert set(np.unique(out["bc_action_weight"])) == {0.0, 1.0}


def test_dropout_only_selects_prompt_and_preserves_state():
    obs = Observation(
        images={},
        image_masks={},
        state=jnp.ones((3, 58)),
        tokenized_prompt=jnp.full((3, 8), 2, jnp.int32),
        tokenized_prompt_mask=jnp.ones((3, 8), bool),
        unconditioned_tokenized_prompt=jnp.full((3, 8), 7, jnp.int32),
        unconditioned_tokenized_prompt_mask=jnp.ones((3, 8), bool),
    )
    out = drop_advantage_condition(obs, jax.random.key(1), 1.0)
    np.testing.assert_array_equal(out.tokenized_prompt, 7)
    np.testing.assert_array_equal(out.state, obs.state)
    np.testing.assert_array_equal(drop_advantage_condition(obs, jax.random.key(1), 0.0).tokenized_prompt, 2)
    assert advantage_prompt("Harvest", None) == "Harvest"
    assert (
        AdvantagePrompt()({"prompt": "Harvest", "recap.stage_filled": True, "recap.condition": 1})["prompt"]
        == "Harvest"
    )
    assert AdvantagePrompt()({"prompt": "Harvest"})["prompt"] == "Harvest Advantage: positive."


def test_lora_rejects_missing_base_and_initializes_only_explicit_zero_delta_adapters():
    ref = {"base": np.ones((3, 2)), "adapter_lora_a": np.ones((3, 1)), "adapter_lora_b": np.ones((1, 2))}
    loaded = {"base": np.full((3, 2), 4.0)}
    out = strict_fullft_to_lora(loaded, ref)
    np.testing.assert_array_equal(out["base"], loaded["base"])
    np.testing.assert_array_equal(out["adapter_lora_a"] @ out["adapter_lora_b"], 0)
    with pytest.raises(ValueError, match="Missing checkpoint base"):
        strict_fullft_to_lora({}, ref)
    with pytest.raises(ValueError, match="shape"):
        strict_fullft_to_lora({"base": np.zeros((4, 2))}, ref)
    with pytest.raises(ValueError, match="unexpected"):
        strict_fullft_to_lora({**loaded, "foreign": np.zeros(1)}, ref)


def test_cpu_mc_head_backward_save_resume_exact(tmp_path):
    options = {**PLAN["head"], "input_dim": 2106, "hidden_dim": 16}
    head, optimizer = create_head(options, 0)
    x = jnp.asarray(np.random.default_rng(0).normal(size=(8, 2106)), jnp.float32)
    y = jnp.linspace(-1, 0, 8)
    update = nnx.jit(lambda h, o: train_step(h, o, x, y, jnp.ones(8, bool), objective="return"))
    before = np.asarray(head(x))
    loss = update(head, optimizer)
    assert np.isfinite(loss)
    assert not np.array_equal(before, np.asarray(head(x)))
    save_state(tmp_path, head, optimizer, {"completed_epochs": 1, "step": 1})
    resumed, opt2 = create_head(options, 99)
    assert restore_state(tmp_path, resumed, opt2)["step"] == 1
    np.testing.assert_array_equal(head(x), resumed(x))
    update(head, optimizer)
    update(resumed, opt2)
    for a, b in zip(jax.tree.leaves(nnx.state(head)), jax.tree.leaves(nnx.state(resumed)), strict=True):
        np.testing.assert_array_equal(a, b)


def test_validation_pair_residual_uses_mc_and_never_crosses_episodes():
    n = 120
    uid = ["a"] * 60 + ["b"] * 60
    g = monte_carlo_returns(uid, np.full(n, -1 / 9672))
    t = pa.table({"episode_uid": uid, "return_target": g})
    # An episode-specific constant value error cancels in within-episode differences.
    v = g + np.r_[np.ones(60), np.full(60, 2)]
    m = value_metrics(t, v, np.ones(n, bool))
    assert m["paired_residual_pairs"] == 20
    assert m["paired_residual_std"] < 1e-14
    assert m["validation_mae"] == pytest.approx(1.5)
    assert m["fifty_step_scale"] == pytest.approx(50 / 9672)


def test_v2_actor_configuration_passes_standard_runner_validation(monkeypatch, tmp_path):
    from scripts.run_training import validate_config
    from training_configs.experiments.tomato_sharpa.recap import policy_v2

    monkeypatch.setenv("PI05_RECAP_EXPERIENCE", str(tmp_path))
    monkeypatch.setattr(
        policy_v2,
        "load_experience",
        lambda *a, **k: (
            {
                "config": PLAN,
                "backbone_sha256": "a" * 64,
                "episodes": [{"root": "/test/demo"}, {"root": "/test/dagger"}],
            },
            None,
        ),
    )
    monkeypatch.setattr(policy_v2, "digest", lambda *a: "a" * 64)
    config = policy_v2.build_config()
    validate_config(config)
    assert config.batch_size == 32
    assert config.fsdp_devices == 8
    assert config.num_train_steps == 20000
    assert config.model.advantage_condition_dropout == 0.3
    assert config.data.extra_delta_transform
    assert config.data.repo_id == config.policy_metadata["dataset_repo_id"] == "franka_sharpa/recap-v2"
    frozen = nnx.filterlib.to_predicate(config.freeze_filter)
    assert frozen(("PaliGemma", "img", "kernel"), nnx.Param(np.ones(1)))
    assert not frozen(("PaliGemma", "llm", "q_lora_a"), nnx.Param(np.ones(1)))


def test_prediction_audit_requires_complete_nested_block():
    from scripts.recap_prediction_audit import full_block

    assert full_block({"payload": {"actions": [[0.0] * 58] * 50}})
    assert not full_block({"action": [0.0] * 58})
    assert not full_block({"actions": [[0.0] * 58] * 15})


def test_cpu_crossfit_early_stop_and_resume(monkeypatch, tmp_path):
    import shutil

    import pyarrow.parquet as pq

    from openpi.training import recap_experience_value as value
    from openpi.training.recap_crossfit import validate_oof

    monkeypatch.setenv("WANDB_MODE", "disabled")
    uid = np.repeat([f"u{i}" for i in range(20)], 60)
    table = pa.table(
        {
            "episode_uid": uid,
            "role": np.repeat(["demo", "dagger"] * 10, 60),
            "source_frame_index": np.tile(np.arange(60), 20),
            "return_target": np.tile(np.arange(-59, 1) / 9672, 20),
            "value_near_takeover": np.tile((np.arange(60) == 0) | (np.arange(60) >= 50), 20),
        }
    )
    options = {
        **PLAN["head"],
        "max_epochs": 4,
        "early_stop_patience": 1,
        "early_stop_min_delta": 1e6,
        "batch_size": 8,
        "hidden_dim": 4,
    }
    meta = {"config": {**PLAN, "head": options}, "episodes": []}
    x = np.random.default_rng(0).normal(size=(len(table), 2106)).astype(np.float32)
    monkeypatch.setattr(value, "load_cache", lambda *a: (x, meta, table, {"backbone_sha256": "a" * 64}))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "manifest.json").write_text("{}")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text("{}")
    full = tmp_path / "fit"
    interrupted = tmp_path / "interrupted"
    resumed = tmp_path / "resume"
    run = value.fit(cache, inputs, full, device="cpu")
    report = json.loads((full / "validation.json").read_text())
    assert len(report["folds"]) == 5
    assert all(f["early_stopped"] and f["trained_epochs"] == 2 and f["best_epoch"] == 1 for f in report["folds"])
    assert report["pooled_oof"]["global"]["validation_frames"] == len(table)
    assert report["pooled_oof"]["near_takeover"]["paired_residual_pairs"] > 0
    assert set(report["pooled_oof"]["global"]["reference_comparison"]) == {"0.0052", "0.0155"}
    scores = pq.read_table(full / "predictions.parquet")
    proof = json.loads((full / "predictions.json").read_text())
    validate_oof(table, scores, proof)
    interrupted.mkdir()
    shutil.copy2(full / "config.json", interrupted / "config.json")
    for f in range(5):
        dst = interrupted / f"fold-{f}"
        dst.mkdir()
        shutil.copytree(full / f"fold-{f}" / "epoch-001", dst / "epoch-001")
    value.fit(cache, inputs, resumed, device="cpu", resume=interrupted)
    np.testing.assert_array_equal(
        scores["predicted_value"], pq.read_table(resumed / "predictions.parquet")["predicted_value"]
    )
    forged = {**proof, "fold_plan": [dict(p) for p in run["fold_plan"]]}
    forged["fold_plan"][0]["train_uids"] = (
        forged["fold_plan"][0]["train_uids"] + forged["fold_plan"][0]["outer_test_uids"]
    )
    with pytest.raises(ValueError, match="leakage"):
        validate_oof(table, scores, forged)


def test_publish_preserves_mc_and_source_and_allows_early_override(tmp_path):
    import pyarrow.parquet as pq

    from openpi.training.recap import digest
    from openpi.training.recap_crossfit import episode_folds
    from openpi.training.recap_crossfit import split_fold
    from openpi.training.recap_experience import publish_conditions
    from openpi.training.recap_experience_policy import load_experience

    base = tiny_table()
    table = pa.concat_tables(
        [
            base.set_column(
                base.column_names.index("episode_uid"), "episode_uid", pa.array([f"e{i}"] * len(base))
            ).set_column(
                base.column_names.index("role"), "role", pa.array(["demo" if i % 2 == 0 else "dagger"] * len(base))
            )
            for i in range(10)
        ]
    )
    for name, kind in [
        ("predicted_value", pa.float64()),
        ("raw_advantage", pa.float64()),
        ("condition", pa.int8()),
        ("indicator_source", pa.string()),
    ]:
        table = table.append_column(name, pa.nulls(len(table), type=kind))
    table = table.append_column("local01_condition", pa.array([[0, -1, -1, -1]] * len(table)))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pq.write_table(table, inputs / "frames.parquet")
    meta = {
        "schema": "recap-experience-v2",
        "config": PLAN,
        "episodes": [],
        "frames_sha256": digest(inputs / "frames.parquet"),
        "status": "value_predictions_pending",
    }
    (inputs / "manifest.json").write_text(json.dumps(meta))
    (inputs / "_SUCCESS").write_text(digest(inputs / "manifest.json"))
    values = tmp_path / "values.parquet"
    pq.write_table(
        pa.table(
            {
                "episode_uid": table["episode_uid"],
                "source_frame_index": table["source_frame_index"],
                "predicted_value": np.zeros(len(table)),
                "prediction_fold": episode_folds(table, 3),
            }
        ),
        values,
    )
    values.with_suffix(".json").write_text(
        json.dumps(
            {
                "diagnostic_only": False,
                "backbone_sha256": "a" * 64,
                "objective": "MC-gamma1-Huber",
                "experience_manifest_sha256": digest(inputs / "manifest.json"),
                "predictions_sha256": digest(values),
                "seed": 3,
                "prediction_method": "episode_5fold_crossfit",
                "fold_plan": [
                    {
                        "train_uids": sorted(set(np.asarray(table["episode_uid"])[a])),
                        "inner_validation_uids": sorted(set(np.asarray(table["episode_uid"])[b])),
                        "outer_test_uids": sorted(set(np.asarray(table["episode_uid"])[c])),
                    }
                    for a, b, c in [split_fold(table, episode_folds(table, 3), f, 3, 0.2) for f in range(5)]
                ],
            }
        )
    )
    output = tmp_path / "published"
    publish_conditions(inputs, values, output, early_pre_window="unconditioned")
    published, frames = load_experience(output, require_conditions=True)
    assert published["value_split_seed"] == 3
    assert published["config"]["early_pre_window"] == "unconditioned"
    assert frames["condition"][15].as_py() is None
    assert frames["return_target"].equals(table["return_target"])
    assert frames["local01_condition"].equals(table["local01_condition"])
    assert digest(inputs / "frames.parquet") == meta["frames_sha256"]


def test_stage_fill_mapping_and_ambiguous_transition_guard():
    from openpi.training.recap_experience import stage_instructions

    config = {**PLAN, "stage_fill": {**PLAN["stage_fill"], "max_fraction_per_episode": 0.9}}
    prompts, filled, position, resolved = stage_instructions(
        [None, "pickup", None, "pickup", "harvest_1", None], config
    )
    assert resolved == ["pickup", "pickup", "pickup", "pickup", "harvest_1", "harvest_1"]
    assert position == ["beginning", "recorded", "middle", "recorded", "recorded", "end"]
    assert filled.sum() == 3
    assert prompts[0] == PLAN["dagger_stage_prompt_map"]["pickup"]
    with pytest.raises(ValueError, match="distinct phases"):
        stage_instructions(["pickup", None, "harvest_1"], config)
    with pytest.raises(ValueError, match="Concentrated"):
        stage_instructions([None] * 10 + ["pickup"], PLAN)


def test_filled_stage_overrides_forced_conditions_and_excludes_rank():
    t = tiny_table()
    filled = np.array([False, True, True, False, False, True, False, False, False, False])
    t = t.set_column(t.column_names.index("stage_filled"), "stage_filled", pa.array(filled))
    _, label, source = conditions(t, np.zeros(len(t)), PLAN)
    assert all(label[i] is None and source[i] == "unconditioned" for i in [1, 2, 5])
    assert (label[6:] == 1).sum() == 2


def test_near_sampler_quota_coverage_reproducibility_and_no_holdout():
    from openpi.training.recap_crossfit import near_batches

    train = np.array([True] * 20 + [False] * 4)
    near = np.array([True] * 5 + [False] * 19)
    batches = list(near_batches(train, near, 8, 0.25, 7, 2, 0))
    repeated = list(near_batches(train, near, 8, 0.25, 7, 2, 0))
    for a, b in zip(batches, repeated, strict=True):
        assert len(a) == 8
        assert near[a].sum() == 2
        assert train[a].all()
        np.testing.assert_array_equal(a, b)
    assert set(np.concatenate(batches)) == set(np.flatnonzero(train))


def test_value_neighborhood_uses_source_seconds_and_human_union():
    from openpi.training.recap_experience import value_neighborhood

    ts = np.array([0, 1, 6, 10, 11]) * 1_000_000_000
    policy = np.array([True, True, True, False, True])
    human = np.array([False, False, False, True, False])
    near = value_neighborhood(ts, policy, human, [{"human_start_ns": 10_000_000_000}], 5)
    assert near.tolist() == [False, False, True, True, False]


def test_cache_requires_mapped_stage_prompts_and_is_portable_without_backbone(tmp_path):
    import pyarrow.parquet as pq

    from openpi.training.recap import digest
    from openpi.training.recap_experience_value import load_cache

    table = tiny_table()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pq.write_table(table, inputs / "frames.parquet")
    meta = {
        "schema": "recap-experience-v2",
        "config": PLAN,
        "episodes": [],
        "frames_sha256": digest(inputs / "frames.parquet"),
        "status": "value_predictions_pending",
    }
    (inputs / "manifest.json").write_text(json.dumps(meta))
    (inputs / "_SUCCESS").write_text(digest(inputs / "manifest.json"))
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "features.npy", np.zeros((len(table), 2106), np.float32))
    proof = {
        "schema": "recap-experience-features-v2",
        "experience_manifest_sha256": digest(inputs / "manifest.json"),
        "checkpoint": PLAN["checkpoint"],
        "norm_sha256": PLAN["norm_sha256"],
        "conditioned": False,
        "prompt_field": "stage_prompt",
        "feature_sha256": digest(cache / "features.npy"),
        "backbone_sha256": "a" * 64,
    }

    def seal():
        (cache / "manifest.json").write_text(json.dumps(proof))
        (cache / "_SUCCESS").write_text(digest(cache / "manifest.json"))

    seal()
    assert load_cache(cache, inputs)[0].shape == (len(table), 2106)
    proof["prompt_field"] = "task_prompt"
    seal()
    with pytest.raises(ValueError, match="provenance"):
        load_cache(cache, inputs)
