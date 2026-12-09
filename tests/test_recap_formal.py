"""Configuration and held-out acceptance checks; no optimization or GPU work."""

import json

import numpy as np
import pytest

from scripts.recap_formal import DEFAULT_PLAN
from scripts.recap_formal import check_inputs
from scripts.recap_formal import quality_metrics
from scripts.recap_formal import validate_plan
from scripts.recap_formal import value_metrics


def test_formal_plan_is_blocked_and_local_inputs_are_not_assumed(tmp_path, monkeypatch):
    from training_configs.experiments.tomato_sharpa.recap.policy import build_config

    plan = validate_plan(DEFAULT_PLAN)
    assert plan["head"]["parameters"] == 539649
    assert plan["split"]["quality_train"]["valid"] + plan["split"]["quality_validation"]["valid"] == 150172
    assert plan["head"]["outputs"] == 1
    assert not check_inputs(plan, tmp_path)["head_inputs_verified"]
    monkeypatch.setenv("PI05_RECAP_POLICY_RELEASE", str(DEFAULT_PLAN.with_name("policy.release.example.json")))
    with pytest.raises(ValueError, match="awaiting accepted Value"):
        build_config()
    template = json.loads(DEFAULT_PLAN.with_name("policy.release.example.json").read_text())
    ready = tmp_path / "release.json"
    ready.write_text(json.dumps({**template, "status": "ready"}))
    monkeypatch.setenv("PI05_RECAP_POLICY_RELEASE", str(ready))
    with pytest.raises(ValueError, match="accepted Advantage"):
        build_config()


def test_policy_template_cannot_drift_from_plan(tmp_path):
    plan = json.loads(DEFAULT_PLAN.read_text())
    target = tmp_path / DEFAULT_PLAN.name
    target.write_text(json.dumps({**plan, "auto_start": True}))
    (tmp_path / "policy.release.example.json").write_text(
        DEFAULT_PLAN.with_name("policy.release.example.json").read_text()
    )
    with pytest.raises(ValueError, match="Invalid single-head"):
        validate_plan(target)


def test_majority_quality_predictor_fails_balanced_gate():
    labels = np.array([0] + [1] * 99)
    result = quality_metrics(labels, np.full(100, 0.99))
    assert result["balanced_accuracy"] == 0.5
    assert result["negative_recall"] == 0
    good = quality_metrics([0, 1], [0.1, 0.9])
    assert good["balanced_accuracy"] == 1
    assert good["balanced_bce"] < np.log(2)
    with pytest.raises(ValueError, match="Invalid validation"):
        quality_metrics([0, 1], [0.1, np.nan])


def test_return_baselines_use_training_targets_only():
    result = value_metrics([0, 0, 0], [1, 3], [1, 3])
    assert result["mae"] == 0
    assert result["rmse"] == 0
    assert result["constant_median_mae"] == 2
    assert result["constant_mean_rmse"] == pytest.approx(np.sqrt(5))


def test_value_promotion_stops_before_using_any_checkpoint():
    from scripts.recap_formal import assess

    plan = validate_plan(DEFAULT_PLAN)
    plan["value_target_review"] = {"status": "blocked", "reason": "negative feedback coverage regression"}
    result = assess(plan, "value", "not-a-checkpoint", "not-a-score-file")
    assert not result["accepted"]
    assert "negative feedback" in result["reason"]
    assert not result["formal_training_started"]
