"""One-head fitted n-step TD on observed contiguous segments, never across gaps."""

from dataclasses import dataclass

import numpy as np

from openpi.training.recap import _trajectory_inputs


@dataclass(frozen=True)
class TDPlan:
    reward_return: np.ndarray
    bootstrap_index: np.ndarray
    bootstrap_discount: np.ndarray
    horizon: np.ndarray
    valid: np.ndarray


def plan_td(uid, reward, terminal, break_after, *, gamma, steps):
    """At a cut, bootstrap at the LAST observed eligible state, before its edge.

    The reward at that endpoint is not consumed without an observed successor.
    An isolated nonterminal state therefore has no target. Only real terminals
    have zero continuation. No extra trainable network is introduced.
    """
    if type(steps) is not int or steps <= 0 or not np.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("Invalid TD horizon or gamma")
    uid, reward, terminal, breaks = _trajectory_inputs(uid, reward, terminal, break_after)
    n = len(reward)
    sums = np.full(n, np.nan)
    bootstrap = np.full(n, -1, np.int64)
    discount = np.zeros(n)
    horizon = np.zeros(n, np.int32)
    eligible = np.isfinite(reward)
    connected = eligible[:-1] & eligible[1:] & (uid[:-1] == uid[1:]) & ~breaks[:-1] & ~terminal[:-1]
    starts = np.flatnonzero(eligible & np.r_[True, ~connected])
    ends = np.flatnonzero(eligible & np.r_[~connected, True])
    kernel = gamma ** np.arange(steps - 1, -1, -1)
    for start, end in zip(starts, ends, strict=True):
        ids = np.arange(start, end + 1)
        available = end - ids + int(terminal[end])
        k = np.minimum(steps, available)
        used = reward[start : end + 1].copy()
        if not terminal[end]:
            used[-1] = 0  # Endpoint reward has no observed outgoing transition.
        sums[ids] = np.convolve(used, kernel, mode="full")[steps - 1 : steps - 1 + len(ids)]
        horizon[ids] = k
        needs_bootstrap = (k > 0) & (ids + k <= end)
        bootstrap[ids[needs_bootstrap]] = (ids + k)[needs_bootstrap]
        discount[ids[needs_bootstrap]] = gamma ** k[needs_bootstrap]
    valid = horizon > 0
    sums[~valid] = np.nan
    return TDPlan(sums, bootstrap, discount, horizon, valid)


def targets_from_values(plan, values):
    """Detached NumPy snapshot: gradients can only reach the prediction head."""
    values = np.asarray(values, float)
    if values.shape != plan.valid.shape:
        raise ValueError("TD snapshot shape differs")
    use = plan.valid & (plan.bootstrap_index >= 0)
    if not np.isfinite(values[plan.bootstrap_index[use]]).all():
        raise ValueError("Non-finite TD bootstrap value")
    target = plan.reward_return.copy()
    target[use] += plan.bootstrap_discount[use] * values[plan.bootstrap_index[use]]
    return target


def read_td(table, config):
    """Recompute the trajectory proof; reject forged cross-gap/UID bootstraps."""
    expected = plan_td(
        np.asarray(table["episode_uid"].to_pylist()),
        np.asarray(table["reward"], float),
        np.asarray(table["terminal"], bool),
        np.asarray(table["break_after"], bool),
        gamma=config.gamma,
        steps=config.lookahead_steps,
    )
    for name, array in [
        ("td_reward_return", expected.reward_return),
        ("td_bootstrap_index", expected.bootstrap_index),
        ("td_bootstrap_discount", expected.bootstrap_discount),
        ("td_horizon", expected.horizon),
        ("td_valid", expected.valid),
    ]:
        actual = np.asarray(table[name])
        equal = (
            np.allclose(actual, array, rtol=1e-12, atol=1e-12, equal_nan=True)
            if np.issubdtype(array.dtype, np.floating)
            else np.array_equal(actual, array)
        )
        if not equal:
            raise ValueError(f"TD trajectory proof differs: {name}")
    return expected


def td_metrics(plan, values, labels, mask):
    """Held-out Bellman residuals, with separate signed-feedback contexts."""
    values, labels, mask = np.asarray(values, float), np.asarray(labels, float), np.asarray(mask, bool)
    target = targets_from_values(plan, values)
    error = np.abs(target - values)
    result = {}
    for name, context in [("all", np.ones(len(mask), bool)), ("negative", labels == 0), ("positive", labels == 1)]:
        ids = mask & plan.valid & context
        if not ids.any():
            raise ValueError(f"No held-out TD {name} samples")
        result[name] = {
            "samples": int(ids.sum()),
            "mae": float(error[ids].mean()),
            "zero_value_baseline_mae": float(np.abs(plan.reward_return[ids]).mean()),
        }
    return result
