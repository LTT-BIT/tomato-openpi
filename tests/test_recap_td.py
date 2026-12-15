"""Signed-feedback TD coverage without invented terminal states or gap crossings."""

import numpy as np
import pyarrow as pa
import pytest

from openpi.training.recap import RewardConfig
from openpi.training.recap import monte_carlo_returns
from openpi.training.recap_td import plan_td
from openpi.training.recap_td import read_td
from openpi.training.recap_td import targets_from_values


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
