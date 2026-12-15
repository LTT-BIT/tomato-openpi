"""Read-only V1 feedback adapter and scalar RECAP target definitions.

The published local01 arrays remain untouched. One UID/frame contributes at most
one global quality target, regardless of how many source slots carry that label.
"""

from dataclasses import asdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

V1_SCHEMA = "local01-evidence-v1"
LABELS = "samples/local01_labels.parquet"
CANDIDATES = "samples/local01_candidates.parquet"
VALUE_INDEX = "value/episode_value_index.parquet"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checkpoint_identity(root):
    """Content identity of an Orbax params directory (moved from the removed v1 recap_features)."""
    root = Path(root).resolve(strict=True)
    files = []
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise ValueError("Checkpoint identity must not traverse symlinks")
        if file.is_file():
            files.append(
                {"path": file.relative_to(root).as_posix(), "size": file.stat().st_size, "sha256": digest(file)}
            )
    if not files or not (root / "_METADATA").is_file():
        raise ValueError("Expected a complete Orbax params directory")
    return canonical_hash(files)


def published_tree(root):
    root = Path(root).resolve()
    source = json.loads((root / "meta/info.json").read_text()).get("source_root")
    return Path(source).resolve().parent if source else root.parent.parent


@dataclass(frozen=True)
class RewardConfig:
    """Task adaptation: sparse operator feedback, one shared scalar objective.

    All rewards and V use the same units. Unknown contributes no observed local
    feedback event; this is NOT a claim of neutral quality and not a BCE target.
    Defaults integrate signed feedback per cleaned second, without time penalty
    or episode-success bonus. They do not reproduce the paper's time-only reward.
    """

    fps: int = 30
    feedback_per_second: float = 1.0
    time_cost_per_second: float = 0.0
    success_bonus: float = 0.0
    failure_penalty: float = 1.0
    discount_per_second: float = 0.95
    lookahead_steps: int = 50

    def __post_init__(self):
        if type(self.fps) is not int or self.fps <= 0:
            raise ValueError("fps must be a positive integer")
        if type(self.lookahead_steps) is not int or self.lookahead_steps <= 0:
            raise ValueError("lookahead_steps must be a positive integer")
        if any(not np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Reward parameters must be finite")
        if not 0 < self.discount_per_second <= 1:
            raise ValueError("discount_per_second must be in (0,1]")
        if min(self.feedback_per_second, self.time_cost_per_second, self.failure_penalty) < 0:
            raise ValueError("Feedback, time and failure weights must be nonnegative")

    @property
    def gamma(self):
        return self.discount_per_second ** (1 / self.fps)


def rewards(labels, known, eligible, terminal_outcome, config):
    """Per-step sparse reward; terminal_outcome is 0=none, 1=success, 2=failure.

    Eligibility (including existing F04 exclusion) is supplied independently of
    quality_known: unknown feedback must not turn into invalid state observation.
    Terminal outcomes must be explicitly established by the training adapter.
    """
    labels = np.asarray(labels, dtype=float)
    known, eligible = np.asarray(known, bool), np.asarray(eligible, bool)
    outcome = np.asarray(terminal_outcome)
    if labels.ndim != 1 or not labels.shape == known.shape == eligible.shape == outcome.shape:
        raise ValueError("Reward columns must be aligned 1D arrays")
    if np.any(known & ~np.isin(labels, [0, 1])) or np.any(~np.isin(outcome, [0, 1, 2])):
        raise ValueError("Invalid label or terminal outcome")
    feedback = np.where(known, 2 * np.nan_to_num(labels) - 1, 0)
    result = (config.feedback_per_second * feedback - config.time_cost_per_second) / config.fps
    result += np.where(outcome == 1, config.success_bonus, 0)
    result -= np.where(outcome == 2, config.failure_penalty, 0)
    return np.where(eligible, result, np.nan)


def _trajectory_inputs(uid, reward, terminal, break_after):
    uid, reward = np.asarray(uid), np.asarray(reward, dtype=float)
    terminal, break_after = np.asarray(terminal, bool), np.asarray(break_after, bool)
    if reward.ndim != 1 or not uid.shape == reward.shape == terminal.shape == break_after.shape:
        raise ValueError("Trajectory columns must be aligned 1D arrays")
    # Each UID must occupy one contiguous, chronological segment.
    groups = uid[np.r_[True, uid[1:] != uid[:-1]]] if len(uid) else uid
    if len(set(groups.tolist())) != len(groups):
        raise ValueError("UID segments must be contiguous and ordered")
    for i in np.flatnonzero(terminal):
        if i + 1 < len(uid) and uid[i] == uid[i + 1]:
            raise ValueError("Terminal is only valid at the end of a source episode")
    return uid, reward, terminal, break_after


def monte_carlo_returns(uid, reward, terminal, break_after, gamma):
    """Discounted returns only when a valid path reaches a confirmed terminal.

    UID/file boundaries, unknown endings, exclusions and unexplained gaps cannot
    silently become terminal. Invalid targets are NaN, never fabricated zero.
    """
    if not np.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError("gamma must be in (0,1]")
    uid, reward, terminal, breaks = _trajectory_inputs(uid, reward, terminal, break_after)
    target = np.full(len(reward), np.nan)
    for i in range(len(reward) - 1, -1, -1):
        if not np.isfinite(reward[i]):
            continue
        if terminal[i]:
            target[i] = reward[i]
        elif i + 1 < len(reward) and uid[i] == uid[i + 1] and not breaks[i]:
            target[i] = reward[i] + gamma * target[i + 1]
    return target
