"""Field adaptation only: standard LeRobotDataset -> existing OpenPI transforms."""

import dataclasses

import jax
import numpy as np

PARTS = (7, 22, 7, 22)


@jax.tree_util.register_pytree_node_class
class LocalRecapBatch(tuple):
    """The existing four training items, with separate scalar supervision."""

    def __new__(cls, observation, actions, loss_weight, action_weight, supervision):
        out = super().__new__(cls, (observation, actions, loss_weight, action_weight))
        out.recap_supervision = supervision
        return out

    def tree_flatten(self):
        return (*tuple(self), self.recap_supervision), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@dataclasses.dataclass(frozen=True)
class PreserveLocalSupervision:
    transform: object
    conditioner: object = None

    def __call__(self, data):
        condition = np.asarray(data["recap.local01_condition"], np.int8)
        known = np.asarray(data["recap.local01_known"], bool)
        horizon = np.asarray(data.get("source_recap.max_horizon", data["recap.max_horizon"]), np.int64)
        mask = np.asarray(data.get("source_recap.action_mask", data["recap.action_mask"]), bool)
        actions = np.asarray(data["action"])
        h = actions.shape[0]
        if condition.shape != (4,) or known.shape != (4,) or horizon.shape != (4,) or mask.shape != (58,):
            raise ValueError("Invalid Local RECAP supervision shapes")
        if np.any(condition[~known] != -1) or not np.isin(condition[known], [0, 1]).all() or np.any(horizon < 0):
            raise ValueError("Unknown must remain unsupervised, not negative")
        weight = (np.arange(h)[:, None] < np.repeat(horizon, PARTS)[None, :]) & mask[None, :]
        if "action_is_pad" in data:
            weight &= ~np.asarray(data["action_is_pad"], bool)[:, None]
        condition_valid = True
        if self.conditioner is not None:
            data, condition_valid = self.conditioner(data)
        result = self.transform(data)
        result["bc_action_weight"] = weight.astype(np.float32)
        result["actions"] = np.where(weight, result["actions"], 0).astype(np.float32)
        result["recap_supervision"] = {
            "quality_label": np.asarray(data["quality_label"], np.float32),
            "quality_known": np.asarray(data["quality_known"], bool),
            "quality_conflict": np.asarray(data["quality_conflict"], bool),
            "condition_valid": np.asarray(condition_valid),
            "action_mask": mask,
            "max_horizon": horizon.astype(np.int32),
            "episode_index": np.asarray(data["episode_index"], np.int32),
            "source_frame_index": np.asarray(data["source_frame_index"], np.int32),
        }
        return result
