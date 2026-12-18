"""Static FLASH coefficient layouts. Packed order is degree first, then physical joint."""

import dataclasses
import hashlib

import jax.numpy as jnp
import numpy as np

from openpi.shared.flash_delta_t3 import ARMS
from openpi.shared.flash_delta_t3 import MASK
from openpi.shared.flash_polynomial import FlashPolynomial

HANDS = np.flatnonzero(~MASK)
DEGREES = {"U6": (6, 6), "H6_12": (6, 12), "U12": (12, 12)}
LEGACY_OPTIONS = {
    "flash_representation": "U6",
    "flash_loss_reduction": "valid_mean",
    "flash_arm_loss_weight": 0.5,
    "flash_hand_loss_weight": 0.5,
}


@dataclasses.dataclass(frozen=True)
class FlashRepresentation:
    name: str = "U6"
    history_reg_lambda: float = 0.1

    def __post_init__(self):
        if not isinstance(self.name, str) or self.name not in DEGREES or not np.isfinite(self.history_reg_lambda):
            raise ValueError("Invalid FLASH representation or regularizer")
        arm, hand = DEGREES[self.name]
        valid = np.arange(max(arm, hand) + 1)[:, None] <= np.where(MASK, arm, hand)
        # Derived constants are deliberately outside dataclass equality/hash (NNX static graph).
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "indices", np.flatnonzero(valid).astype(np.int32))
        object.__setattr__(self, "arm", FlashPolynomial(arm, history_reg_lambda=self.history_reg_lambda))
        object.__setattr__(
            self, "hand", self.arm if arm == hand else FlashPolynomial(hand, history_reg_lambda=self.history_reg_lambda)
        )

    @property
    def tokens(self):
        return self.valid.shape[0]

    @property
    def size(self):
        return len(self.indices)

    def contract(self):
        return {
            "version": 1,
            "representation": self.name,
            "arm_degree": self.arm.degree,
            "hand_degree": self.hand.degree,
            "shape": list(self.valid.shape),
            "valid_coefficients": self.size,
            "flatten_order": "degree-major/physical-joint/valid-only",
            "mask_sha256": hashlib.sha256(self.valid.tobytes()).hexdigest(),
            "history_reg_lambda": self.history_reg_lambda,
        }

    def mask(self, x):
        if x.shape[-2:] != self.valid.shape:
            raise ValueError(f"Expected {self.name} coefficients with shape {self.valid.shape}")
        return x if self.arm is self.hand else jnp.where(self.valid, x, 0)

    def pack(self, x):
        flat = self.mask(x).reshape(*x.shape[:-2], -1)
        return flat if self.arm is self.hand else flat[..., self.indices]

    def unpack(self, x):
        if x.shape[-1] != self.size:
            raise ValueError(f"Expected {self.size} valid coefficients")
        if self.arm is not self.hand:
            x = jnp.zeros((*x.shape[:-1], self.valid.size), x.dtype).at[..., self.indices].set(x)
        return x.reshape(*x.shape[:-1], *self.valid.shape)

    def _fit(self, method, values, **kwargs):
        if self.arm is self.hand:
            return getattr(self.arm, method)(values, **kwargs)
        arm = getattr(self.arm, method)(values[..., ARMS], **kwargs)
        hand = getattr(self.hand, method)(values[..., HANDS], **kwargs)
        result = jnp.zeros((len(values), *self.valid.shape), dtype=arm.dtype)
        return result.at[:, : arm.shape[1], ARMS].set(arm).at[:, :, HANDS].set(hand)

    def fit_history(self, history):
        return self._fit("fit_history", history)

    def fit_target(self, target_ext, *, boundary_constraint=True):
        return self._fit("fit_target", target_ext, boundary_constraint=boundary_constraint)

    def _decode(self, method, coeff, extended):
        coeff = self.mask(coeff)
        if self.arm is self.hand:
            return getattr(self.arm, method)(coeff, extended=extended)
        arm = getattr(self.arm, method)(coeff[:, : self.arm.degree + 1, ARMS], extended=extended)
        hand = getattr(self.hand, method)(coeff[..., HANDS], extended=extended)
        return jnp.zeros((*arm.shape[:2], 58), arm.dtype).at[..., ARMS].set(arm).at[..., HANDS].set(hand)

    def reconstruct(self, coeff, *, extended=False):
        return self._decode("reconstruct", coeff, extended)

    def velocity(self, coeff, *, extended=False):
        return self._decode("velocity", coeff, extended)

    def losses(self, error, reduction, weights):
        """Per-example MSE. Mask before squaring to exclude even nonfinite padding."""
        square = jnp.square(self.mask(error))
        arm_mask = self.valid & MASK
        hand_mask = self.valid & ~MASK
        arm = jnp.sum(jnp.where(arm_mask, square, 0), axis=(-2, -1)) / int(arm_mask.sum())
        hand = jnp.sum(jnp.where(hand_mask, square, 0), axis=(-2, -1)) / int(hand_mask.sum())
        if reduction == "group_balanced":
            total = weights[0] * arm + weights[1] * hand
        elif reduction == "valid_mean":
            total = jnp.mean(square, axis=(-2, -1)) if self.arm is self.hand else square.sum((-2, -1)) / self.size
        else:
            raise ValueError("Invalid FLASH loss reduction")
        return total, arm, hand
