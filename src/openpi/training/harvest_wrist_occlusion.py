"""Train-only harvest-stage gated wrist occlusion & left-wrist motion blur augmentation.

Designed for Experiment 1 (breaking right-wrist attention monopoly and activating
the 4th interaction ROI + left wrist during tomato harvesting):
  - Stage gate: applies ONLY when `data["prompt"]` matches `target_prompts`
    (default: harvest_1 / harvest_2 prompt); pickup / adjust_in_hand / return_stem
    are passed through 100% untouched.
  - Visibility gate (verified against 140 real DAgger episodes): checks ONLY the 4th
    interaction ROI (`interaction_0_rgb`), excluding letterboxed full-view fallback
    frames, using the exact HSV tomato-red threshold from `in_hand_crop.py:44`.
    Default threshold `>= 0.0020` (0.20%) skips empty stems (0.00%-0.14%) while
    passing single-remaining-tomato frames (0.20%-0.50%) and full trusses, avoiding
    false triggers from red table buttons or harvested tomatoes in the left basket.
  - Hard invariant: `image_mask["right_wrist_0_rgb"]` ALWAYS remains `np.True_` to
    match real-robot physical hand occlusion (where the camera stream stays alive).
"""

from __future__ import annotations

import dataclasses
import functools
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from openpi import transforms
from openpi.subtasks.tomato_in_hand import ACTION_PROMPTS

DEFAULT_HARVEST_PROMPTS: tuple[str, ...] = (ACTION_PROMPTS["harvest"],)

# Standard Franka FR3 modified DH parameters (Craig convention): (a, d, alpha) for joints 1..7 + flange.
_FR3_MDH: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2.0),
    (0.0, 0.316, np.pi / 2.0),
    (0.0825, 0.0, np.pi / 2.0),
    (-0.0825, 0.384, -np.pi / 2.0),
    (0.0, 0.0, np.pi / 2.0),
    (0.088, 0.0, np.pi / 2.0),
    (0.0, 0.107, 0.0),
)

# Verified rigid transform T_left_fr3_link0_right_fr3_link0 = T_L0_cam0 @ T_cam0_R0
# from ChArUco eye-to-hand calibrations (2026-11-18, RMSE 0.58-1.30 mm).
DEFAULT_T_LEFT_BASE_RIGHT_BASE: tuple[tuple[float, float, float, float], ...] = (
    (0.4736867013, 0.5081013391, -0.7193427126, -0.1708978333),
    (-0.5024946199, -0.5148629354, -0.6945612391, -0.1624703669),
    (-0.7232703962, 0.6904702651, 0.0114344638, -0.2327763838),
    (0.0, 0.0, 0.0, 1.0),
)


def fr3_palm_position_m(q7: np.ndarray, *, palm_z_offset_m: float = 0.18) -> np.ndarray:
    """Analytic Franka FR3 forward kinematics returning palm center (x, y, z) in arm base frame."""
    t_mat = np.eye(4, dtype=np.float64)
    for i in range(7):
        a, d, alpha = _FR3_MDH[i]
        theta = float(q7[i])
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        step = np.array(
            [
                [ct, -st, 0.0, a],
                [st * ca, ct * ca, -sa, -d * sa],
                [st * sa, ct * sa, ca, d * ca],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        t_mat = t_mat @ step
    # Flange offset along Z (0.107m) + Sharpa palm offset along flange +Z.
    return (t_mat @ np.array([0.0, 0.0, _FR3_MDH[7][1] + palm_z_offset_m, 1.0], dtype=np.float64))[:3]


def bimanual_palm_distance_m(
    state: np.ndarray,
    *,
    t_left_base_right_base: tuple[tuple[float, float, float, float], ...] = DEFAULT_T_LEFT_BASE_RIGHT_BASE,
    left_arm_slice: tuple[int, int] = (0, 7),
    right_arm_slice: tuple[int, int] = (29, 36),
    palm_z_offset_m: float = 0.18,
) -> float | None:
    """Compute 3D Euclidean distance (meters) between left and right Sharpa palm centers in left_fr3_link0."""
    arr = np.asarray(state, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < max(left_arm_slice[1], right_arm_slice[1]):
        return None
    q_left = arr[left_arm_slice[0] : left_arm_slice[1]]
    q_right = arr[right_arm_slice[0] : right_arm_slice[1]]
    if not (np.isfinite(q_left).all() and np.isfinite(q_right).all()):
        return None
    p_left = fr3_palm_position_m(q_left, palm_z_offset_m=palm_z_offset_m)
    p_right_r0 = fr3_palm_position_m(q_right, palm_z_offset_m=palm_z_offset_m)
    t_lr = np.asarray(t_left_base_right_base, dtype=np.float64)
    p_right_l0 = (t_lr @ np.array([p_right_r0[0], p_right_r0[1], p_right_r0[2], 1.0], dtype=np.float64))[:3]
    return float(np.linalg.norm(p_left - p_right_l0))

# Per-process / per-worker RNG registry so the frozen dataclass remains hashable & picklable.
_WORKER_RNGS: dict[tuple[int, int, int], np.random.Generator] = {}


def reset_worker_rngs() -> None:
    """Clear cached per-worker RNGs (useful for deterministic unit tests)."""
    _WORKER_RNGS.clear()


def _current_worker_id() -> int:
    try:
        import torch.utils.data

        info = torch.utils.data.get_worker_info()
        return int(info.id) if info is not None else 0
    except Exception:
        return 0


def _get_rng(seed: int, instance_key: int) -> np.random.Generator:
    worker_id = _current_worker_id()
    key = (instance_key, os.getpid(), worker_id)
    rng = _WORKER_RNGS.get(key)
    if rng is None:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), worker_id]))
        _WORKER_RNGS[key] = rng
    return rng


def tomato_red_ratio(rgb_uint8: np.ndarray) -> float:
    """Exact HSV tomato-red pixel ratio matching `sharpa-pi05/.../in_hand_crop.py:44`."""
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 0] < 13) | (hsv[:, :, 0] > 169)) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 60)
    return float(mask.mean())


def is_letterbox_fallback(rgb_uint8: np.ndarray, *, border_rows: int = 8, dark_thresh: float = 5.0) -> bool:
    """Detect letterboxed `current_full_fallback` frames (solid black top & bottom bars)."""
    if rgb_uint8.shape[0] < 2 * border_rows:
        return False
    top_mean = float(rgb_uint8[:border_rows].mean())
    bot_mean = float(rgb_uint8[-border_rows:].mean())
    return top_mean < dark_thresh and bot_mean < dark_thresh


@functools.lru_cache(maxsize=8)
def _load_patch_bank(patch_dir: str) -> tuple[np.ndarray, ...]:
    root = Path(patch_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Occlusion patch directory not found: {root}")
    paths = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not paths:
        raise ValueError(f"No image patches found in occlusion patch directory: {root}")
    patches: list[np.ndarray] = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode occlusion patch image: {path}")
        patches.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return tuple(patches)


def _sample_synthetic_occluder(
    rng: np.random.Generator,
    height: int,
    width: int,
    source_img: np.ndarray | None = None,
) -> np.ndarray:
    """Domain-clean physical hand-occlusion texture (zero stage/plate semantic leakage).

    Mixes two realistic physical occlusion regimes:
      1) Low-frequency metallic/dark-gray smooth hand-shell veil (mimics Sharpa palm close to lens).
      2) Heavy defocus-blurred & darkened source image blended with a low-frequency veil
         (erases all tomato/stem structure while preserving natural camera exposure).
    """
    # Sample a neutral metallic/shadow gray scalar base so occlusion never looks neon magenta/green.
    base_val = rng.integers(55, 195, size=(1, 1, 1), dtype=np.int32)
    tint = rng.integers(-6, 7, size=(1, 1, 3), dtype=np.int32)
    low_h, low_w = max(4, height // 16), max(4, width // 16)
    noise = rng.integers(-22, 23, size=(low_h, low_w, 1), dtype=np.int32)
    field = np.clip(base_val + tint + noise, 0, 255).astype(np.uint8)
    veil = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)
    veil = cv2.GaussianBlur(veil, (31, 31), sigmaX=10.0)
    if source_img is not None and rng.random() < 0.45:
        # Heavy defocus + strong desaturation + darkening so zero tomato cue survives
        k = max(31, (min(height, width) // 4) | 1)
        blurred = cv2.GaussianBlur(source_img, (k, k), sigmaX=max(12.0, k / 3.0))
        gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
        desat = np.repeat(gray[:, :, None], 3, axis=2)
        alpha = float(rng.uniform(0.35, 0.70))
        dark = float(rng.uniform(0.45, 0.85))
        mixed = alpha * veil.astype(np.float32) + (1.0 - alpha) * desat.astype(np.float32) * dark
        return np.clip(mixed, 0, 255).astype(np.uint8)
    return veil


def _sample_patch_image(
    rng: np.random.Generator,
    height: int,
    width: int,
    patch_bank: tuple[np.ndarray, ...],
    source_img: np.ndarray | None = None,
) -> np.ndarray:
    if not patch_bank:
        return _sample_synthetic_occluder(rng, height, width, source_img=source_img)
    patch = patch_bank[int(rng.integers(0, len(patch_bank)))]
    if rng.random() < 0.5:
        patch = patch[:, ::-1, :]
    if patch.shape[:2] != (height, width):
        patch = cv2.resize(patch, (width, height), interpolation=cv2.INTER_AREA)
    else:
        patch = patch.copy()
    # Mild rotation (-12..12 deg) & brightness jitter for texture diversity
    angle = float(rng.uniform(-12.0, 12.0))
    if abs(angle) > 0.5:
        mat = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, float(rng.uniform(1.0, 1.12)))
        patch = cv2.warpAffine(patch, mat, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    gain = float(rng.uniform(0.85, 1.15))
    if abs(gain - 1.0) > 1e-3:
        patch = np.clip(patch.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    # Optional mild defocus blur to mimic close-to-lens hand occlusion
    if rng.random() < 0.4:
        k = int(rng.choice([5, 9, 13]))
        patch = cv2.GaussianBlur(patch, (k, k), sigmaX=0.0)
    return patch


def _apply_partial_right_occlusion(
    img: np.ndarray,
    rng: np.random.Generator,
    patch_bank: tuple[np.ndarray, ...],
    area_range: tuple[float, float],
) -> np.ndarray:
    """Cover 35%-60% of the right-wrist image, biased toward the lower half (truss region)."""
    out = img.copy()
    h, w = out.shape[:2]
    target_area = float(rng.uniform(area_range[0], area_range[1])) * h * w
    # 70% lower-half band occlusion (mimics right hand blocking lower truss), 30% large arbitrary rectangle
    if rng.random() < 0.7:
        rect_w = int(np.clip(round(w * rng.uniform(0.65, 1.0)), 16, w))
        rect_h = int(np.clip(round(target_area / rect_w), 16, int(h * 0.78)))
        x0 = int(rng.integers(0, max(1, w - rect_w + 1)))
        y_max = max(0, h - rect_h)
        y_min = min(y_max, int(h * 0.25))
        y0 = int(rng.integers(y_min, y_max + 1))
    else:
        aspect = float(rng.uniform(0.6, 1.6))
        rect_h = int(np.clip(round(np.sqrt(target_area / aspect)), 16, h))
        rect_w = int(np.clip(round(np.sqrt(target_area * aspect)), 16, w))
        x0 = int(rng.integers(0, max(1, w - rect_w + 1)))
        y0 = int(rng.integers(0, max(1, h - rect_h + 1)))
    occluder = _sample_patch_image(rng, rect_h, rect_w, patch_bank)
    out[y0 : y0 + rect_h, x0 : x0 + rect_w] = occluder
    return out


def _apply_motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply mild directional linear motion blur (k in {5, 7, 9}, random angle 0..180 deg)."""
    k = int(rng.choice([5, 7, 9]))
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    angle = float(rng.uniform(0.0, 180.0))
    mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, mat, (k, k))
    total = float(kernel.sum())
    if total <= 1e-6:
        return img.copy()
    kernel /= total
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def _apply_small_cutout(
    img: np.ndarray,
    rng: np.random.Generator,
    area_range: tuple[float, float],
) -> np.ndarray:
    """Apply a small local cutout (6%-15% area) to left-wrist view."""
    out = img.copy()
    h, w = out.shape[:2]
    target_area = float(rng.uniform(area_range[0], area_range[1])) * h * w
    aspect = float(rng.uniform(0.6, 1.6))
    rect_h = int(np.clip(round(np.sqrt(target_area / aspect)), 8, h // 2))
    rect_w = int(np.clip(round(np.sqrt(target_area * aspect)), 8, w // 2))
    x0 = int(rng.integers(0, max(1, w - rect_w + 1)))
    y0 = int(rng.integers(0, max(1, h - rect_h + 1)))
    base_gray = rng.integers(55, 185, size=(1, 1, 1), dtype=np.int32)
    tint = rng.integers(-6, 7, size=(1, 1, 3), dtype=np.int32)
    fill = np.clip(base_gray + tint, 0, 255).astype(np.uint8)
    out[y0 : y0 + rect_h, x0 : x0 + rect_w] = fill
    return out


@dataclasses.dataclass(frozen=True)
class HarvestWristOcclusion(transforms.DataTransformFn):
    """Train-only harvest-stage gated right-wrist occlusion & left-wrist blur/cutout."""

    seed: int = 42002
    target_prompts: tuple[str, ...] = DEFAULT_HARVEST_PROMPTS
    # Gate strictly on 4th interaction ROI (avoids red-button / basket false positives on left wrist).
    gate_red_min_ratio: float = 0.0020
    # Right-wrist probabilities (mutually exclusive; remainder stays clean).
    right_full_prob: float = 0.32
    right_partial_prob: float = 0.23
    right_partial_area_range: tuple[float, float] = (0.35, 0.60)
    # Left-wrist probabilities (mutually exclusive; 0% full occlusion).
    left_blur_prob: float = 0.28
    left_cutout_prob: float = 0.12
    left_cutout_area_range: tuple[float, float] = (0.06, 0.15)
    # Optional directory of real zero-tomato right-wrist occlusion patches.
    palm_patch_dir: str | None = None
    # Optional 3D bimanual proximity gate (meters): when set, right-wrist occlusion is allowed ONLY
    # when the left and right Sharpa palms are within this 3D distance (protects approach depth cues).
    max_hand_distance_m: float | None = None
    # Key names inside `data["image"]` and `data["image_mask"]`.
    right_wrist_key: str = "right_wrist_0_rgb"
    left_wrist_key: str = "left_wrist_0_rgb"
    interaction_key: str = "interaction_0_rgb"

    def __post_init__(self) -> None:
        if not (0.0 <= self.right_full_prob <= 1.0 and 0.0 <= self.right_partial_prob <= 1.0):
            raise ValueError("Right-wrist occlusion probabilities must be in [0, 1]")
        if self.right_full_prob + self.right_partial_prob > 1.0 + 1e-9:
            raise ValueError("right_full_prob + right_partial_prob must be <= 1.0")
        if not (0.0 <= self.left_blur_prob <= 1.0 and 0.0 <= self.left_cutout_prob <= 1.0):
            raise ValueError("Left-wrist augmentation probabilities must be in [0, 1]")
        if self.left_blur_prob + self.left_cutout_prob > 1.0 + 1e-9:
            raise ValueError("left_blur_prob + left_cutout_prob must be <= 1.0")
        if self.gate_red_min_ratio < 0.0 or self.gate_red_min_ratio > 1.0:
            raise ValueError("gate_red_min_ratio must be in [0, 1]")
        if self.max_hand_distance_m is not None and self.max_hand_distance_m <= 0.0:
            raise ValueError("max_hand_distance_m must be positive when set")

    def _passes_proximity_gate(self, data: dict) -> bool:
        if self.max_hand_distance_m is None:
            return True
        state = data.get("state")
        if state is None:
            return False
        dist_m = bimanual_palm_distance_m(state)
        return dist_m is not None and dist_m <= self.max_hand_distance_m

    def _passes_visibility_gate(self, images: dict[str, np.ndarray], masks: dict[str, Any]) -> bool:
        if self.interaction_key not in images:
            return False
        if self.interaction_key in masks and not bool(np.asarray(masks[self.interaction_key])):
            return False
        roi = np.asarray(images[self.interaction_key])
        if roi.dtype != np.uint8 or roi.ndim != 3 or roi.shape[-1] != 3:
            return False
        if is_letterbox_fallback(roi):
            return False
        return tomato_red_ratio(roi) >= self.gate_red_min_ratio

    def __call__(self, data: dict) -> dict:
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or prompt not in self.target_prompts:
            return data

        images = data.get("image")
        masks = data.get("image_mask", {})
        if not isinstance(images, dict):
            return data

        rng = _get_rng(self.seed, id(self))
        out_images = dict(images)
        out_masks = dict(masks) if isinstance(masks, dict) else masks
        changed = False

        # 1. Right wrist: gated by 4th ROI visibility (+ optional 3D proximity); image_mask ALWAYS True.
        if (
            self.right_wrist_key in out_images
            and self._passes_visibility_gate(out_images, out_masks)
            and self._passes_proximity_gate(data)
        ):
            u_right = float(rng.random())
            if u_right < self.right_full_prob + self.right_partial_prob:
                patch_bank = _load_patch_bank(self.palm_patch_dir) if self.palm_patch_dir else ()
                right_img = np.asarray(out_images[self.right_wrist_key])
                if right_img.dtype == np.uint8 and right_img.ndim == 3 and right_img.shape[-1] == 3:
                    h, w = right_img.shape[:2]
                    if u_right < self.right_full_prob:
                        out_images[self.right_wrist_key] = _sample_patch_image(
                            rng, h, w, patch_bank, source_img=right_img
                        )
                    else:
                        out_images[self.right_wrist_key] = _apply_partial_right_occlusion(
                            right_img, rng, patch_bank, self.right_partial_area_range
                        )
                    # Hard invariant: physical occlusion keeps the camera stream valid (image_mask=True).
                    if isinstance(out_masks, dict) and self.right_wrist_key in out_masks:
                        out_masks[self.right_wrist_key] = np.True_
                    changed = True

        # 2. Left wrist: harvest-stage motion blur / small cutout (NEVER full-image dropout).
        if self.left_wrist_key in out_images:
            u_left = float(rng.random())
            if u_left < self.left_blur_prob + self.left_cutout_prob:
                left_img = np.asarray(out_images[self.left_wrist_key])
                if left_img.dtype == np.uint8 and left_img.ndim == 3 and left_img.shape[-1] == 3:
                    if u_left < self.left_blur_prob:
                        out_images[self.left_wrist_key] = _apply_motion_blur(left_img, rng)
                    else:
                        out_images[self.left_wrist_key] = _apply_small_cutout(
                            left_img, rng, self.left_cutout_area_range
                        )
                    changed = True

        if not changed:
            return data
        result = dict(data)
        result["image"] = out_images
        if isinstance(out_masks, dict):
            result["image_mask"] = out_masks
        return result
