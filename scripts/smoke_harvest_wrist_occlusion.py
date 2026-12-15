"""Pre-training visual & invariant smoke check for Experiment 1 `HarvestWristOcclusion`.

Exports a 16-row 4-view comparison sheet on real local recordings covering:
  - 12 real harvest frames (verifying right-wrist full/partial/clean mix + left-wrist
    motion-blur/cutout/clean mix, with `image_mask["right_wrist_0_rgb"] == True` and
    `base_0_rgb` / `interaction_0_rgb` 100% untouched);
  - 2 real empty-stem harvest frames (`interaction` red < 0.20%, verifying 0% right-wrist
    modification even when red buttons appear in left wrist);
  - 2 real non-harvest frames (`pickup` / `return_stem`, verifying 0% modification).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from openpi.subtasks.tomato_in_hand import ACTION_PROMPTS
from openpi.training.harvest_wrist_occlusion import HarvestWristOcclusion
from openpi.training.harvest_wrist_occlusion import reset_worker_rngs
from openpi.training.harvest_wrist_occlusion import tomato_red_ratio


def _read_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {mp4_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_idx} from {mp4_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize_224(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape[:2] == (224, 224):
        return rgb.copy()
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)


def _load_real_quad(ds_root: Path, ep_idx: int, frame_idx: int, *, named_cams: bool = False) -> dict[str, np.ndarray]:
    vdir = ds_root / "videos/chunk-000"
    ep = f"episode_{ep_idx:06d}.mp4"
    if named_cams:
        keys = {
            "base_0_rgb": "observation.images.head",
            "right_wrist_0_rgb": "observation.images.wrist_right",
            "left_wrist_0_rgb": "observation.images.wrist_left",
            "interaction_0_rgb": "observation.images.interaction",
        }
    else:
        keys = {
            "base_0_rgb": "observation.images.cam0",
            "right_wrist_0_rgb": "observation.images.cam1",
            "left_wrist_0_rgb": "observation.images.cam2",
            "interaction_0_rgb": "observation.images.interaction",
        }
    return {k: _resize_224(_read_frame(vdir / cam / ep, frame_idx)) for k, cam in keys.items()}


def _build_panel_tile(img: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    tile = img.copy()
    cv2.rectangle(tile, (0, 0), (224, 20), (0, 0, 0), -1)
    cv2.putText(tile, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return tile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo-root",
        type=Path,
        default=Path("/home/user/datasets/tomato_inhand204_20261120/source/A/1119_1188_1227_normal"),
    )
    parser.add_argument(
        "--dagger-root",
        type=Path,
        default=Path("/home/user/tomato-openpi/.cache/recap/real-inputs/full/20261125/A/20261125_1_2"),
    )
    parser.add_argument("--seed", type=int, default=42002)
    parser.add_argument("--palm-patch-dir", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("smoke_harvest_wrist_occlusion_16.png"),
    )
    args = parser.parse_args()

    reset_worker_rngs()
    aug = HarvestWristOcclusion(seed=args.seed, palm_patch_dir=args.palm_patch_dir)

    # Auto-discover first 6 available demo episodes
    cam0_dir = args.demo_root / "videos/chunk-000/observation.images.cam0"
    ep_ids = sorted(int(p.stem.split("_")[1]) for p in cam0_dir.glob("episode_*.mp4"))
    if len(ep_ids) < 6:
        raise RuntimeError(f"Expected >= 6 episodes in {cam0_dir}, found {len(ep_ids)}")

    # 12 real harvest frames across 6 episodes + 2 real empty-stem harvest frames + 2 real non-harvest frames
    specs: list[tuple[str, Path, int, int, bool, str]] = [
        ("HARVEST", args.demo_root, ep_ids[0], 750, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[0], 1100, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[1], 700, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[1], 1050, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[2], 700, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[2], 1000, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[3], 750, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[3], 1100, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[4], 700, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[4], 1050, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[5], 700, False, ACTION_PROMPTS["harvest"]),
        ("HARVEST", args.demo_root, ep_ids[5], 1050, False, ACTION_PROMPTS["harvest"]),
        ("EMPTY_STEM", args.dagger_root, 0, 4025, True, ACTION_PROMPTS["harvest"]),
        ("EMPTY_STEM", args.dagger_root, 0, 4125, True, ACTION_PROMPTS["harvest"]),
        ("PICKUP", args.demo_root, ep_ids[0], 120, False, ACTION_PROMPTS["pickup"]),
        ("RETURN", args.demo_root, ep_ids[0], 1800, False, ACTION_PROMPTS["return"]),
    ]

    # Columns: [head, cam1_orig, cam1_aug, cam2_orig, cam2_aug, 4th_ROI] -> 6 * 224 = 1344px wide
    tile_h, tile_w, hdr_h, top_h = 224, 224, 26, 34
    canvas = np.full((top_h + len(specs) * (tile_h + hdr_h), 6 * tile_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Exp 1 Smoke (16 real 4-view samples): [head] [cam1 orig -> aug] [cam2 orig -> aug] [4th ROI]",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    stats = {"harvest_right_full": 0, "harvest_right_partial": 0, "harvest_right_clean": 0, "harvest_left_aug": 0}
    for row_idx, (tag, ds_root, ep_idx, frame_idx, named, prompt) in enumerate(specs):
        imgs = _load_real_quad(ds_root, ep_idx, frame_idx, named_cams=named)
        sample = {
            "prompt": prompt,
            "image": imgs,
            "image_mask": dict.fromkeys(imgs, np.True_),
        }
        roi_red = tomato_red_ratio(imgs["interaction_0_rgb"]) * 100.0
        left_red = tomato_red_ratio(imgs["left_wrist_0_rgb"]) * 100.0
        out = aug(sample)

        # Hard invariant assertions
        assert bool(out["image_mask"]["right_wrist_0_rgb"]) is True, "right_wrist mask must stay True!"
        assert np.array_equal(out["image"]["base_0_rgb"], imgs["base_0_rgb"]), "head must stay untouched!"
        assert np.array_equal(out["image"]["interaction_0_rgb"], imgs["interaction_0_rgb"]), "4th ROI must stay untouched!"

        r_changed_frac = float(np.any(out["image"]["right_wrist_0_rgb"] != imgs["right_wrist_0_rgb"], axis=-1).mean())
        l_changed_frac = float(np.any(out["image"]["left_wrist_0_rgb"] != imgs["left_wrist_0_rgb"], axis=-1).mean())

        if tag in ("PICKUP", "RETURN"):
            assert r_changed_frac == 0.0, f"Non-harvest stage {tag} right wrist was modified!"
            assert l_changed_frac == 0.0, f"Non-harvest stage {tag} left wrist was modified!"
            r_status, l_status = "SKIP(stage)", "SKIP(stage)"
        elif tag == "EMPTY_STEM":
            assert roi_red < 0.20, f"Expected empty stem <0.20%, got {roi_red:.2f}%"
            assert r_changed_frac == 0.0, "Empty stem frame should NOT occlude right wrist!"
            r_status = "SKIP(gate<0.2%)"
            l_status = "AUG" if l_changed_frac > 0 else "CLEAN"
        else:
            if r_changed_frac > 0.85:
                r_status = "FULL_OCC"
                stats["harvest_right_full"] += 1
            elif r_changed_frac > 0.0:
                r_status = f"PART({r_changed_frac*100:.0f}%)"
                stats["harvest_right_partial"] += 1
            else:
                r_status = "CLEAN"
                stats["harvest_right_clean"] += 1
            if l_changed_frac > 0.0:
                l_status = "BLUR" if l_changed_frac > 0.5 else f"CUT({l_changed_frac*100:.0f}%)"
                stats["harvest_left_aug"] += 1
            else:
                l_status = "CLEAN"

        y0 = top_h + row_idx * (tile_h + hdr_h)
        hdr_txt = (
            f"#{row_idx:02d} [{tag}] ep{ep_idx} f{frame_idx} | 4th_red={roi_red:.2f}% cam2_red={left_red:.2f}% | "
            f"R={r_status} (mask=True) | L={l_status}"
        )
        cv2.putText(canvas, hdr_txt, (8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 120), 1, cv2.LINE_AA)

        r_col = (255, 110, 110) if r_changed_frac > 0 else (120, 255, 120)
        l_col = (255, 200, 90) if l_changed_frac > 0 else (120, 255, 120)
        tiles = [
            _build_panel_tile(out["image"]["base_0_rgb"], "head (untouched)", (180, 220, 255)),
            _build_panel_tile(imgs["right_wrist_0_rgb"], "cam1(R) orig", (200, 200, 200)),
            _build_panel_tile(out["image"]["right_wrist_0_rgb"], f"cam1(R) {r_status}", r_col),
            _build_panel_tile(imgs["left_wrist_0_rgb"], f"cam2(L) orig ({left_red:.2f}%)", (200, 200, 200)),
            _build_panel_tile(out["image"]["left_wrist_0_rgb"], f"cam2(L) {l_status}", l_col),
            _build_panel_tile(out["image"]["interaction_0_rgb"], f"4th_ROI ({roi_red:.2f}%)", (120, 255, 180)),
        ]
        for c, tile in enumerate(tiles):
            canvas[y0 + hdr_h : y0 + hdr_h + tile_h, c * tile_w : (c + 1) * tile_w] = tile

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    print(f"SMOKE PASSED! Saved 16-row comparison sheet to {args.output}")
    print("Harvest 12-sample summary:", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
