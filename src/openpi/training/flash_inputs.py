"""Explicit current-frame camera and prompt choices for the native FLASH loader."""

from dataclasses import dataclass

import numpy as np

from openpi.training.config import DataConfig

CAMERAS = {
    "base_0_rgb": "observation.images.cam0",
    "left_wrist_0_rgb": "observation.images.cam2",
    "right_wrist_0_rgb": "observation.images.cam1",
    "interaction_0_rgb": "observation.images.interaction",
}


@dataclass(frozen=True)
class FlashInputView(DataConfig):
    prompt_mode: str = "stage"
    global_prompt: str = ""


def input_values(config):
    view = config.data.base_config
    return {
        "prompt_mode": getattr(view, "prompt_mode", "stage"),
        "global_prompt": getattr(view, "global_prompt", config.policy_metadata["prompt_example"]),
        "video_views": len(config.model.image_keys),
    }


def input_contract(config):
    values = input_values(config)
    if values["prompt_mode"] not in ("stage", "global"):
        raise ValueError("FLASH prompt_mode must be stage or global")
    if type(values["video_views"]) is not int or values["video_views"] not in (3, 4):
        raise ValueError("FLASH requires three or four current RGB views")
    keys = tuple(CAMERAS)[: values["video_views"]]
    if tuple(config.model.image_keys) != keys:
        raise ValueError("FLASH camera order differs from the Sharpa input contract")
    prompt = values["global_prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or not prompt.isascii():
        raise ValueError("FLASH requires a nonempty English global prompt")
    if values["prompt_mode"] == "stage":
        values["stage_window"] = "hold_last_absolute_action_v1"
    return {**values, "image_keys": list(keys)}


def stage_ends(record, tasks):
    """Exclusive ends. Missing prompt_segments means global, empty means task fallback."""
    if "prompt_segments" not in record:
        return None
    if segments := record["prompt_segments"]:
        return np.asarray([end for end, _ in segments])
    if len(tasks) != record["rows"]:
        raise ValueError("Missing FLASH task indices")
    return np.r_[np.flatnonzero(tasks[1:] != tasks[:-1]) + 1, len(tasks)]


def action_indices(ticks, ends, *, flash):
    """Bound future absolute targets, including FLASH endpoint labels, before Delta."""
    offsets = np.arange(-2, 52) if flash else np.arange(50)
    indices = ticks[..., None] + offsets
    if ends is None:
        return indices
    stop = ends[np.searchsorted(ends, ticks, side="right")]
    return np.minimum(indices, stop[..., None] - 1)


def stage_prompt(root, episode, rows):
    """Read and validate one annotation once during inventory, never per window."""
    import hashlib
    import json
    from pathlib import Path

    directory = Path(root) / "annotations/subtasks/coarse"
    if not directory.is_dir():
        directory = Path(root) / "annotations"
    path = directory / f"episode_{episode:06d}.json"
    if not path.is_file():
        return {"prompt_segments": [], "annotation_sha256": None}
    content = path.read_bytes()
    segments = json.loads(content)["segments"]
    end = 0
    result = []
    for segment in segments:
        start, stop, text = segment["start_frame"], segment["end_frame"], segment["text"].strip()
        if (
            type(start) is not int
            or type(stop) is not int
            or start != end
            or stop <= start
            or not text
            or not text.isascii()
        ):
            raise ValueError(f"Invalid FLASH stage annotation: {path}")
        result.append([stop, text])
        end = stop
    if end != rows:
        raise ValueError(f"FLASH annotation length differs from episode: {path}")
    return {"prompt_segments": result, "annotation_sha256": hashlib.sha256(content).hexdigest()}
