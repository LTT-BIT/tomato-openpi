"""Current RGB and prompt selection for independent LeRobot sources."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from openpi.training import config


@dataclass(frozen=True)
class CurrentRgbView(config.DataConfig):
    video_views: int = 4
    global_prompt: str | None = None
    prompt_mode: str = "stage"


@dataclass(frozen=True)
class LeRobotCurrentRgbThreeDataConfig(config.LeRobotFr3SharpaCropDataConfig):
    def create_vector_transforms(self, model_config):
        return config.LeRobotFr3SharpaMultimodalDataConfig.create_vector_transforms(self, model_config)


def fixed_global_prompt(data: config.DataConfigFactory) -> str | None:
    return getattr(data, "global_prompt", None) or getattr(data.base_config, "global_prompt", None)


def stage_annotations(root):
    root = Path(root)
    directory = root / "annotations/subtasks/coarse"
    if not directory.is_dir():
        directory = root / "annotations"
    return sorted(directory.glob("episode_*.json"))


STAGE_WINDOW = "hold_last_absolute_action_v1"


def read_segments(root):
    segments = {}
    for path in stage_annotations(root):
        episode = int(path.stem.removeprefix("episode_"))
        rows = json.loads(path.read_text()).get("segments", [])
        end = 0
        for row in rows:
            start, stop, text = row["start_frame"], row["end_frame"], row["text"]
            if start != end or type(stop) is not int or stop <= start or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid phase annotation in {path}")
            end = stop
        if rows:
            segments[episode] = (np.array([row["end_frame"] for row in rows]), [row["text"] for row in rows])
    return segments


def stage_ends(segments, episode, length, tasks):
    """Exclusive ends. Task IDs can recur in distinct runs within an episode."""
    if episode in segments:
        ends = segments[episode][0]
        if ends[-1] != length:
            raise ValueError(f"Phase annotation length differs from episode {episode}")
        return ends
    tasks = np.asarray(tasks).reshape(-1)
    if len(tasks) != length:
        raise ValueError(f"Missing task indices for episode {episode}")
    return np.r_[np.flatnonzero(tasks[1:] != tasks[:-1]) + 1, length]


def window_indices(rows, horizon, length, ends=None):
    stop = length if ends is None else ends[np.searchsorted(ends, rows, side="right"), None]
    return np.minimum(rows[:, None] + np.arange(horizon), stop - 1)


class StagePromptDataset:
    """Select one prompt and hold its final absolute action before Delta conversion."""

    def __init__(self, dataset, *, stage=True):
        self.dataset = dataset
        self.segments = read_segments(dataset.root) if stage else {}
        self.ends = {}
        if stage:
            records = dataset.meta.episodes
            if not self.segments.keys() <= records.keys():
                raise ValueError("Phase annotation refers to an unknown episode")
            tasks_by_episode = {}
            if records.keys() - self.segments.keys():
                ids = dataset.hf_dataset.select_columns(["episode_index", "task_index"]).with_format("numpy")[:]
                episodes = np.asarray(ids["episode_index"]).reshape(-1)
                breaks = np.flatnonzero(episodes[1:] != episodes[:-1]) + 1
                for rows in np.split(np.arange(len(episodes)), breaks):
                    episode = int(episodes[rows[0]])
                    if episode in tasks_by_episode or len(rows) != records[episode]["length"]:
                        raise ValueError("Stage prompts require contiguous complete episodes")
                    tasks_by_episode[episode] = ids["task_index"][rows[0] : rows[-1] + 1]
            for episode, row in records.items():
                self.ends[episode] = stage_ends(self.segments, episode, row["length"], tasks_by_episode.get(episode))

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        episode = int(sample["episode_index"])
        if episode in self.ends:
            frame = int(sample["frame_index"])
            ends = self.ends[episode]
            phase = int(np.searchsorted(ends, frame, side="right"))
            remaining = int(ends[phase]) - frame
            actions = sample["action"]
            if remaining < len(actions):
                sample = {**sample, "action": actions[np.minimum(np.arange(len(actions)), remaining - 1)]}
        if episode in self.segments:
            prompt = self.segments[episode][1][phase]
        else:
            prompt = self.meta.tasks[int(sample["task_index"])]
        return {
            "observation.interaction_available": np.True_,
            **sample,
            "prompt": prompt,
        }
