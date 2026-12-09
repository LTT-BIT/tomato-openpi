"""Freeze verified demo/BC pools and write an ignored personal UI configuration. No training."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile

from openpi.training import config as cfg
from openpi.training.dagger_bc import VERSION
from openpi.training.dagger_bc import BcDataset
from openpi.training.dagger_bc import BcView
from openpi.training.dagger_bc import digest
from openpi.training.dagger_bc import expand_bc_roots
from openpi.training.dagger_bc import inventory
from scripts.training_ui_config import identifier
from training_configs import common


def publish_new_text(path, text):
    """Publish a complete immutable file, including when a UI preparation is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Exclusive publication; never overwrite an existing experiment.
    finally:
        Path(temporary).unlink(missing_ok=True)


def prepare(
    *,
    demo,
    bc,
    output,
    owner,
    experiment,
    video_views=4,
    demo_weight=7.0,
    bc_weight=3.0,
    expected_demo_episodes=209,
    batch_size=256,
    steps=20000,
    horizon=50,
):
    identifier(owner, "负责人")
    identifier(experiment, "实验名称")
    if (
        video_views not in (3, 4)
        or min(demo_weight, bc_weight) <= 0
        or expected_demo_episodes <= 0
        or any(type(value) is not int or value <= 0 for value in (batch_size, steps, horizon))
    ):
        raise ValueError("Invalid views, mixture weights or demonstration count")
    bc = expand_bc_roots(bc)
    specs = tuple(
        cfg.LeRobotDatasetSpec(
            repo_id=f"sharpa_bc/source_{i}", root=str(Path(root).expanduser().resolve(strict=True)), weight=1.0
        )
        for i, root in enumerate([*demo, *bc])
    )
    view = BcView(
        prompt_from_task=True, source_roles=tuple(["demo"] * len(demo) + ["bc"] * len(bc)), video_views=video_views
    )
    source = BcDataset(replace(view, lerobot_datasets=specs), horizon, verify=True)
    if sum(row["episodes"] for row in source.report if row["role"] == "demo") != expected_demo_episodes:
        raise ValueError("Demonstration pool does not match the explicitly expected episode count")
    groups = []
    for role, weight in (("demo", demo_weight), ("bc", bc_weight)):
        ids = sorted(
            {
                item["mapping"][row["episode_index"]]
                for item, r in zip(source.layout, view.source_roles, strict=True)
                if r == role
                for row in item["episodes"]
            }
        )
        groups.append({"name": role, "episodes": ids, "weight": weight, "loss_weight": 1.0})
    # Validate coverage after excluding all-invalid starts; empty episodes cannot be silently sampled.
    from openpi.training.sampling import SamplingGroup
    from openpi.training.sampling import group_partitions

    group_partitions(
        source.frame_ids[:, 0], tuple(SamplingGroup(g["name"], tuple(g["episodes"]), g["weight"]) for g in groups)
    )
    output = Path(output).expanduser().resolve()
    if any(output.is_relative_to(Path(spec.root)) for spec in specs):
        raise ValueError("Keep mixture manifests outside read-only source datasets")
    personal = common.repository_root() / f"training_configs/experiments/tomato_sharpa/template/{owner}/{experiment}.py"
    if output.exists() or personal.exists():
        raise FileExistsError("Choose new manifest and experiment paths; existing experiments are immutable")
    record = {
        "schema": VERSION,
        "ready": True,
        "version": experiment,
        "repo_id": f"fr3_sharpa/{experiment}",
        "experiment": experiment,
        "asset_id": f"{experiment}_bc_delta_30hz",
        "expected_demo_episodes": expected_demo_episodes,
        "video_views": video_views,
        "horizon": horizon,
        "action_hz": 30,
        "batch_size": batch_size,
        "num_train_steps": steps,
        "groups": groups,
        "prompt_example": source.vectors(0)["prompt"],
        "source_summary": source.report,
        "sources": [
            {"root": spec.root, "repo_id": spec.repo_id, "role": role, "files": inventory(Path(spec.root), videos=True)}
            for spec, role in zip(specs, view.source_roles, strict=True)
        ],
    }
    publish_new_text(output, json.dumps(record, indent=2))
    publish_new_text(
        personal,
        "from training_configs.experiments.tomato_sharpa.subtasks.sharpa_dagger_bc import build_config as build_bc\n\ndef build_config():\n    return build_bc("
        + repr(str(output))
        + ", expected_sha256="
        + repr(digest(output))
        + ")\n",
    )
    return {"manifest": str(output), "personal_config": str(personal), "training_started": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="append", required=True)
    parser.add_argument("--bc", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--video-views", type=int, choices=(3, 4), default=4)
    parser.add_argument("--demo-weight", type=float, default=7.0)
    parser.add_argument("--bc-weight", type=float, default=3.0)
    parser.add_argument("--expected-demo-episodes", type=int, default=209)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20000)
    print(json.dumps(prepare(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
