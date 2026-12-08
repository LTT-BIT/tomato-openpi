"""Explicit RECAP stages; no command launches another stage automatically.

python -m scripts.recap audit --v1 /path/to/local01/v1-20261208
python -m scripts.recap prepare --v1 /path/to/v1 --output .cache/recap/feedback-v1
"""

import argparse
import json
from pathlib import Path

from openpi.training.recap import RewardConfig
from openpi.training.recap import export_advantage
from openpi.training.recap import prepare_feedback
from openpi.training.recap import prepare_targets
from openpi.training.recap import read_feedback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["audit", "prepare", "targets", "train-quality", "train-value", "score", "advantage"]
    )
    parser.add_argument("--v1")
    parser.add_argument("--features")
    parser.add_argument("--feedback")
    parser.add_argument("--targets")
    parser.add_argument("--predictions")
    parser.add_argument("--checkpoint")
    parser.add_argument("--initialize-head")
    parser.add_argument("--recipe")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output")
    args = parser.parse_args()
    requirements = {
        "audit": ["v1"],
        "prepare": ["v1", "output"],
        "targets": ["v1", "feedback", "output", "recipe"],
        "train-quality": ["features", "feedback", "output"],
        "train-value": ["features", "feedback", "targets", "output"],
        "score": ["features", "checkpoint", "output"],
        "advantage": ["targets", "predictions", "output"],
    }
    for key in requirements[args.command]:
        if not getattr(args, key):
            parser.error(f"{args.command} requires --{key}")
    if args.command in ("train-quality", "train-value"):
        from openpi.training.recap_head import fit_head  # noqa: PLC0415 -- keep audit free of JAX

        report = fit_head(
            args.features,
            args.feedback,
            args.output,
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            target_root=args.targets if args.command == "train-value" else None,
            initialize_head=args.initialize_head,
        )
    elif args.command == "score":
        from openpi.training.recap_head import score_head  # noqa: PLC0415 -- optional training runtime

        report = score_head(args.features, args.checkpoint, args.output)
    elif args.command == "prepare":
        report = prepare_feedback(args.v1, args.output)
    elif args.command == "targets":
        recipe = json.loads(Path(args.recipe).read_text())
        if recipe.get("schema") != "recap-global-v1":
            parser.error("Expected recap-global-v1 reward recipe")
        report = prepare_targets(
            args.v1,
            args.feedback,
            args.output,
            config=RewardConfig(**recipe["reward"]),
            terminal_mode=recipe["terminal_mode"],
            gap_mode=recipe["gap_mode"],
        )
    elif args.command == "advantage":
        report = export_advantage(args.targets, args.predictions, args.output)
    else:
        _, report = read_feedback(args.v1)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
