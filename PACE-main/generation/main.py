"""Command-line entry point: ``python -m generation.main --dataset=... [--key=value ...]``."""

import argparse

from generation.engine import registry
from generation.engine.config import parse_cli_overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PACE.")
    parser.add_argument("--model", default="PACE", help="Model name")
    parser.add_argument("--dataset", default="AmazonBeauty", help="AmazonReviews2014 / AmazonBeauty / Yelp")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint to load before training/evaluation")
    parser.add_argument("--config_file", default=None, help="Extra YAML merged after the built-in configs")
    args, extra = parser.parse_known_args()

    pipeline_cls = registry.model_components(args.model)["pipeline"]
    pipeline = pipeline_cls(
        model_name=args.model,
        dataset_name=args.dataset,
        checkpoint_path=args.checkpoint,
        config_file=args.config_file,
        config_dict=parse_cli_overrides(extra),
    )
    pipeline.run()


if __name__ == "__main__":
    main()
