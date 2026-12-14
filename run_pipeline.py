"""End-to-end training and evaluation pipeline entry point."""

from __future__ import annotations

import argparse

from src.data_loader import prepare_splits
from src.evaluate import evaluate_model
from src.train import train_model


def run_pipeline(params_path: str = "params.yml") -> None:
    """Execute data preparation, model training, and evaluation sequentially."""
    prepare_splits(params_path)
    train_model(params_path)
    evaluate_model(params_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full Iris ML pipeline.")
    parser.add_argument("--params", default="params.yml", help="Path to params.yml")
    args = parser.parse_args()
    run_pipeline(args.params)


if __name__ == "__main__":
    main()
