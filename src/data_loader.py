"""Data loading, validation, and train/test splitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_params, resolve_path


def load_raw_data(
    raw_path: Path,
    feature_columns: list[str],
    target_column: str,
) -> pd.DataFrame:
    """Load raw Iris JSON data and verify required columns exist."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    df = pd.read_json(raw_path)
    expected_columns = [*feature_columns, target_column]
    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    return df[expected_columns].dropna().reset_index(drop=True)


def prepare_splits(params_path: str | Path = "params.yml") -> tuple[Path, Path]:
    """Create stratified train and test CSV splits configured by params.yml."""
    params = load_params(params_path)
    data_cfg = params["data"]
    random_state = int(params["project"]["random_state"])

    raw_path = resolve_path(data_cfg["raw_path"])
    train_path = resolve_path(data_cfg["train_path"])
    test_path = resolve_path(data_cfg["test_path"])
    feature_columns = list(data_cfg["feature_columns"])
    target_column = str(data_cfg["target_column"])

    df = load_raw_data(raw_path, feature_columns, target_column)
    stratify_target = df[target_column] if data_cfg.get("stratify", True) else None

    train_df, test_df = train_test_split(
        df,
        test_size=float(data_cfg["test_size"]),
        random_state=random_state,
        stratify=stratify_target,
    )

    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Prepared splits: train={len(train_df)} rows ({train_path}), test={len(test_df)} rows ({test_path})")
    return train_path, test_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/test splits from raw Iris dataset.")
    parser.add_argument("--params", default="params.yml", help="Path to params.yml")
    args = parser.parse_args()
    prepare_splits(args.params)


if __name__ == "__main__":
    main()
