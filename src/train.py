"""Model training and artifact persistence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_params, resolve_path

MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def build_pipeline(model_cfg: dict[str, Any], random_state: int) -> Pipeline:
    """Construct a scikit-learn Pipeline from model configuration."""
    model_type = str(model_cfg["type"])
    if model_type not in MODEL_REGISTRY:
        supported = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unsupported model type '{model_type}'. Choose from: {supported}")

    estimator_cls = MODEL_REGISTRY[model_type]
    estimator_params = dict(model_cfg.get("params", {}).get(model_type, {}))
    estimator_params.setdefault("random_state", random_state)

    steps: list[tuple[str, Any]] = []
    if model_cfg.get("use_scaler", True):
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator_cls(**estimator_params)))

    return Pipeline(steps)


def train_model(params_path: str | Path = "params.yml") -> tuple[Path, Path]:
    """Train the configured model on the training split and save artifacts."""
    params = load_params(params_path)
    data_cfg = params["data"]
    model_cfg = params["model"]
    random_state = int(params["project"]["random_state"])

    train_path = resolve_path(data_cfg["train_path"])
    if not train_path.exists():
        raise FileNotFoundError(f"Training split not found at {train_path}. Run data_loader first.")

    train_df = pd.read_csv(train_path)
    feature_columns = list(data_cfg["feature_columns"])
    target_column = str(data_cfg["target_column"])

    x_train = train_df[feature_columns]
    y_train = train_df[target_column]

    pipeline = build_pipeline(model_cfg, random_state)
    pipeline.fit(x_train, y_train)

    model_path = resolve_path(model_cfg["model_path"])
    metadata_path = resolve_path(model_cfg["metadata_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_path)

    metadata = {
        "project": params["project"]["name"],
        "model_type": model_cfg["type"],
        "use_scaler": bool(model_cfg.get("use_scaler", True)),
        "feature_columns": feature_columns,
        "target_column": target_column,
        "classes": [str(label) for label in pipeline.classes_],
        "train_samples": int(len(train_df)),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Trained {model_cfg['type']} model saved to {model_path}")
    return model_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Iris classification model.")
    parser.add_argument("--params", default="params.yml", help="Path to params.yml")
    args = parser.parse_args()
    train_model(args.params)


if __name__ == "__main__":
    main()
