"""Inference utility for making predictions with the trained Iris model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import load_params, resolve_path


def predict_samples(
    samples: list[dict[str, float]] | pd.DataFrame,
    params_path: str | Path = "params.yml",
) -> list[dict[str, Any]]:
    """Predict Iris species and class probabilities for one or more samples."""
    params = load_params(params_path)
    data_cfg = params["data"]
    model_cfg = params["model"]

    model_path = resolve_path(model_cfg["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train first.")

    feature_columns = list(data_cfg["feature_columns"])
    df = samples.copy() if isinstance(samples, pd.DataFrame) else pd.DataFrame(samples)

    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Input samples missing required features: {', '.join(missing)}")

    model = joblib.load(model_path)
    features = df[feature_columns]
    predictions = model.predict(features)
    probabilities = model.predict_proba(features) if hasattr(model, "predict_proba") else None
    classes = [str(label) for label in model.classes_]

    results: list[dict[str, Any]] = []
    for idx, pred in enumerate(predictions):
        entry: dict[str, Any] = {"prediction": str(pred)}
        if probabilities is not None:
            entry["probabilities"] = {
                cls: round(float(prob), 4) for cls, prob in zip(classes, probabilities[idx])
            }
        results.append(entry)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference using the trained Iris model.")
    parser.add_argument("--params", default="params.yml", help="Path to params.yml")
    parser.add_argument("--sepal-length", type=float, default=5.1)
    parser.add_argument("--sepal-width", type=float, default=3.5)
    parser.add_argument("--petal-length", type=float, default=1.4)
    parser.add_argument("--petal-width", type=float, default=0.2)
    args = parser.parse_args()

    sample = [
        {
            "sepalLength": args.sepal_length,
            "sepalWidth": args.sepal_width,
            "petalLength": args.petal_length,
            "petalWidth": args.petal_width,
        }
    ]
    results = predict_samples(sample, params_path=args.params)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
