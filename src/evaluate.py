"""Model evaluation on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import load_params, resolve_path


def evaluate_model(params_path: str | Path = "params.yml") -> dict[str, Any]:
    """Evaluate the saved model against the test split and persist metrics."""
    params = load_params(params_path)
    data_cfg = params["data"]
    model_cfg = params["model"]
    eval_cfg = params["evaluation"]

    test_path = resolve_path(data_cfg["test_path"])
    model_path = resolve_path(model_cfg["model_path"])
    metrics_path = resolve_path(eval_cfg["metrics_path"])

    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found at {test_path}. Run data_loader first.")
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train first.")

    test_df = pd.read_csv(test_path)
    feature_columns = list(data_cfg["feature_columns"])
    target_column = str(data_cfg["target_column"])

    x_test = test_df[feature_columns]
    y_test = test_df[target_column]

    model = joblib.load(model_path)
    y_pred = model.predict(x_test)

    metrics: dict[str, Any] = {
        "model_type": model_cfg["type"],
        "test_samples": int(len(test_df)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "labels": [str(label) for label in model.classes_],
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=model.classes_).tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        ),
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(
        f"Evaluation complete ({metrics['model_type']}): "
        f"accuracy={metrics['accuracy']:.4f}, f1_macro={metrics['f1_macro']:.4f} "
        f"-> saved to {metrics_path}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained Iris model.")
    parser.add_argument("--params", default="params.yml", help="Path to params.yml")
    args = parser.parse_args()
    evaluate_model(args.params)


if __name__ == "__main__":
    main()
