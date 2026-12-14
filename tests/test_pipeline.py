"""Tests for the Iris classification MLOps pipeline."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from src.config import PROJECT_ROOT, load_params
from src.data_loader import prepare_splits
from src.evaluate import evaluate_model
from src.predict import predict_samples
from src.train import build_pipeline, train_model


def _write_temp_params(tmp_path: Path, model_type: str = "logistic_regression") -> Path:
    params = copy.deepcopy(load_params("params.yml"))
    params["data"]["raw_path"] = str(PROJECT_ROOT / "data" / "raw" / "iris.json")
    params["data"]["processed_dir"] = str(tmp_path / "processed")
    params["data"]["train_path"] = str(tmp_path / "processed" / "train.csv")
    params["data"]["test_path"] = str(tmp_path / "processed" / "test.csv")
    params["model"]["type"] = model_type
    params["model"]["model_dir"] = str(tmp_path / "models")
    params["model"]["model_path"] = str(tmp_path / "models" / "iris_model.joblib")
    params["model"]["metadata_path"] = str(tmp_path / "models" / "model_metadata.json")
    params["evaluation"]["reports_dir"] = str(tmp_path / "reports")
    params["evaluation"]["metrics_path"] = str(tmp_path / "reports" / "metrics.json")

    temp_params_path = tmp_path / "params.yml"
    with temp_params_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(params, handle)
    return temp_params_path


def test_load_params_has_required_sections() -> None:
    params = load_params("params.yml")
    assert params["project"]["name"] == "iris-classifier"
    assert params["data"]["target_column"] == "species"
    assert len(params["data"]["feature_columns"]) == 4


@pytest.mark.parametrize("model_type", ["logistic_regression", "random_forest"])
def test_end_to_end_pipeline(tmp_path: Path, model_type: str) -> None:
    params_path = _write_temp_params(tmp_path, model_type=model_type)

    train_path, test_path = prepare_splits(params_path)
    assert train_path.exists()
    assert test_path.exists()

    model_path, metadata_path = train_model(params_path)
    assert model_path.exists()
    assert metadata_path.exists()

    metrics = evaluate_model(params_path)
    assert metrics["model_type"] == model_type
    assert metrics["test_samples"] == 23
    assert metrics["accuracy"] >= 0.85

    predictions = predict_samples(
        [
            {"sepalLength": 5.1, "sepalWidth": 3.5, "petalLength": 1.4, "petalWidth": 0.2},
            {"sepalLength": 6.7, "sepalWidth": 3.0, "petalLength": 5.2, "petalWidth": 2.3},
        ],
        params_path=params_path,
    )
    assert len(predictions) == 2
    assert predictions[0]["prediction"] == "setosa"
    assert predictions[1]["prediction"] == "virginica"
    assert sum(predictions[0]["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_build_pipeline_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unsupported model type"):
        build_pipeline({"type": "unknown_model"}, random_state=42)
