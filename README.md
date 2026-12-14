# Iris Classifier MLOps Project

A modular, YAML-configured Iris classification pipeline refactored from `iris-model.ipynb` using `scikit-learn` and `params.yml`.

## Project Structure

```text
.
├── iris-model.ipynb          # Original exploration notebook
├── params.yml                # Central configuration and hyperparameters
├── requirements.txt          # Python dependencies
├── run_pipeline.py           # End-to-end pipeline entry point
├── data/
│   ├── raw/
│   │   └── iris.json         # Iris dataset (150 rows, 4 features + species)
│   └── processed/            # Generated train.csv and test.csv splits
├── src/
│   ├── __init__.py
│   ├── config.py             # YAML configuration loader and path helper
│   ├── data_loader.py        # Data validation and train/test splitting
│   ├── train.py              # Model training and artifact saving
│   ├── evaluate.py           # Test-set evaluation and metrics reporting
│   └── predict.py            # CLI and programmatic inference helper
├── models/                   # Generated model (.joblib) and metadata (.json)
├── reports/                  # Generated evaluation metrics (.json)
└── tests/
    └── test_pipeline.py      # Automated pipeline tests
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Run the full pipeline (data split -> training -> evaluation):

```powershell
python run_pipeline.py
```

Or run individual stages:

```powershell
python -m src.data_loader --params params.yml
python -m src.train --params params.yml
python -m src.evaluate --params params.yml
python -m src.predict --sepal-length 5.1 --sepal-width 3.5 --petal-length 1.4 --petal-width 0.2
```

Run tests:

```powershell
pytest
```

## Configuration (`params.yml`)

Edit `params.yml` to adjust `test_size`, `random_state`, `use_scaler`, or switch `model.type` between `logistic_regression` and `random_forest` along with their hyperparameters.
