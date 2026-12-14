"""Configuration loading and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_SECTIONS = ("project", "data", "model", "evaluation")


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not absolute."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_params(params_path: str | Path = "params.yml") -> dict[str, Any]:
    """Load and validate pipeline parameters from a YAML file."""
    resolved = resolve_path(params_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Parameters file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)

    if not isinstance(params, dict):
        raise ValueError(f"Expected mapping in {resolved}, got {type(params).__name__}")

    missing = [section for section in REQUIRED_SECTIONS if section not in params]
    if missing:
        raise ValueError(f"Missing required sections in {resolved}: {', '.join(missing)}")

    return params
