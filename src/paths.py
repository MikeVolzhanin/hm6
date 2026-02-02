"""Path helpers for repository-relative files."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the repository root directory.

    The root is defined as the directory one level above this `src/` package.
    """
    return Path(__file__).resolve().parents[1]


def resources_dir() -> Path:
    """Return the `resources/` directory path."""
    return project_root() / "resources"


def model_path() -> Path:
    """Return the default model artifact path."""
    return resources_dir() / "salary_model.joblib"
