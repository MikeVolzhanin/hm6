"""Model training/loading utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from joblib import dump, load
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .paths import model_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainReport:
    """Training report on a hold-out validation split."""

    n_samples: int
    n_features: int
    mae: float
    rmse: float


def build_model(*, random_state: int = 42) -> Pipeline:
    """Build a strong baseline regression model.

    This pipeline is intentionally simple and robust:
    - Standardizes features
    - Ridge regression for stability and generalization

    Args:
        random_state: Random seed for deterministic training when supported.

    Returns:
        A scikit-learn Pipeline instance (unfitted).
    """
    return Pipeline(
    steps=[
        # Fill missing values produced by your feature pipeline.
        # Constant 0.0 is a safe default for one-hot / numeric engineered features.
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)),
        # `with_mean=False` keeps compatibility with sparse-like matrices.
        ("scaler", StandardScaler(with_mean=False)),
        ("regressor", Ridge(alpha=10.0, random_state=random_state)),
    ]
)
def train_and_evaluate(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, TrainReport]:
    """Train a model and evaluate it on a validation split.

    Args:
        X: Feature matrix (n_samples, n_features).
        y: Target vector (n_samples,).
        test_size: Proportion of data used for validation.
        random_state: Random seed.

    Returns:
        A fitted model and a TrainReport.

    Raises:
        ValueError: If X and y have inconsistent lengths.
    """
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            "X and y must have the same number of rows. "
            f"Got {X.shape[0]} vs {y.shape[0]}."
        )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = build_model(random_state=random_state)
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    preds = np.clip(preds, a_min=0.0, a_max=None)

    mae = float(mean_absolute_error(y_val, preds))
    mse = float(mean_squared_error(y_val, preds))
    rmse = float(np.sqrt(mse))

    report = TrainReport(
        n_samples=int(X.shape[0]),
        n_features=int(X.shape[1]),
        mae=mae,
        rmse=rmse,
    )
    logger.info("Validation MAE=%.2f руб | RMSE=%.2f руб", report.mae, report.rmse)
    return model, report


def save_model(model: Pipeline, *, path=None) -> Path:
    """Persist a trained model to disk.

    Args:
        model: Fitted scikit-learn pipeline.
        path: Optional destination path. Defaults to `resources/salary_model.joblib`.

    Returns:
        Path to the saved artifact.
    """
    p = model_path() if path is None else path
    p.parent.mkdir(parents=True, exist_ok=True)
    dump(model, p)
    return p


def load_model(*, path=None) -> Pipeline:
    """Load a persisted model from disk.

    Args:
        path: Optional path to model artifact. Defaults to `resources/salary_model.joblib`.

    Returns:
        Loaded scikit-learn pipeline.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    p = model_path() if path is None else path
    if not p.exists():
        raise FileNotFoundError(
            f"Model file not found: {p}. Train a model first: "
            "python train.py --x path/to/x_train.npy --y path/to/y_train.npy"
        )
    return load(p)
