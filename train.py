#!/usr/bin/env python3
"""Train salary regression model from `.npy` feature/target arrays.

Example:
    python train.py --x path/to/x_train.npy --y path/to/y_train.npy

The trained model is saved to:
    resources/salary_model.joblib
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.io_utils import ensure_1d_float, ensure_2d_float, load_npy
from src.logging_utils import setup_logging
from src.modeling import save_model, train_and_evaluate

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train HH salary regression model.")
    parser.add_argument("--x", required=True, help="Path to x_train.npy (2D features).")
    parser.add_argument("--y", required=True, help="Path to y_train.npy (1D target).")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split size (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging.")
    return parser.parse_args()


def main() -> int:
    """Entrypoint."""
    args = parse_args()
    setup_logging(args.verbose)

    X = ensure_2d_float(load_npy(Path(args.x)).data)
    y = ensure_1d_float(load_npy(Path(args.y)).data)

    model, report = train_and_evaluate(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    path = save_model(model)
    logger.info("Saved model to %s", path)
    logger.info(
        "Samples=%d | Features=%d | MAE=%.2f | RMSE=%.2f",
        report.n_samples,
        report.n_features,
        report.mae,
        report.rmse,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
