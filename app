#!/usr/bin/env python3
"""Run inference for HH salary prediction.

Required interface:
    python app path/to/x_data.npy

The command saves predictions to a JSON file and also prints them as a Python list
of floats (rubles) to stdout.

Notes:
- Requires a trained model in `resources/salary_model.joblib`.
- Train first:
    python train.py --x path/to/x_train.npy --y path/to/y_train.npy
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from src.io_utils import ensure_2d_float, load_npy
from src.json_utils import save_predictions_json, to_float_list
from src.logging_utils import setup_logging
from src.modeling import load_model

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Predict HH salaries from x_data.npy.")
    parser.add_argument("x_path", help="Path to x_data.npy (2D features).")
    parser.add_argument(
        "--output",
        default="predictions.json",
        help="Path to output JSON file (default: predictions.json).",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging.")
    return parser.parse_args()


def main() -> int:
    """Entrypoint."""
    args = parse_args()
    setup_logging(args.verbose)

    X = ensure_2d_float(load_npy(Path(args.x_path)).data)
    model = load_model()

    preds = model.predict(X)
    preds = np.clip(preds, a_min=0.0, a_max=None).astype(float)

    out = to_float_list(preds.tolist())
    out_path = save_predictions_json(out, args.output)

    logger.info("Saved predictions to %s", out_path)
    logger.info("Predicted %d salaries.", len(out))

    # Also print for interactive usage / graders that read stdout.
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
