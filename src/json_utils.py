"""JSON serialization utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True, slots=True)
class PredictionsPayload:
    """Serializable payload for model predictions."""

    predictions_rub: list[float]


def to_float_list(values: Iterable[float | int | np.floating | np.integer]) -> list[float]:
    """Convert numeric iterable to a list of Python floats."""
    return [float(v) for v in values]


def save_predictions_json(predictions: list[float], path: Path | str) -> Path:
    """Save predictions to a JSON file.

    Args:
        predictions: Predicted salaries in rubles.
        path: Destination path for JSON file.

    Returns:
        Path to the written JSON file.
    """
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    payload = PredictionsPayload(predictions_rub=predictions)
    with p.open("w", encoding="utf-8") as f:
        json.dump(asdict(payload), f, ensure_ascii=False, indent=2)

    return p
