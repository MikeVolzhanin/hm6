"""I/O and validation helpers for NumPy arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class NpyArray:
    """A loaded `.npy` array along with its source path."""

    data: NDArray[np.generic]
    path: Path


def load_npy(path: Path | str) -> NpyArray:
    """Load a `.npy` file with strict safety settings.

    Args:
        path: Path to a `.npy` file.

    Returns:
        NpyArray: Loaded array and resolved path.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not `.npy`.
        TypeError: If loaded object is not an `np.ndarray`.
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() != ".npy":
        raise ValueError(f"Expected a .npy file, got: {p.name}")

    arr = np.load(p, allow_pickle=False)
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Loaded object is not a numpy ndarray: {type(arr)}")
    return NpyArray(data=arr, path=p)


def ensure_2d_float(X: NDArray[np.generic]) -> NDArray[np.float64]:
    """Ensure a feature matrix is 2D and numeric.

    Args:
        X: Input array.

    Returns:
        2D float array with shape (n_samples, n_features).

    Raises:
        ValueError: If the array is not 1D/2D after reshape, or cannot be cast.
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape={X.shape}")
    return X.astype(np.float64, copy=False)


def ensure_1d_float(y: NDArray[np.generic]) -> NDArray[np.float64]:
    """Ensure a target vector is 1D and numeric.

    Args:
        y: Input array.

    Returns:
        1D float array with shape (n_samples,).

    Raises:
        ValueError: If the array cannot be coerced to 1D float.
    """
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1:
        raise ValueError(f"Expected 1D target vector, got shape={y.shape}")
    return y.astype(np.float64, copy=False)
