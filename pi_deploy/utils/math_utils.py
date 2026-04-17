"""
Lightweight math helpers for hand-landmark geometry.
All functions work with plain lists, tuples, or numpy arrays.
"""
from __future__ import annotations

from typing import Sequence, Union

import numpy as np

LandmarksLike = Union[np.ndarray, Sequence[Sequence[float]]]


def as_xyz(landmarks: LandmarksLike) -> np.ndarray:
    """
    Normalise landmarks to a (21, 3) float64 array.

    Accepts:
      - (21, 3) array/list  → returned as-is (with z)
      - (21, 2) array/list  → z column padded with 0
      - flat (63,) array    → reshaped to (21, 3)
      - flat (42,) array    → reshaped to (21, 2), z padded with 0
    """
    arr = np.asarray(landmarks, dtype=np.float64)

    if arr.ndim == 1:
        if arr.size == 63:
            arr = arr.reshape(21, 3)
        elif arr.size == 42:
            arr = arr.reshape(21, 2)
        else:
            raise ValueError(f"Unexpected flat landmark size: {arr.size}")

    if arr.ndim != 2 or arr.shape[0] != 21:
        raise ValueError(f"Expected (21, 2) or (21, 3) landmarks, got {arr.shape}")

    if arr.shape[1] == 2:
        # Pad z = 0
        arr = np.concatenate([arr, np.zeros((21, 1), dtype=np.float64)], axis=1)
    elif arr.shape[1] != 3:
        raise ValueError(f"Landmark columns must be 2 or 3, got {arr.shape[1]}")

    return arr  # (21, 3)


def normalize_vec(v: np.ndarray) -> np.ndarray:
    """Return a unit vector; returns zero-vector on degenerate input."""
    norm = np.linalg.norm(v)
    if norm < 1e-9:
        return np.zeros_like(v)
    return v / norm


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3-D cross product of two (3,) vectors."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return np.cross(a, b)
