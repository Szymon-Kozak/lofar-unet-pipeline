"""Spectrogram preprocessing shared by training, validation and inference."""

from __future__ import annotations

import numpy as np


def preprocess_np(arr: np.ndarray) -> np.ndarray:
    """Normalise a (time, freq) slice.

    Subtracts the per-timestep median (removes time-varying broadband power /
    bandpass ripple) then scales by the global standard deviation. Constant
    inputs map to all-zeros.
    """
    arr = arr.astype(np.float32)
    arr = arr - np.median(arr, axis=1, keepdims=True)
    return arr / (arr.std() + 1e-6)
