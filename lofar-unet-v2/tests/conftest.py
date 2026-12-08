"""Shared fixtures: everything runs CPU-only on synthetic data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lofar_unet.data.backgrounds import ArrayBackground, FrameHeader  # noqa: E402

FRAME_SHAPE = (64, 64)


@pytest.fixture(scope="session")
def header() -> FrameHeader:
    return FrameHeader(df_hz=100.0, dt_s=1.0, fch1_hz=150e6, ascending=True)


@pytest.fixture(scope="session")
def background(header: FrameHeader) -> ArrayBackground:
    return ArrayBackground.synthetic(header, canvas_shape=(256, 256), seed=0)


@pytest.fixture(scope="session")
def frame_shape() -> tuple[int, int]:
    return FRAME_SHAPE


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(7)
