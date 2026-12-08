"""Background noise sources: real filterbank data or synthetic radiometer noise.

The synthetic source lets the whole pipeline (training, tests, CI) run on any
machine without access to LOFAR data; when a configured filterbank path is
missing the pipeline falls back to it automatically with a warning.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import ModeConfig


@dataclass(frozen=True)
class FrameHeader:
    """Observation metadata needed to build setigen frames (all SI units)."""

    df_hz: float
    dt_s: float
    fch1_hz: float
    ascending: bool


class ArrayBackground:
    """A (time, freq) noise canvas from which random slices are cropped.

    ``identity`` says where the data came from (file path, size and mtime, or
    the synthetic seed); it goes into the run manifest.
    """

    def __init__(self, data: np.ndarray, header: FrameHeader, name: str = "background", identity: dict | None = None):
        if data.ndim != 2:
            raise ValueError(f"background data must be 2D (time, freq), got shape {data.shape}")
        self.data = data
        self.header = header
        self.name = name
        self.identity = identity

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape  # type: ignore[return-value]

    def can_sample(self, frame_shape: tuple[int, int]) -> bool:
        return self.data.shape[0] >= frame_shape[0] and self.data.shape[1] >= frame_shape[1]

    def sample_slice(self, frame_shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
        """Random (t, f) crop, returned as an owned float32 copy."""
        if not self.can_sample(frame_shape):
            raise ValueError(
                f"{self.name}: region shape {self.data.shape} is smaller than frame shape "
                f"{frame_shape}. Reduce --val-fraction or use a larger background."
            )
        t_max = self.data.shape[0] - frame_shape[0]
        f_max = self.data.shape[1] - frame_shape[1]
        t0 = int(rng.integers(0, t_max + 1))
        f0 = int(rng.integers(0, f_max + 1))
        crop = self.data[t0 : t0 + frame_shape[0], f0 : f0 + frame_shape[1]]
        return np.ascontiguousarray(crop, dtype=np.float32)

    def split(self, val_fraction: float) -> tuple["ArrayBackground", "ArrayBackground"]:
        """Split along the frequency axis into disjoint train/val regions (no leakage)."""
        n_chan = self.data.shape[1]
        n_val = int(round(n_chan * val_fraction))
        if n_val < 1 or n_chan - n_val < 1:
            raise ValueError(f"val_fraction={val_fraction} leaves an empty region for {n_chan} channels")
        train = ArrayBackground(self.data[:, : n_chan - n_val], self.header, f"{self.name}/train")
        val = ArrayBackground(self.data[:, n_chan - n_val :], self.header, f"{self.name}/val")
        return train, val

    # ------------------------------------------------------------------ #
    # Factories
    # ------------------------------------------------------------------ #

    @classmethod
    def from_filterbank(cls, path: str | Path) -> "ArrayBackground":
        import blimpy as bl  # lazy: not needed for synthetic-only runs

        wf = bl.Waterfall(str(path))
        data = wf.data
        if data.ndim == 3:
            data = data[:, 0, :]
        header = FrameHeader(
            df_hz=abs(wf.header["foff"]) * 1e6,
            dt_s=wf.header["tsamp"],
            fch1_hz=wf.header["fch1"] * 1e6,
            ascending=wf.header["foff"] > 0,
        )
        stat = Path(path).stat()
        identity = {
            "path": str(path),
            "size_bytes": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        }
        return cls(np.asarray(data, dtype=np.float32), header, name=Path(path).name, identity=identity)

    @classmethod
    def synthetic(
        cls,
        header: FrameHeader,
        canvas_shape: tuple[int, int],
        seed: int = 1234,
        with_rfi: bool = True,
        noise_mean: float = 10.0,
    ) -> "ArrayBackground":
        """Chi-squared-like radiometer noise plus simple synthetic RFI."""
        rng = np.random.default_rng(seed)
        k = 4.0  # gamma shape: positively skewed, radiometer-like
        canvas = rng.gamma(k, noise_mean / k, size=canvas_shape).astype(np.float32)
        if with_rfi:
            _add_synthetic_rfi(canvas, rng)
        identity = {"synthetic_seed": seed, "canvas_shape": list(canvas_shape)}
        return cls(canvas, header, name=f"synthetic(seed={seed})", identity=identity)


def _add_synthetic_rfi(canvas: np.ndarray, rng: np.random.Generator) -> None:
    """Bake persistent narrowband carriers and broadband bursts into the canvas."""
    n_time, n_chan = canvas.shape
    std = float(canvas.std())

    n_carriers = max(2, n_chan // 256)
    for _ in range(n_carriers):
        chan = int(rng.integers(0, n_chan))
        width = int(rng.integers(1, 3))
        amp = std * rng.uniform(2.0, 8.0)
        duty = rng.uniform(0.3, 1.0)
        envelope = (rng.random(n_time) < duty).astype(np.float32) * rng.uniform(0.6, 1.4, n_time).astype(np.float32)
        canvas[:, chan : chan + width] += (amp * envelope)[:, None]

    n_bursts = max(1, n_time // 256)
    for _ in range(n_bursts):
        t0 = int(rng.integers(0, n_time))
        width = int(rng.integers(1, 4))
        amp = std * rng.uniform(1.0, 4.0)
        profile = rng.uniform(0.5, 1.5, n_chan).astype(np.float32)
        canvas[t0 : t0 + width, :] += amp * profile[None, :]


def make_background(
    mode_cfg: ModeConfig,
    synthetic: bool = False,
    logger: logging.Logger | None = None,
    synthetic_seed: int = 1234,
) -> ArrayBackground:
    """Build the background for a mode, falling back to synthetic when needed."""
    log = (logger or logging.getLogger(__name__))
    path = mode_cfg.filterbank_path

    if not synthetic and path and Path(path).exists():
        log.info(f"Loading real background for '{mode_cfg.name}' from {path}")
        return ArrayBackground.from_filterbank(path)

    if not synthetic:
        log.warning(
            f"Filterbank for '{mode_cfg.name}' not found at {path!r}; "
            "falling back to SYNTHETIC backgrounds."
        )

    sh = mode_cfg.synthetic_header
    header = FrameHeader(df_hz=sh.df_hz, dt_s=sh.dt_s, fch1_hz=sh.fch1_mhz * 1e6, ascending=sh.ascending)
    t_frame, f_frame = mode_cfg.frame_shape
    canvas_shape = (max(4 * t_frame, 512), max(8 * f_frame, 1024))
    log.info(f"Using synthetic background for '{mode_cfg.name}' with canvas {canvas_shape}")
    return ArrayBackground.synthetic(header, canvas_shape, seed=synthetic_seed)
