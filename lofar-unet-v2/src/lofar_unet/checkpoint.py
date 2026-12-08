"""Checkpoint I/O with self-describing metadata.

A checkpoint carries everything downstream scripts need — mode, frame shape,
hyperparameters and the distance calibration — so validate.py / inference.py
never ask the user to re-supply values like the training margin.
Only plain containers and tensors are stored, so loading works with
``torch.load(weights_only=True)``.

Next to the best-model checkpoint, a run keeps ``last.pt`` while it trains:
the full training state after the latest epoch, used to resume.
"""

from __future__ import annotations

from pathlib import Path

import torch

from . import __version__
from .models.unet import UNet
from .training.calibration import DistanceCalibrator

RESUME_FILENAME = "last.pt"


def _atomic_save(payload: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # a job killed mid-write leaves the previous file intact


def save_checkpoint(path: Path, state_dict: dict, meta: dict) -> None:
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},
        "package_version": __version__,
        **meta,
    }
    _atomic_save(payload, path)


def save_training_state(run_dir: Path, state: dict) -> None:
    _atomic_save(state, run_dir / RESUME_FILENAME)


def load_training_state(run_dir: str | Path) -> dict:
    return torch.load(Path(run_dir) / RESUME_FILENAME, map_location="cpu", weights_only=True)


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[UNet, dict, DistanceCalibrator | None]:
    """Returns (model in eval mode, metadata payload, calibrator or None)."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet()
    model.load_state_dict(payload["state_dict"])
    if device is not None:
        model.to(device)
    model.eval()

    calibration = payload.get("calibration")
    calibrator = DistanceCalibrator.from_dict(calibration) if calibration else None
    return model, payload, calibrator


def resolve_run(training_runs: Path, run: str, pattern: str = "model_*.pt") -> tuple[Path, Path]:
    """Resolve a --run argument to (run_dir, checkpoint_path).

    Accepts an explicit directory path, a run number (matches ``run_<N>_*``),
    the literal ``latest``, or a directory-name prefix. ``pattern`` is the
    file a run must contain (``last.pt`` when resuming).
    """
    as_path = Path(run)
    if as_path.is_dir():
        candidates = [as_path]
    elif not training_runs.is_dir():
        raise FileNotFoundError(f"Training runs directory not found: {training_runs}")
    elif run == "latest":
        candidates = [d for d in training_runs.iterdir() if d.is_dir()]
    elif run.isdigit():
        candidates = [d for d in training_runs.iterdir() if d.is_dir() and d.name.startswith(f"run_{run}_")]
    else:
        candidates = [d for d in training_runs.iterdir() if d.is_dir() and d.name.startswith(run)]

    with_ckpt = [(d, sorted(d.glob(pattern))) for d in candidates]
    with_ckpt = [(d, pts) for d, pts in with_ckpt if pts]
    if not with_ckpt:
        raise FileNotFoundError(f"No run with a {pattern} file matches '{run}' in {training_runs}")
    run_dir, ckpts = max(with_ckpt, key=lambda item: item[0].stat().st_mtime)
    return run_dir, ckpts[0]
