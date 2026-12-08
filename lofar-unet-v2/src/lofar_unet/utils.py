"""Shared utilities: seeding, device selection, logging, EMA."""

from __future__ import annotations

import copy
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker init: give every worker an independent, epoch-varying RNG.

    Fixes the classic bug where forked workers inherit the parent's numpy RNG
    state and all produce identical "random" samples. ``torch.initial_seed()``
    already differs per worker and per DataLoader iterator (i.e. per epoch when
    persistent_workers=False), so it is a good entropy source.
    """
    info = torch.utils.data.get_worker_info()
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    if info is not None and hasattr(info.dataset, "set_worker_rng"):
        info.dataset.set_worker_rng(np.random.default_rng([seed, worker_id]))


def get_device(preference: str | None = None) -> torch.device:
    """Pick a device: explicit preference, else cuda > mps > cpu."""
    if preference:
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_logger(log_file_path: Path, append: bool = False) -> logging.Logger:
    """Logger writing to both a file and stdout (idempotent per path)."""
    logger = logging.getLogger(str(log_file_path))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(log_file_path, mode="a" if append else "w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def format_time(seconds: float) -> str:
    """Human-readable duration (h/m/s)."""
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes > 0:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


class ModelEMA:
    """Exponential moving average of model weights.

    Evaluation and checkpoints use the EMA weights (usually more stable and
    slightly better than the raw weights). Uses a warm-up ramp so early
    updates track the model closely.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(self._unwrap(model)).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @staticmethod
    def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
        return getattr(model, "_orig_mod", model)  # torch.compile wrapper

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        source = self._unwrap(model).state_dict()
        for key, ema_value in self.module.state_dict().items():
            value = source[key].detach()
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(d).add_(value, alpha=1.0 - d)
            else:
                ema_value.copy_(value)
