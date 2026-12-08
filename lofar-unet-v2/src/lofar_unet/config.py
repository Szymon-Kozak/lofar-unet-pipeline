"""Configuration for the lofar-unet pipeline.

Algorithm defaults are defined here as dataclasses (single source of truth).
Environment-specific values (paths, machine tuning) are overridden by a YAML
file (configs/default.yaml by default) and finally by CLI arguments.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class SyntheticHeader:
    """Fabricated observation metadata used when generating synthetic backgrounds."""

    df_hz: float
    dt_s: float
    fch1_mhz: float = 150.0
    ascending: bool = True


@dataclass(frozen=True)
class ModeConfig:
    """One resolution mode of the pipeline (frame geometry + data source)."""

    name: str
    frame_shape: tuple[int, int]  # (time_steps, freq_channels), both divisible by 8
    synthetic_header: SyntheticHeader
    filterbank_path: str | None = None

    def __post_init__(self) -> None:
        t, f = self.frame_shape
        if t % 8 or f % 8:
            raise ValueError(f"frame_shape {self.frame_shape} must be divisible by 8 (3 pooling levels)")


@dataclass(frozen=True)
class PathsConfig:
    training_runs: str = "training_runs"
    swe_data_root: str = "/datax2/oto/split_filterbanks/"
    irl_data_root: str = "/datax2/szymon/ml_project/sandbox/irish_data/"


@dataclass(frozen=True)
class TrainConfig:
    # Loss
    alpha: float = 0.5                  # weight of the embedding loss vs segmentation loss
    margin: float = 1.0                 # contrastive margin; distances live in [0, 2] (L2-normalised embeddings)
    loss: str = "contrastive"           # "contrastive" | "infonce"
    temperature: float = 0.1            # infonce only

    # Optimisation
    batch_size: int = 32
    samples_per_epoch: int = 1024
    epochs_stage1: int = 15             # stage 1: shared backgrounds (curriculum warm-up)
    epochs_stage2: int = 30             # stage 2: independent backgrounds (target task)
    lr: float = 3e-4
    stage2_lr_factor: float = 0.3
    weight_decay: float = 1e-4
    warmup_epochs: int = 1              # LR warm-up epochs at the start of each stage
    freeze_head_epochs: int = 3         # freeze projection head at the start of stage 2
    ema_decay: float = 0.999
    patience: int = 8                   # early stopping on val partial AUC (stage 2 only)

    # Data / curriculum. S/N is the matched-filter value (see data/injections.py);
    # the ranges are provisional until the first real-data campaign.
    snr_easy: tuple[float, float] = (40.0, 150.0)
    snr_hard: tuple[float, float] = (6.0, 60.0)   # also the val/eval range
    hard_negative_max_frac: float = 0.25
    mask_peak_fraction: float = 0.1     # ground-truth mask: pixels above this fraction of the signal peak
    val_fraction: float = 0.2           # frequency fraction of the background held out for validation
    n_val: int = 2048                   # fixed val set, generated once and scored every epoch
    n_eval: int = 16384                 # final evaluation + calibration set (80% mismatches)

    # Runtime
    seed: int = 42
    num_workers: int = 4
    device: str | None = None           # None = auto (cuda > mps > cpu)
    compile: bool = False
    synthetic: bool = False             # force synthetic backgrounds
    run_id: str | None = None           # override automatic run naming


@dataclass(frozen=True)
class Config:
    modes: dict[str, ModeConfig]
    paths: PathsConfig = field(default_factory=PathsConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _default_modes() -> dict[str, ModeConfig]:
    base = "/datax2/projects/LOFTS/2024-10-09/B1508+55/B1508+55.rawspec"
    return {
        "high_freq": ModeConfig(
            name="high_freq",
            frame_shape=(16, 1024),
            synthetic_header=SyntheticHeader(df_hz=2.79, dt_s=18.25),
            filterbank_path=f"{base}.0000.fil",
        ),
        "high_time": ModeConfig(
            name="high_time",
            frame_shape=(512, 128),
            synthetic_header=SyntheticHeader(df_hz=366.21, dt_s=0.14),
            filterbank_path=f"{base}.0001.fil",
        ),
        "mid_res": ModeConfig(
            name="mid_res",
            frame_shape=(256, 256),
            synthetic_header=SyntheticHeader(df_hz=22.9, dt_s=1.15),
            filterbank_path=f"{base}.0002.fil",
        ),
    }


def _coerce(value: Any, template: Any) -> Any:
    """Coerce a YAML value to the type of the dataclass default it overrides."""
    if isinstance(template, tuple) and isinstance(value, (list, tuple)):
        return tuple(type(t)(v) for t, v in zip(template, value))
    if template is not None and not isinstance(value, type(template)) and not isinstance(template, bool):
        try:
            return type(template)(value)
        except (TypeError, ValueError):
            return value
    return value


def load_config(yaml_path: str | Path | None = None) -> Config:
    """Build the full config: dataclass defaults, then YAML overrides."""
    modes = _default_modes()
    paths = PathsConfig()
    train = TrainConfig()

    resolved = Path(yaml_path) if yaml_path else DEFAULT_CONFIG_PATH
    if resolved.exists():
        with open(resolved) as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file {resolved} must be a YAML mapping")

        unknown_top = sorted(set(raw) - {"paths", "training"})
        if unknown_top:
            raise ValueError(f"Unknown top-level config key(s) in {resolved}: {', '.join(unknown_top)}")

        paths_raw = dict(raw.get("paths") or {})
        fb = paths_raw.pop("filterbanks", None) or {}
        unknown_modes = sorted(set(fb) - set(modes))
        if unknown_modes:
            raise ValueError(f"Unknown filterbank mode(s) in {resolved}: {', '.join(unknown_modes)}")
        for mode_name, p in fb.items():
            modes[mode_name] = dataclasses.replace(modes[mode_name], filterbank_path=str(p))

        path_fields = {f.name for f in dataclasses.fields(PathsConfig)}
        unknown_paths = sorted(set(paths_raw) - path_fields)
        if unknown_paths:
            raise ValueError(f"Unknown paths key(s) in {resolved}: {', '.join(unknown_paths)}")
        paths = dataclasses.replace(paths, **{k: str(v) for k, v in paths_raw.items()})

        train_raw = raw.get("training") or {}
        train_fields = {f.name for f in dataclasses.fields(TrainConfig)}
        unknown_train = sorted(set(train_raw) - train_fields)
        if unknown_train:
            raise ValueError(f"Unknown training key(s) in {resolved}: {', '.join(unknown_train)}")
        known_train = {k: _coerce(v, getattr(train, k)) for k, v in train_raw.items()}
        train = dataclasses.replace(train, **known_train)
    elif yaml_path is not None:
        raise FileNotFoundError(f"Config file not found: {resolved}")

    return Config(modes=modes, paths=paths, train=train)


def apply_cli_overrides(config: Config, **overrides: Any) -> Config:
    """Return a new Config with non-None keyword overrides applied to TrainConfig."""
    updates = {k: v for k, v in overrides.items() if v is not None and hasattr(config.train, k)}
    if not updates:
        return config
    return dataclasses.replace(config, train=dataclasses.replace(config.train, **updates))
