"""On-the-fly pair datasets with unambiguous label semantics.

Label definition (fixed relative to v1): **label = 1 iff the SAME injected
signal (shared geometry) appears in both frames**. Everything else — one-sided
signals, different signals, near-duplicate hard negatives, empty/empty — is 0.

Cases:
    same_signal        (1) identical signal geometry injected into both frames
    signal_vs_empty    (0) signal in exactly one frame
    different_signals  (0) two independently drawn signals
    hard_negative      (0) same signal class, slightly perturbed geometry
    noise_vs_noise     (0) no injection in either frame

Curriculum hooks (driven by the engine via ``set_epoch``):
    * SNR range anneals from easy to hard across each stage.
    * hard_negative fraction ramps up (stage 2).
In the shared-background stage, noise_vs_noise is excluded: two byte-identical
frames cannot be embedded apart, which is why v1 had to flip that label.
"""

from __future__ import annotations

import numpy as np
import setigen as stg
import torch
from torch.utils.data import Dataset

from .backgrounds import ArrayBackground, FrameHeader
from .injections import inject_signal, perturb_params
from .preprocessing import preprocess_np

CASES = ("same_signal", "signal_vs_empty", "different_signals", "hard_negative", "noise_vs_noise")

VAL_QUOTAS = {
    "same_signal": 0.5,
    "signal_vs_empty": 0.125,
    "different_signals": 0.125,
    "hard_negative": 0.125,
    "noise_vs_noise": 0.125,
}

# Final evaluation: 80% mismatches, so low false-positive rates can be resolved.
EVAL_QUOTAS = {case: 0.2 for case in CASES}

PairTensors = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
PairSample = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]


def _make_frame(data: np.ndarray, header: FrameHeader) -> stg.Frame:
    return stg.Frame.from_data(
        df=header.df_hz,
        dt=header.dt_s,
        fch1=header.fch1_hz,
        ascending=header.ascending,
        data=data.astype(np.float64),
    )


def build_pair(
    background: ArrayBackground,
    frame_shape: tuple[int, int],
    rng: np.random.Generator,
    case: str,
    shared_background: bool,
    snr_range: tuple[float, float],
    mask_peak_fraction: float = 0.1,
    augment: bool = False,
) -> PairSample:
    """Generate one (img1, img2, mask1, mask2, label, info) sample.

    ``info`` carries per-sample ground truth for evaluation breakdowns: the
    case name, the matched-filter S/N of the primary signal and its peak
    amplitude in units of the noise standard deviation (both NaN when no
    signal was injected).
    """
    header = background.header
    slice1 = background.sample_slice(frame_shape, rng)
    slice2 = slice1.copy() if shared_background else background.sample_slice(frame_shape, rng)

    frame1 = _make_frame(slice1, header)
    frame2 = _make_frame(slice2, header)
    empty = np.zeros(frame_shape, dtype=np.float32)
    mask1, mask2 = empty, empty.copy()
    signal_snr = peak_sigma = float("nan")

    if case == "same_signal":
        params, mask1, peak_sigma = inject_signal(frame1, rng, snr_range, mask_peak_fraction=mask_peak_fraction)
        _, mask2, _ = inject_signal(frame2, rng, params=params, mask_peak_fraction=mask_peak_fraction)
        signal_snr = params["snr"]
        label = 1.0
    elif case == "signal_vs_empty":
        target = frame1 if rng.random() < 0.5 else frame2
        params, mask, peak_sigma = inject_signal(target, rng, snr_range, mask_peak_fraction=mask_peak_fraction)
        if target is frame1:
            mask1 = mask
        else:
            mask2 = mask
        signal_snr = params["snr"]
        label = 0.0
    elif case == "different_signals":
        params, mask1, peak_sigma = inject_signal(frame1, rng, snr_range, mask_peak_fraction=mask_peak_fraction)
        _, mask2, _ = inject_signal(frame2, rng, snr_range, mask_peak_fraction=mask_peak_fraction)
        signal_snr = params["snr"]
        label = 0.0
    elif case == "hard_negative":
        params, mask1, peak_sigma = inject_signal(frame1, rng, snr_range, mask_peak_fraction=mask_peak_fraction)
        near_params = perturb_params(params, frame2, rng)
        _, mask2, _ = inject_signal(frame2, rng, params=near_params, mask_peak_fraction=mask_peak_fraction)
        signal_snr = params["snr"]
        label = 0.0
    elif case == "noise_vs_noise":
        label = 0.0
    else:
        raise ValueError(f"Unknown case: {case}")

    img1 = preprocess_np(frame1.get_data())
    img2 = preprocess_np(frame2.get_data())

    if augment:
        # Flips are applied identically to both frames so the "same signal"
        # relation (and the masks) stay consistent.
        if rng.random() < 0.5:
            img1, img2, mask1, mask2 = (np.flip(a, axis=0) for a in (img1, img2, mask1, mask2))
        if rng.random() < 0.5:
            img1, img2, mask1, mask2 = (np.flip(a, axis=1) for a in (img1, img2, mask1, mask2))
        # Small independent per-frame gain/offset jitter mimics site differences.
        img1 = img1 * rng.uniform(0.95, 1.05) + rng.normal(0.0, 0.02)
        img2 = img2 * rng.uniform(0.95, 1.05) + rng.normal(0.0, 0.02)

    def to_tensor(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0)

    info = {"case": case, "snr": signal_snr, "peak_sigma": peak_sigma}
    return (
        to_tensor(img1),
        to_tensor(img2),
        to_tensor(mask1),
        to_tensor(mask2),
        torch.tensor(label, dtype=torch.float32),
        info,
    )


def _case_probs(shared_background: bool, hard_frac: float) -> dict[str, float]:
    """Case mix. A 0.25 negative budget is split between different_signals and hard_negative."""
    hard = float(np.clip(hard_frac, 0.0, 0.25))
    if shared_background:
        # noise_vs_noise excluded: identical frames cannot be separated.
        return {
            "same_signal": 0.5,
            "signal_vs_empty": 0.25,
            "different_signals": 0.25 - hard,
            "hard_negative": hard,
            "noise_vs_noise": 0.0,
        }
    return {
        "same_signal": 0.5,
        "signal_vs_empty": 0.15,
        "different_signals": 0.25 - hard,
        "hard_negative": hard,
        "noise_vs_noise": 0.10,
    }


class TrainPairDataset(Dataset):
    """Generative training dataset with per-epoch curriculum state.

    The engine calls ``set_epoch`` before building each epoch's DataLoader
    (persistent_workers=False), so workers pick up the updated SNR range and
    case mix. Worker RNGs are installed by ``utils.worker_init_fn``.
    """

    def __init__(
        self,
        num_samples: int,
        background: ArrayBackground,
        frame_shape: tuple[int, int],
        shared_background: bool,
        total_epochs: int,
        snr_start: tuple[float, float],
        snr_end: tuple[float, float],
        hard_negative_end: float = 0.0,
        hard_negative_start: float = 0.0,
        augment: bool = True,
        mask_peak_fraction: float = 0.1,
        base_seed: int = 0,
    ):
        self.num_samples = num_samples
        self.background = background
        self.frame_shape = frame_shape
        self.shared_background = shared_background
        self.total_epochs = max(1, total_epochs)
        self.snr_start = snr_start
        self.snr_end = snr_end
        self.hard_negative_start = hard_negative_start
        self.hard_negative_end = hard_negative_end
        self.augment = augment
        self.mask_peak_fraction = mask_peak_fraction
        self.base_seed = base_seed

        self.epoch = 0
        self.snr_range = snr_start
        self.hard_frac = hard_negative_start
        self._rng: np.random.Generator | None = None
        self._cases: list[str] = []
        self._probs: np.ndarray = np.array([])
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        progress = epoch / max(1, self.total_epochs - 1)
        progress = float(np.clip(progress, 0.0, 1.0))
        lerp = lambda a, b: a + (b - a) * progress  # noqa: E731
        self.snr_range = (lerp(self.snr_start[0], self.snr_end[0]), lerp(self.snr_start[1], self.snr_end[1]))
        self.hard_frac = lerp(self.hard_negative_start, self.hard_negative_end)
        probs = _case_probs(self.shared_background, self.hard_frac)
        self._cases = list(probs.keys())
        self._probs = np.array(list(probs.values()), dtype=np.float64)
        self._probs /= self._probs.sum()
        self._rng = None  # re-seed lazily (workers get theirs via worker_init_fn)

    def set_worker_rng(self, rng: np.random.Generator) -> None:
        self._rng = rng

    @property
    def rng(self) -> np.random.Generator:
        if self._rng is None:  # num_workers=0 path
            self._rng = np.random.default_rng([self.base_seed, self.epoch])
        return self._rng

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> PairTensors:
        case = str(self.rng.choice(self._cases, p=self._probs))
        sample = build_pair(
            self.background,
            self.frame_shape,
            self.rng,
            case,
            shared_background=self.shared_background,
            snr_range=self.snr_range,
            mask_peak_fraction=self.mask_peak_fraction,
            augment=self.augment,
        )
        return sample[:5]


class ValPairDataset(Dataset):
    """Fixed, fully deterministic validation/evaluation set.

    Every index maps to a fixed RNG seed and a fixed case (balanced quotas),
    so metrics are comparable across epochs, runs and Optuna trials.
    Always: independent backgrounds, hard SNR range, no augmentation.
    """

    def __init__(
        self,
        num_samples: int,
        background: ArrayBackground,
        frame_shape: tuple[int, int],
        snr_range: tuple[float, float],
        seed: int,
        mask_peak_fraction: float = 0.1,
        quotas: dict[str, float] | None = None,
    ):
        self.num_samples = num_samples
        self.background = background
        self.frame_shape = frame_shape
        self.snr_range = snr_range
        self.seed = seed
        self.mask_peak_fraction = mask_peak_fraction

        quotas = quotas or VAL_QUOTAS
        schedule: list[str] = []
        for case, frac in quotas.items():
            schedule.extend([case] * int(round(frac * num_samples)))
        while len(schedule) < num_samples:
            schedule.append("same_signal")
        self.case_schedule = schedule[:num_samples]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        """Returns (img1, img2, mask1, mask2, label, snr) — snr is NaN for noise pairs."""
        rng = np.random.default_rng([self.seed, idx])
        img1, img2, mask1, mask2, label, info = build_pair(
            self.background,
            self.frame_shape,
            rng,
            self.case_schedule[idx],
            shared_background=False,
            snr_range=self.snr_range,
            mask_peak_fraction=self.mask_peak_fraction,
            augment=False,
        )
        return img1, img2, mask1, mask2, label, torch.tensor(info["snr"], dtype=torch.float32)
