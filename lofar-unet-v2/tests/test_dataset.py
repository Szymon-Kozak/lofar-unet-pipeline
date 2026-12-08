"""Label semantics, ground-truth masks, determinism, and background splitting."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lofar_unet.data.backgrounds import ArrayBackground
from lofar_unet.data.datasets import CASES, EVAL_QUOTAS, TrainPairDataset, ValPairDataset, _make_frame, build_pair
from lofar_unet.data.injections import SIGNAL_TYPES, inject_signal

SNR = (60.0, 120.0)  # matched-filter S/N


def _pair(background, frame_shape, rng, case, shared=False):
    return build_pair(background, frame_shape, rng, case, shared_background=shared, snr_range=SNR)


@pytest.mark.parametrize("signal_type", SIGNAL_TYPES)
def test_injected_snr_is_matched_filter(background, frame_shape, signal_type):
    rng = np.random.default_rng(11)
    frame1 = _make_frame(background.sample_slice(frame_shape, rng), background.header)
    frame2 = _make_frame(background.sample_slice(frame_shape, rng), background.header)

    before = frame1.get_data().copy()
    params, mask, peak_sigma = inject_signal(frame1, rng, snr_range=(25.0, 25.0), signal_type=signal_type)
    residual = frame1.get_data() - before
    noise_std = frame1.get_noise_stats()[1]
    assert np.sqrt((residual**2).sum()) / noise_std == pytest.approx(25.0, rel=1e-6)
    assert residual.max() / noise_std == pytest.approx(peak_sigma, rel=1e-6)

    # the same signal in a second frame has the same S/N against that frame's own noise
    before = frame2.get_data().copy()
    inject_signal(frame2, rng, params=params)
    residual = frame2.get_data() - before
    assert np.sqrt((residual**2).sum()) / frame2.get_noise_stats()[1] == pytest.approx(25.0, rel=1e-6)

    # the mask is the signal footprint: unchanged when the signal is far below the noise
    faint = _make_frame(background.sample_slice(frame_shape, rng), background.header)
    _, faint_mask, faint_peak = inject_signal(faint, rng, params={**params, "snr": 2.0})
    assert faint_peak < 1.0
    assert mask.sum() > 0 and np.array_equal(mask, faint_mask)


def test_case_labels_and_masks(background, frame_shape, rng):
    img1, img2, m1, m2, label, info = _pair(background, frame_shape, rng, "same_signal")
    assert label.item() == 1.0 and m1.sum() > 0 and m2.sum() > 0
    assert info["case"] == "same_signal" and SNR[0] <= info["snr"] <= SNR[1]
    assert info["peak_sigma"] > 0

    _, _, m1, m2, label, info = _pair(background, frame_shape, rng, "signal_vs_empty")
    assert label.item() == 0.0
    assert (m1.sum() > 0) != (m2.sum() > 0)  # exactly one side has a signal
    assert np.isfinite(info["snr"])

    _, _, m1, m2, label, _ = _pair(background, frame_shape, rng, "different_signals")
    assert label.item() == 0.0 and m1.sum() > 0 and m2.sum() > 0

    _, _, m1, m2, label, _ = _pair(background, frame_shape, rng, "hard_negative")
    assert label.item() == 0.0 and m1.sum() > 0 and m2.sum() > 0

    _, _, m1, m2, label, info = _pair(background, frame_shape, rng, "noise_vs_noise")
    assert label.item() == 0.0 and m1.sum() == 0 and m2.sum() == 0
    assert np.isnan(info["snr"]) and np.isnan(info["peak_sigma"])


def test_sample_shapes(background, frame_shape, rng):
    img1, img2, m1, m2, label, _ = _pair(background, frame_shape, rng, "same_signal")
    for tensor in (img1, img2, m1, m2):
        assert tensor.shape == (1, *frame_shape)
        assert tensor.dtype == torch.float32
    assert label.shape == ()


def test_val_dataset_is_deterministic(background, frame_shape):
    kwargs = dict(num_samples=8, background=background, frame_shape=frame_shape, snr_range=SNR, seed=99)
    ds_a, ds_b = ValPairDataset(**kwargs), ValPairDataset(**kwargs)
    for idx in (0, 3, 7):
        sample_a, sample_b = ds_a[idx], ds_b[idx]
        assert len(sample_a) == 6  # (img1, img2, mask1, mask2, label, snr)
        for t_a, t_b in zip(sample_a, sample_b):
            assert torch.allclose(t_a, t_b, equal_nan=True)  # snr is NaN for noise pairs
    # different indices produce different samples
    assert not torch.equal(ds_a[0][0], ds_a[1][0])


def test_train_dataset_returns_five_tensors(background, frame_shape):
    ds = TrainPairDataset(
        num_samples=2, background=background, frame_shape=frame_shape,
        shared_background=False, total_epochs=2,
        snr_start=SNR, snr_end=SNR, base_seed=0,
    )
    sample = ds[0]
    assert len(sample) == 5
    assert all(isinstance(t, torch.Tensor) for t in sample)


def test_val_dataset_is_balanced(background, frame_shape):
    ds = ValPairDataset(num_samples=16, background=background, frame_shape=frame_shape, snr_range=SNR, seed=1)
    counts = {case: ds.case_schedule.count(case) for case in CASES}
    assert counts["same_signal"] == 8  # 50% positives
    assert sum(counts.values()) == 16


def test_eval_quotas_are_mostly_mismatches(background, frame_shape):
    ds = ValPairDataset(
        num_samples=20, background=background, frame_shape=frame_shape, snr_range=SNR, seed=1, quotas=EVAL_QUOTAS
    )
    assert all(ds.case_schedule.count(case) == 4 for case in CASES)


def test_train_dataset_worker_rngs_differ(background, frame_shape):
    def make():
        return TrainPairDataset(
            num_samples=4, background=background, frame_shape=frame_shape,
            shared_background=False, total_epochs=5,
            snr_start=SNR, snr_end=SNR, base_seed=0,
        )

    ds_a, ds_b = make(), make()
    ds_a.set_worker_rng(np.random.default_rng(1))  # simulates two DataLoader workers
    ds_b.set_worker_rng(np.random.default_rng(2))
    assert not torch.equal(ds_a[0][0], ds_b[0][0])


def test_train_dataset_curriculum_annealing(background, frame_shape):
    ds = TrainPairDataset(
        num_samples=4, background=background, frame_shape=frame_shape,
        shared_background=False, total_epochs=10,
        snr_start=(40.0, 150.0), snr_end=(6.0, 60.0),
        hard_negative_end=0.25, base_seed=0,
    )
    ds.set_epoch(0)
    assert ds.snr_range == (40.0, 150.0) and ds.hard_frac == 0.0
    ds.set_epoch(9)
    assert ds.snr_range == (6.0, 60.0) and ds.hard_frac == pytest.approx(0.25)


def test_shared_background_excludes_noise_vs_noise(background, frame_shape):
    ds = TrainPairDataset(
        num_samples=4, background=background, frame_shape=frame_shape,
        shared_background=True, total_epochs=2,
        snr_start=SNR, snr_end=SNR, base_seed=0,
    )
    probs = dict(zip(ds._cases, ds._probs))
    assert probs["noise_vs_noise"] == 0.0


def test_background_split_disjoint(background, frame_shape):
    train, val = background.split(0.25)
    assert train.shape[1] + val.shape[1] == background.shape[1]
    assert val.can_sample(frame_shape) and train.can_sample(frame_shape)
    # regions are views into disjoint channel ranges
    assert train.data.base is background.data or train.data.base is background.data.base
    with pytest.raises(ValueError):
        ArrayBackground(background.data[:8, :8], background.header).sample_slice(frame_shape, np.random.default_rng(0))
