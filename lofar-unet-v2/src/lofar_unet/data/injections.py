"""Synthetic signal injection with ground-truth masks.

Because signals are injected synthetically, the exact per-pixel ground truth
is known: the mask is the footprint of the injected signal. The U-Net decoder
is trained against these masks (segmentation) instead of the v1 weighted-MSE
autoencoding, which removes the weight_factor hyperparameter and the fragile
percentile threshold entirely.

S/N convention: ``snr`` is the matched-filter signal-to-noise ratio of the
injected signal, ``sqrt(sum(signal**2)) / noise_std``, where ``noise_std`` is
the sigma-clipped standard deviation of the frame before injection. It is the
detection significance an ideal filter that knows the signal shape would
reach, so one value means the same difficulty for every signal type and frame
geometry. (Before generator version 2 the value was a per-pixel amplitude
added on top of the noise mean; on the synthetic backgrounds a nominal 1.5
was a matched-filter S/N of roughly 20 to 140, depending on mode and signal
type.)

Signal parameters are stored geometry-first (channel indices, seconds) so a
"same signal" can be re-injected into a second frame, and "hard negatives"
can be built by perturbing a parameter set slightly.
"""

from __future__ import annotations

import numpy as np
import setigen as stg
from astropy import units as u

SIGNAL_TYPES = ("drifting_narrowband", "frb_pulse", "blob")

GENERATOR_VERSION = 2  # bump when a fixed seed no longer yields the same samples
SNR_DEFINITION = "matched_filter"


def sample_signal_params(
    frame: stg.Frame,
    rng: np.random.Generator,
    snr: float,
    signal_type: str | None = None,
) -> dict:
    """Draw a random geometric parameter set for one signal."""
    signal_type = signal_type or str(rng.choice(SIGNAL_TYPES))
    f_chan = int(rng.integers(int(0.2 * frame.fchans), int(0.8 * frame.fchans)))
    params: dict = {"signal_type": signal_type, "f_chan": f_chan, "snr": float(snr)}

    if signal_type == "drifting_narrowband":
        params["width_hz"] = float(frame.df * rng.uniform(1.0, 10.0))
        params["drift_hz_s"] = float(rng.uniform(-0.5, 0.5))
    elif signal_type == "frb_pulse":
        duration_s = float(frame.dt * rng.integers(2, 5))
        params["f_width_hz"] = float(frame.df * frame.fchans * 0.4)
        params["duration_s"] = duration_s
        params["t_start_s"] = float(rng.uniform(0.0, max(0.0, frame.tchans * frame.dt - duration_s)))
    elif signal_type == "blob":
        lo = max(1, int(frame.tchans * 0.1))
        hi = max(lo + 1, int(frame.tchans * 0.3))
        duration_s = float(frame.dt * rng.integers(lo, hi))
        params["f_width_hz"] = float(frame.df * frame.fchans * rng.uniform(0.1, 0.25))
        params["duration_s"] = duration_s
        params["t_start_s"] = float(rng.uniform(0.0, max(0.0, frame.tchans * frame.dt - duration_s)))
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")
    return params


def inject_signal(
    frame: stg.Frame,
    rng: np.random.Generator,
    snr_range: tuple[float, float] | None = None,
    params: dict | None = None,
    signal_type: str | None = None,
    mask_peak_fraction: float = 0.1,
) -> tuple[dict, np.ndarray, float]:
    """Inject a signal into ``frame``.

    Returns (params, ground-truth mask, peak amplitude in units of noise_std).
    The mask covers the pixels where the signal exceeds ``mask_peak_fraction``
    of its own peak, so its extent does not depend on the S/N.

    If ``params`` is given the exact same signal geometry is re-injected at
    the same S/N relative to this frame's own noise (two telescopes seeing
    the same source).
    """
    if params is None:
        if snr_range is None:
            raise ValueError("Either params or snr_range must be provided")
        snr = float(rng.uniform(*snr_range))
        params = sample_signal_params(frame, rng, snr, signal_type)

    _, noise_std = frame.get_noise_stats()
    noise_std = float(noise_std) if noise_std else 1.0
    f_start = frame.get_frequency(params["f_chan"])

    if params["signal_type"] == "drifting_narrowband":
        signal = frame.add_constant_signal(
            f_start=f_start,
            drift_rate=params["drift_hz_s"] * u.Hz / u.s,
            level=1.0,
            width=params["width_hz"],
            f_profile_type="gaussian",
        )
    else:
        t_start_s = params["t_start_s"]
        t_end_s = t_start_s + params["duration_s"]

        def t_profile(t, _lo=t_start_s, _hi=t_end_s):
            return np.where((t >= _lo) & (t < _hi), 1.0, 0.0)

        signal = frame.add_signal(
            stg.constant_path(f_start=f_start, drift_rate=0 * u.Hz / u.s),
            t_profile,
            stg.gaussian_f_profile(width=params["f_width_hz"]),
        )

    norm = float(np.sqrt((signal**2).sum()))
    if norm == 0.0:
        raise ValueError(f"Signal has no power inside the frame: {params}")
    amplitude = params["snr"] * noise_std / norm
    frame.data += (amplitude - 1.0) * signal  # setigen already added the unit-level signal

    peak = float(signal.max())
    mask = (signal > mask_peak_fraction * peak).astype(np.float32)
    return params, mask, amplitude * peak / noise_std


def perturb_params(params: dict, frame: stg.Frame, rng: np.random.Generator) -> dict:
    """Slightly perturb a parameter set to build a hard negative.

    The result is the *same class* of signal at a nearby-but-different
    location, teaching the fine discrimination needed to reject chance
    coincidences between the two sites.
    """
    out = dict(params)

    shift = int(rng.integers(3, 20)) * int(rng.choice([-1, 1]))
    lo, hi = int(0.05 * frame.fchans), int(0.95 * frame.fchans)
    out["f_chan"] = int(np.clip(params["f_chan"] + shift, lo, hi))

    if params["signal_type"] == "drifting_narrowband":
        for _ in range(5):
            new_drift = float(rng.uniform(-0.5, 0.5))
            if abs(new_drift - params["drift_hz_s"]) > 0.05:
                out["drift_hz_s"] = new_drift
                break
    else:
        obs_length = frame.tchans * frame.dt
        max_t_start = max(0.0, obs_length - params["duration_s"])
        jitter = rng.uniform(0.1, 0.3) * obs_length * float(rng.choice([-1, 1]))
        out["t_start_s"] = float(np.clip(params["t_start_s"] + jitter, 0.0, max_t_start))
    return out
