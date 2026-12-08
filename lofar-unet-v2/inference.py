#!/usr/bin/env python
"""Demo inference: build a test scenario, score it, and plot the evidence.

Generates a pair of slices for a chosen scenario (using the exact same data
machinery as training), then reports the latent distance, the calibrated match
probability, and the decoder's predicted signal masks.

Runs anywhere with --synthetic; no LOFAR data or extra flags needed — mode,
frame shape and calibration are read from the checkpoint.

Example:
    python inference.py --run latest --scenario hard_negative --synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import lofar_unet  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from lofar_unet.checkpoint import load_checkpoint, resolve_run
from lofar_unet.config import load_config
from lofar_unet.data.backgrounds import make_background
from lofar_unet.data.datasets import CASES, build_pair
from lofar_unet.reporting import save_pair_figure
from lofar_unet.training.calibration import PairCalibrator
from lofar_unet.utils import get_device

EXPECTED_MATCH = {"same_signal": 1, "signal_vs_empty": 0, "different_signals": 0,
                  "hard_negative": 0, "noise_vs_noise": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=str, default="latest", help="Run dir path, run number, prefix, or 'latest'.")
    parser.add_argument("--scenario", type=str, default="same_signal", choices=list(CASES))
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic backgrounds.")
    parser.add_argument("--snr", type=float, nargs=2, default=(20.0, 60.0), metavar=("LO", "HI"),
                        help="Matched-filter S/N range of the injected signal. P(match) is only calibrated "
                             "over the S/N range the run was evaluated on (snr_hard, 6-60 by default).")
    parser.add_argument("--seed", type=int, default=None, help="Seed for the generated scenario.")
    parser.add_argument("--output", type=str, default="inference_result.png")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(args.device)

    run_dir, ckpt_path = resolve_run(Path(config.paths.training_runs), args.run)
    model, meta, calibrator = load_checkpoint(ckpt_path, device)
    pair_calibrator = (
        PairCalibrator.from_dict(meta["pair_calibration"]) if meta.get("pair_calibration") else None
    )
    mode = meta["mode"]
    frame_shape = tuple(meta["frame_shape"])
    print(
        f"Loaded {ckpt_path}\n  mode={mode} frame={frame_shape} "
        f"calibrated={calibrator is not None} pair_calibrated={pair_calibrator is not None}"
    )

    background = make_background(config.modes[mode], synthetic=args.synthetic)
    rng = np.random.default_rng(args.seed)
    img1, img2, mask1, mask2, label, info = build_pair(
        background,
        frame_shape,
        rng,
        case=args.scenario,
        shared_background=False,
        snr_range=tuple(args.snr),
        augment=False,
    )

    with torch.no_grad():
        logits, z = model(torch.stack([img1, img2]).to(device))
        z1, z2 = z.chunk(2)
        distance = F.pairwise_distance(z1, z2).item()
        pred1, pred2 = torch.sigmoid(logits).cpu().numpy()[:, 0]

    intersection = float((pred1 * pred2).sum())
    union = float((pred1 + pred2 - pred1 * pred2).sum())
    agreement = intersection / (union + 1e-6)

    if pair_calibrator is not None:
        probability = float(pair_calibrator.predict_proba(distance, agreement))
        method = "pair calibration (distance + mask agreement)"
    elif calibrator is not None:
        probability = float(calibrator.predict_proba(distance))
        method = "distance calibration"
    else:
        margin = meta.get("hparams", {}).get("margin", 1.0)
        probability = max(0.0, 1.0 - distance / margin)
        method = "uncalibrated margin fallback"

    expected = EXPECTED_MATCH[args.scenario]
    predicted = int(probability > 0.5)
    verdict = "CORRECT" if predicted == expected else "WRONG"
    snr_note = (
        f", injected S/N={info['snr']:.1f} (peak {info['peak_sigma']:.2f} sigma per pixel)"
        if np.isfinite(info["snr"])
        else ""
    )
    print(f"\nScenario: {args.scenario} (ground truth label={expected}{snr_note})")
    print(f"Distance : {distance:.4f}")
    print(f"Mask IoU : {agreement:.3f}")
    print(f"P(match) : {probability:.1%}  ->  predicted label={predicted}  [{verdict}]  via {method}")

    save_pair_figure(
        Path(args.output),
        img1[0].numpy(),
        img2[0].numpy(),
        pred1,
        pred2,
        headline=f"Inference | mode={mode} | scenario={args.scenario} (label={expected})",
        box_text=f"Distance: {distance:.4f}\nMask IoU: {agreement:.3f}\nP(match): {probability:.1%}",
        box_color="lightgreen" if predicted == expected else "lightcoral",
    )
    print(f"Figure saved to {args.output}")


if __name__ == "__main__":
    main()
