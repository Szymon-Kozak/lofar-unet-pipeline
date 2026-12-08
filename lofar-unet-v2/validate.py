#!/usr/bin/env python
"""Score two-site candidate pairs from candidates.csv with a trained model.

For each row the corresponding SWE and IRL filterbank files are located,
slices centred on the hit frequencies are extracted, and the model reports
the latent distance plus a calibrated match probability. The decoder's
predicted signal mask is plotted next to each slice as a vetting aid.

The checkpoint is self-describing (mode, frame shape, calibration), so unlike
v1 you never re-supply --mode or --margin.

Example:
    python validate.py --run latest --candidates candidates.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    import lofar_unet  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lofar_unet.checkpoint import load_checkpoint, resolve_run
from lofar_unet.config import load_config
from lofar_unet.data.preprocessing import preprocess_np
from lofar_unet.reporting import save_pair_figure
from lofar_unet.training.calibration import PairCalibrator
from lofar_unet.utils import get_device

FIL_SUFFIXES = {"high_freq": "0000", "high_time": "0001", "mid_res": "0002"}


def index_files(root: Path, pattern: str = "*.fil") -> dict[str, Path]:
    """One recursive scan per root (v1 shelled out to `find` per candidate)."""
    if not root.is_dir():
        print(f"WARNING: data root does not exist: {root}")
        return {}
    index = {p.name: p for p in root.rglob(pattern)}
    print(f"Indexed {len(index)} '{pattern}' files under {root}")
    return index


def get_slice_from_hit(fil_path: Path, center_freq_mhz: float, frame_shape: tuple[int, int]) -> np.ndarray | None:
    """Extract a (t, f) slice centred on a hit frequency."""
    import blimpy as bl

    try:
        wf = bl.Waterfall(str(fil_path))
        t_steps, f_chans = frame_shape
        center_idx = wf.index_of(center_freq_mhz)

        f_start = center_idx - f_chans // 2
        f_end = f_start + f_chans
        if f_start < 0 or f_end > wf.n_channels_in_file:
            print(f"      - WARNING: hit at {center_freq_mhz} MHz too close to the band edge; skipping.")
            return None

        data = wf.data[:, 0, f_start:f_end] if wf.data.ndim == 3 else wf.data[:, f_start:f_end]
        if data.shape[0] < t_steps:
            padding = np.zeros((t_steps - data.shape[0], f_chans), dtype=data.dtype)
            return np.vstack((data, padding))
        t_mid = data.shape[0] // 2
        t_start = max(0, t_mid - t_steps // 2)
        return data[t_start : t_start + t_steps]
    except Exception as exc:
        print(f"      - ERROR: failed to slice {fil_path}: {exc}")
        return None


def extract_windows(
    fil_path: Path, center_freq_mhz: float, frame_shape: tuple[int, int], scan_channels: int
) -> tuple[list[np.ndarray], list[int]] | None:
    """Extract the slice plus ±scan_channels shifted windows (offset scan, spike 2.2).

    Residual barycentric offsets between sites would otherwise read as a
    mismatch; scoring every shift and keeping the best removes that penalty.
    """
    t_steps, f_chans = frame_shape
    if scan_channels > 0:
        wide = get_slice_from_hit(fil_path, center_freq_mhz, (t_steps, f_chans + 2 * scan_channels))
        if wide is not None:
            windows = [wide[:, k : k + f_chans] for k in range(2 * scan_channels + 1)]
            offsets = [k - scan_channels for k in range(2 * scan_channels + 1)]
            return windows, offsets
        print("      - NOTE: wide slice unavailable (band edge?); falling back to no scan.")
    single = get_slice_from_hit(fil_path, center_freq_mhz, frame_shape)
    if single is None:
        return None
    return [single], [0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=str, default="latest", help="Run dir path, run number, prefix, or 'latest'.")
    parser.add_argument("--candidates", type=str, default="candidates.csv")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--swe-root", type=str, default=None)
    parser.add_argument("--irl-root", type=str, default=None)
    parser.add_argument("--scan-channels", type=int, default=0,
                        help="Scan the IRL slice over ±N channels and keep the best-scoring offset.")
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
    fil_suffix = FIL_SUFFIXES[mode]
    print(
        f"Loaded {ckpt_path} | mode={mode} frame={frame_shape} "
        f"calibrated={calibrator is not None} pair_calibrated={pair_calibrator is not None}"
    )

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        raise SystemExit(f"Candidates CSV not found: {candidates_path}")
    df = pd.read_csv(candidates_path)

    swe_index = index_files(Path(args.swe_root or config.paths.swe_data_root))
    irl_index = index_files(Path(args.irl_root or config.paths.irl_data_root))

    plot_dir = run_dir / f"validation_plots_{candidates_path.stem}"
    plot_dir.mkdir(exist_ok=True)
    results_csv = run_dir / f"validation_results_{candidates_path.stem}.csv"

    results = []
    for index, row in df.iterrows():
        print(f"\n--- Candidate {index + 1}/{len(df)}: {row['OBS']} ---")
        try:
            obs_id = str(row["OBS"]).split()[0]
            part_match = re.search(r"part(\d+)", str(row["OBS"]))
            if not part_match:
                print("  - No 'partN' in OBS field; skipping.")
                continue
            part = part_match.group(1)
            swe_name = f"{obs_id}.rawspec.{fil_suffix}.part{part.zfill(4)}.fil"
            irl_name = swe_name.replace(".rawspec.", ".bary.")

            swe_path, irl_path = swe_index.get(swe_name), irl_index.get(irl_name)
            if swe_path is None or irl_path is None:
                print(f"  - Missing file(s): SWE={swe_path} IRL={irl_path}; skipping.")
                continue

            slice_swe = get_slice_from_hit(swe_path, row["FREQ_SWE (MHz)"], frame_shape)
            irl_extraction = extract_windows(irl_path, row["FREQ_IRL (MHz)"], frame_shape, args.scan_channels)
            if slice_swe is None or irl_extraction is None:
                continue
            irl_windows, irl_offsets = irl_extraction

            img_swe = torch.from_numpy(preprocess_np(slice_swe)[None, None])
            imgs_irl = torch.stack(
                [torch.from_numpy(preprocess_np(w)[None]) for w in irl_windows]
            )
            batch = torch.cat([img_swe, imgs_irl]).to(device)

            with torch.no_grad():
                logits, z = model(batch)
                z_swe, z_irl = z[0:1], z[1:]
                distances = F.pairwise_distance(z_swe.expand_as(z_irl), z_irl).cpu().numpy()
                probs_mask = torch.sigmoid(logits)
                p_swe, p_irl = probs_mask[0:1], probs_mask[1:]
                intersection = (p_swe * p_irl).flatten(1).sum(dim=1)
                union = (p_swe + p_irl - p_swe * p_irl).flatten(1).sum(dim=1)
                agreements = (intersection / (union + 1e-6)).cpu().numpy()

            if pair_calibrator is not None:
                probabilities = np.asarray(pair_calibrator.predict_proba(distances, agreements))
            elif calibrator is not None:
                probabilities = np.asarray(calibrator.predict_proba(distances))
            else:
                margin = meta.get("hparams", {}).get("margin", 1.0)
                probabilities = np.clip(1.0 - distances / margin, 0.0, 1.0)

            best = int(np.argmax(probabilities))
            distance = float(distances[best])
            probability = float(probabilities[best])
            agreement = float(agreements[best])
            offset = int(irl_offsets[best])
            pred1 = p_swe[0, 0].cpu().numpy()
            pred2 = p_irl[best, 0].cpu().numpy()

            offset_note = f"  offset={offset:+d}ch" if args.scan_channels else ""
            print(f"    distance={distance:.4f}  agreement={agreement:.3f}  P(match)={probability:.3f}{offset_note}")
            record = row.to_dict()
            record["model_distance"] = distance
            record["mask_agreement"] = agreement
            record["p_match"] = probability
            record["freq_offset_channels"] = offset
            results.append(record)

            save_pair_figure(
                plot_dir / f"candidate_{index + 1}_{obs_id}_part{part}.png",
                preprocess_np(slice_swe),
                preprocess_np(irl_windows[best]),
                pred1,
                pred2,
                headline=(f"{obs_id} part{part} | SWE {row['FREQ_SWE (MHz)']:.4f} MHz "
                          f"vs IRL {row['FREQ_IRL (MHz)']:.4f} MHz (offset {offset:+d} ch)"),
                box_text=(f"Distance: {distance:.4f}\nMask IoU: {agreement:.3f}\n"
                          f"P(match): {probability:.1%}"),
                box_color="lightgreen" if probability > 0.5 else "lightcoral",
                titles=("Candidate 1 (SWE)", "Candidate 2 (IRL)"),
            )
        except Exception as exc:
            print(f"  - UNEXPECTED ERROR: {exc}; skipping.")
            continue

    if results:
        pd.DataFrame(results).to_csv(results_csv, index=False, float_format="%.6f")
        print(f"\nDone: {len(results)} candidates scored -> {results_csv}\nPlots -> {plot_dir}")
    else:
        print("\nNo candidates could be scored.")


if __name__ == "__main__":
    main()
