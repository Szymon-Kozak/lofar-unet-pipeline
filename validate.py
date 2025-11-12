"""
Validates candidate signal pairs using a trained model.

This script takes a CSV of candidate hits from two different sites (SWE and IRL),
locates the corresponding filterbank files, extracts data slices centered on the
hit frequencies, and runs them through a specified trained model to calculate a
match confidence score. Results and plots are saved to the model's run directory.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

import blimpy as bl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    from train import UNet, preprocess_np
except ImportError:
    print("FATAL ERROR: train.py not found. It must be in the same directory.")
    exit()

# --- Configuration ---
CONFIGS = {
    'high_freq': {'fil_suffix': '0000', 'frame_shape': (16, 1024)},
    'high_time': {'fil_suffix': '0001', 'frame_shape': (512, 128)},
    'mid_res':   {'fil_suffix': '0002', 'frame_shape': (256, 256)}
}
CANDIDATES_CSV = "candidates.csv"
SWE_DATA_ROOT = Path("/datax2/oto/split_filterbanks/")
IRL_DATA_ROOT = Path("/datax2/szymon/ml_project/sandbox/irish_data/")
TRAINING_DIR = Path("training_runs")

def find_file_path(root_dir: Path, filename: str) -> Path | None:
    """Robustly finds a file within a directory structure using `find`."""
    print(f"      - Searching for {filename} in {root_dir}...")
    command = f"find {root_dir} -name {filename}"
    try:
        proc = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        found_paths = proc.stdout.strip().split('\n')
        if found_paths and found_paths[0]:
            found_path = Path(found_paths[0])
            print(f"      - Found at: {found_path}")
            return found_path
        else:
            print(f"      - ERROR: File not found in {root_dir}.")
            return None
    except subprocess.CalledProcessError:
        print(f"      - ERROR: File not found or error during search in {root_dir}.")
        return None

def get_slice_from_hit(fil_path: Path, center_freq_mhz: float, frame_shape: tuple) -> np.ndarray | None:
    """Extracts a data slice from a filterbank file, centered on a given frequency."""
    try:
        wf = bl.Waterfall(str(fil_path))
        closest_chan_idx = wf.index_of(center_freq_mhz)

        t_steps, f_chans = frame_shape

        f_start = closest_chan_idx - (f_chans // 2)
        f_end = f_start + f_chans

        if f_start < 0 or f_end > wf.n_channels_in_file:
            print(f"      - WARNING: Hit at {center_freq_mhz} MHz is too close to the edge. Cannot extract slice.")
            return None

        if wf.n_ints_in_file < t_steps:
            # Pad with zeros if the time dimension is too short
            data_slice_unpadded = wf.data[:, 0, f_start:f_end]
            padding = np.zeros((t_steps - wf.n_ints_in_file, f_chans), dtype=data_slice_unpadded.dtype)
            return np.vstack((data_slice_unpadded, padding))
        else:
            t_mid = wf.n_ints_in_file // 2
            t_start = t_mid - (t_steps // 2)
            t_end = t_start + t_steps
            return wf.data[t_start:t_end, 0, f_start:f_end]

    except Exception as e:
        print(f"      - ERROR: Failed to get slice from {fil_path}. Reason: {e}")
        return None

def save_plot(slice1: np.ndarray, slice2: np.ndarray, distance: float, confidence: float, output_path: Path, title: str):
    """Saves a comparison plot of the two candidate slices."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle(title, fontsize=14, y=0.99)

    ax1.imshow(slice1, aspect='auto', origin='lower', cmap='viridis')
    ax1.set_title("Candidate 1 (SWE)")
    ax2.imshow(slice2, aspect='auto', origin='lower', cmap='viridis')
    ax2.set_title("Candidate 2 (IRL)")

    for ax in (ax1, ax2):
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Time")
        ax.set_xticks([])
        ax.set_yticks([])

    color = 'lightgreen' if confidence > 50 else 'lightcoral'
    props = dict(boxstyle='round', facecolor=color, alpha=0.8)
    fig.text(0.5, 0.45, f"Distance: {distance:.4f}\nConfidence: {confidence:.1f}%",
             transform=fig.transFigure, fontsize=14, va='center', ha='center',
             bbox=props, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path)
    plt.close(fig)

def main(args):
    """Main validation function."""
    plt.style.use('dark_background')
    config = CONFIGS[args.mode]
    frame_shape, fil_suffix = config['frame_shape'], config['fil_suffix']

    # Find the specified training run directory
    run_number_str = f"run_{args.run_number}_"
    potential_matches = [d for d in TRAINING_DIR.iterdir() if d.is_dir() and run_number_str in d.name and d.name.endswith(f"_{args.mode}")]
    if not potential_matches:
        print(f"FATAL ERROR: No run found for run number '{args.run_number}' and mode '{args.mode}'.")
        return

    resolved_dir = sorted(potential_matches, key=os.path.getctime, reverse=True)[0]
    model_path = resolved_dir / f"model_{args.mode}.pth"
    if not model_path.exists():
        print(f"FATAL ERROR: Model file not found at '{model_path}'")
        return

    # Prepare output directories and files
    PLOT_DIR = resolved_dir / f"validation_plots_{Path(CANDIDATES_CSV).stem}"
    PLOT_DIR.mkdir(exist_ok=True)
    RESULTS_CSV = resolved_dir / f"validation_results_{Path(CANDIDATES_CSV).stem}.csv"

    print(f"--- Loading Model ---\nMode: {args.mode}, Run Directory: {resolved_dir.name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")

    try:
        df_candidates = pd.read_csv(CANDIDATES_CSV)
    except FileNotFoundError:
        print(f"FATAL ERROR: {CANDIDATES_CSV} not found.")
        return

    results = []
    for index, row in df_candidates.iterrows():
        print(f"\n--- Validating Candidate {index+1}/{len(df_candidates)}: {row['OBS']} ---")
        try:
            obs_id = row['OBS'].split()[0]
            part_num_str = re.search(r'part(\d+)', row['OBS']).group(1)
            filename = f"{obs_id}.rawspec.{fil_suffix}.part{part_num_str.zfill(4)}.fil"

            swe_fil_path = find_file_path(SWE_DATA_ROOT, filename)
            irl_fil_path = find_file_path(IRL_DATA_ROOT, filename.replace(".rawspec.", ".bary."))

            if swe_fil_path is None or irl_fil_path is None:
                print("  - Skipping candidate, couldn't find one or both files.")
                continue

            slice_swe = get_slice_from_hit(swe_fil_path, row['FREQ_SWE (MHz)'], frame_shape)
            slice_irl = get_slice_from_hit(irl_fil_path, row['FREQ_IRL (MHz)'], frame_shape)
            if slice_swe is None or slice_irl is None:
                print("  - Skipping candidate due to slice extraction error.")
                continue

            img_swe = torch.from_numpy(preprocess_np(slice_swe)[None, None, ...]).to(device)
            img_irl = torch.from_numpy(preprocess_np(slice_irl)[None, None, ...]).to(device)

            with torch.no_grad():
                _, z1 = model(img_swe)
                _, z2 = model(img_irl)

            distance = F.pairwise_distance(z1, z2).item()
            confidence = max(0, 1 - (distance / args.margin)) * 100
            print(f"    RESULT: Distance={distance:.4f}, Confidence={confidence:.1f}%")

            result_row = row.to_dict()
            result_row['model_distance'] = distance
            result_row['model_confidence'] = confidence
            results.append(result_row)

            plot_title = f"Validation: {obs_id} part{part_num_str}\nFreq SWE: {row['FREQ_SWE (MHz)']:.4f} | Freq IRL: {row['FREQ_IRL (MHz)']:.4f}"
            plot_path = PLOT_DIR / f"candidate_{index+1}_{obs_id}_part{part_num_str}.png"
            save_plot(slice_swe, slice_irl, distance, confidence, plot_path, plot_title)

        except Exception as e:
            print(f"  - UNEXPECTED ERROR: {e}. Skipping.")
            continue

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_CSV, index=False, float_format='%.6f')
    print(f"\nValidation complete. Results saved to {RESULTS_CSV}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate candidate hits using a trained detector model.")
    parser.add_argument('--mode', type=str, required=True, choices=CONFIGS.keys(), help='Model mode to use for validation.')
    parser.add_argument('--run_number', type=int, required=True, help='The number of the training run to use.')
    parser.add_argument('--margin', type=float, required=True, help='The margin the specified model was trained with.')
    args = parser.parse_args()
    main(args)