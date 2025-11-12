"""
Performs inference using a trained U-Net model.

This script loads a model's state_dict and runs it on a specified
data file to generate a match confidence score between two candidate signals.
It can simulate various signal scenarios for testing purposes.
"""

import argparse
import sys
import traceback
from pathlib import Path
import warnings

import blimpy as bl
import numpy as np
import setigen as stg
import torch
import torch.nn.functional as F
from astropy import units as u
from matplotlib import pyplot as plt

# Assuming train.py is in the same directory and contains model definitions.
from train import UNet

warnings.filterwarnings("ignore", message="The data is not contiguous.")

# --- Configuration ---
DATA_PATHS = {'high_time': '/datax2/projects/LOFTS/2024-10-09/B1508+55/B1508+55.rawspec.0001.fil'}
FRAME_SHAPES = {'high_time': (512, 128)}
TRAINING_DIR = Path("training_runs")

def preprocess_np(arr: np.ndarray) -> np.ndarray:
    """Normalizes a numpy array slice by subtracting the median and scaling by the standard deviation."""
    arr = arr.astype(np.float32)
    if arr.std() == 0:
        return arr
    arr = arr - np.median(arr, axis=1, keepdims=True)
    return arr / (arr.std() + 1e-6)

def get_real_slice(full_data: np.ndarray, tile_shape: tuple) -> np.ndarray:
    """Extracts a random 2D slice from a larger data array."""
    data_shape = full_data.shape
    if data_shape[0] < tile_shape[0] or data_shape[1] < tile_shape[1]:
        raise ValueError("Data shape is smaller than the required tile shape.")

    max_t_start = data_shape[0] - tile_shape[0]
    max_f_start = data_shape[1] - tile_shape[1]

    t_start = np.random.randint(0, max_t_start + 1)
    f_start = np.random.randint(0, max_f_start + 1)

    return full_data[t_start: t_start + tile_shape[0], f_start: f_start + tile_shape[1]]

def add_drifting_narrowband(frame: stg.Frame, **kwargs) -> dict:
    """Injects a synthetic drifting narrowband signal into a setigen frame."""
    noise_mean, noise_std = frame.get_noise_stats()
    signal_level = noise_mean + noise_std * np.random.uniform(5, 20)

    f_start = kwargs.get('f_start', frame.get_frequency(np.random.randint(int(0.2 * frame.fchans), int(0.8 * frame.fchans))))
    drift_rate = kwargs.get('drift_rate', np.random.uniform(-0.5, 0.5) * u.Hz / u.s)
    width_hz = frame.df * np.random.uniform(1, 10)

    frame.add_constant_signal(
        f_start=f_start,
        drift_rate=drift_rate,
        level=signal_level,
        width=width_hz,
        f_profile_type='gaussian'
    )
    return {'f_start': f_start, 'drift_rate': drift_rate}

def run_inference(args):
    """Main function to execute the model inference and visualization."""
    plt.style.use('dark_background')

    try:
        # Resolve the specific run directory from the provided prefix
        run_id_prefix = args.run_id
        mode_suffix = f"_{args.mode}"
        print(f"--- Resolving Run ID for prefix: '{run_id_prefix}', mode: '{args.mode}' ---")

        potential_matches = [d for d in TRAINING_DIR.iterdir() if d.is_dir() and d.name.startswith(run_id_prefix) and d.name.endswith(mode_suffix)]
        if not potential_matches:
            print(f"ERROR: No run found for prefix '{run_id_prefix}'.", file=sys.stderr)
            return

        resolved_dir = sorted(potential_matches, key=lambda x: x.name, reverse=True)[0]
        print(f"Found matching run. Using directory: '{resolved_dir.name}'")

        # Load and validate data
        data_path = Path(DATA_PATHS[args.mode])
        wf = bl.Waterfall(str(data_path))
        real_data = np.array(wf.data)

        if real_data.ndim == 3:
            real_data = real_data[:, 0, :]

        frame_shape = FRAME_SHAPES[args.mode]
        if real_data.shape[0] < frame_shape[0] or real_data.shape[1] < frame_shape[1]:
            print(f"ERROR: Data shape {real_data.shape} is smaller than required frame shape {frame_shape}.", file=sys.stderr)
            return

        # Prepare frames and inject signals based on the test case
        slice1 = get_real_slice(real_data, frame_shape)
        slice2 = get_real_slice(real_data, frame_shape)

        header = wf.header
        frame1 = stg.Frame.from_data(df=abs(header['foff']) * 1e6, dt=header['tsamp'], fch1=header['fch1'], ascending=(header['foff'] > 0), data=slice1)
        frame2 = stg.Frame.from_data(df=abs(header['foff']) * 1e6, dt=header['tsamp'], fch1=header['fch1'], ascending=(header['foff'] > 0), data=slice2)

        if args.signal_test_type == 'match_signal':
            params = add_drifting_narrowband(frame1)
            add_drifting_narrowband(frame2, **params)
            ground_truth_label = "Match (Same Signal)"
            expected_label_val = 1
        elif args.signal_test_type == 'mismatch_one_sided':
            add_drifting_narrowband(frame1)
            ground_truth_label = "Mismatch (Signal in 1, None in 2)"
            expected_label_val = 0
        elif args.signal_test_type == 'mismatch_different_signals':
            add_drifting_narrowband(frame1)
            add_drifting_narrowband(frame2)
            ground_truth_label = "Mismatch (Different Signals)"
            expected_label_val = 0
        elif args.signal_test_type == 'no_signal':
            ground_truth_label = "No Signal"
            expected_label_val = 0

        img1 = torch.from_numpy(preprocess_np(frame1.get_data())[None, None, ...])
        img2 = torch.from_numpy(preprocess_np(frame2.get_data())[None, None, ...])

        # Load model and run inference
        print("\n--- Running Inference ---")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = resolved_dir / f"model_{args.mode}.pth"

        if not model_path.exists():
            print(f"ERROR: Model file not found at '{model_path}'", file=sys.stderr)
            return

        model = UNet().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model weights from: {model_path}")
        model.eval()

        with torch.no_grad():
            _, z1 = model(img1.to(device))
            _, z2 = model(img2.to(device))

        distance = F.pairwise_distance(z1, z2).item()
        confidence = max(0, 1 - (distance / args.margin)) * 100

        print(f"\n--- RESULTS ---\nTest Case: {ground_truth_label}\nCalculated Distance: {distance:.4f}\nMatch Confidence: {confidence:.1f}%")

        # Plotting
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"Inference Result\nMode: '{args.mode}' | Test Case: {ground_truth_label}", fontsize=14)
        ax1.imshow(img1.squeeze().numpy(), aspect='auto', origin='lower', cmap='viridis')
        ax1.set_title("Candidate 1")
        ax2.imshow(img2.squeeze().numpy(), aspect='auto', origin='lower', cmap='viridis')
        ax2.set_title("Candidate 2")
        for ax in (ax1, ax2):
            ax.set_xlabel("Frequency")
            ax.set_ylabel("Time")
            ax.set_xticks([])
            ax.set_yticks([])

        is_match_confident = confidence > 50
        is_match_expected = expected_label_val == 1
        color = 'lightgreen' if is_match_confident == is_match_expected else 'lightcoral'

        props = dict(boxstyle='round', facecolor=color, alpha=0.8)
        fig.text(0.5, 0.5, f"Distance: {distance:.4f}\nConfidence: {confidence:.1f}%", transform=fig.transFigure, fontsize=16, va='center', ha='center', bbox=props, fontweight='bold')

        plt.tight_layout(rect=[0, 0.03, 1, 0.93])
        output_filename = 'inference_result.png'
        plt.savefig(output_filename)
        print(f"\nResult plot saved to '{output_filename}'")

    except Exception as e:
        print(f"\nAN ERROR OCCURRED: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a trained detector model.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--mode', type=str, default='high_time', choices=FRAME_SHAPES.keys(), help='Model mode to use.')
    parser.add_argument('--run_id', type=str, default='final_run', help='Run ID prefix (e.g., "final_run").')
    parser.add_argument(
        '--signal_test_type',
        type=str,
        default='mismatch_one_sided',
        choices=['no_signal', 'match_signal', 'mismatch_one_sided', 'mismatch_different_signals'],
        help='Type of signal scenario for the inference test.'
    )
    parser.add_argument('--margin', type=float, default=0.8, help='Contrastive margin the model was trained with.')

    args = parser.parse_args()
    run_inference(args)