"""
Hyperparameter tuning script for the training process.

This script systematically iterates through a defined search space of
hyperparameters (alpha, margin, weight_factor), runs the `train.py` script for
each combination, parses the output reports, and generates a summary CSV and
heatmaps to visualize the performance of different parameter sets.
"""

import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# --- Hyperparameter Search Space ---
ALPHAS_TO_TEST = [0.5, 0.7, 0.9]
MARGINS_TO_TEST = [1.2, 1.5, 1.8]
WEIGHTS_TO_TEST = [50, 100, 200]

# --- Configuration ---
BASE_DIR = "training_runs"
TMP_DIR = "/datax2/szymon/ml_project/sandbox/script_form/torch_temp"

def parse_report(report_path: Path) -> dict:
    """
    Parses a training report.txt file to extract key performance metrics.

    Args:
        report_path: Path to the report.txt file.

    Returns:
        A dictionary containing the parsed metrics.
    """
    metrics = {
        "run_dir": report_path.parent.name,
        "separation_gap": None,
        "match_mean": None,
        "match_std": None,
        "mismatch_mean": None,
        "mismatch_std": None
    }
    if not report_path.exists():
        print(f"  - WARNING: Report file not found at {report_path}")
        return metrics

    with open(report_path, 'r') as f:
        content = f.read()

    sep_gap_match = re.search(r"Separation Gap\s*:\s*([\d.]+)", content)
    if sep_gap_match:
        metrics["separation_gap"] = float(sep_gap_match.group(1))

    match_dist_match = re.search(r"Match distances\s*:\s*μ=([\d.]+),\s*σ=([\d.]+)", content)
    if match_dist_match:
        metrics["match_mean"] = float(match_dist_match.group(1))
        metrics["match_std"] = float(match_dist_match.group(2))

    mismatch_dist_match = re.search(r"Mismatch distances\s*:\s*μ=([\d.]+),\s*σ=([\d.]+)", content)
    if mismatch_dist_match:
        metrics["mismatch_mean"] = float(mismatch_dist_match.group(1))
        metrics["mismatch_std"] = float(mismatch_dist_match.group(2))

    return metrics

def find_latest_run_dir(base_dir: str, run_id_prefix: str) -> Path | None:
    """Finds the most recently created directory matching a run ID prefix."""
    training_runs_dir = Path(base_dir)
    potential_dirs = [d for d in training_runs_dir.iterdir() if d.is_dir() and d.name.startswith(run_id_prefix)]
    if not potential_dirs:
        return None
    return max(potential_dirs, key=os.path.getctime)

def main():
    """Main hyperparameter tuning loop."""
    results_list = []
    start_time = datetime.now()
    total_runs = len(ALPHAS_TO_TEST) * len(MARGINS_TO_TEST) * len(WEIGHTS_TO_TEST)
    current_run = 0

    print("=" * 60)
    print(f"Starting Hyperparameter Tuning at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total runs to perform: {total_runs}")
    print(f"Alphas: {ALPHAS_TO_TEST}")
    print(f"Margins: {MARGINS_TO_TEST}")
    print(f"Weight Factors: {WEIGHTS_TO_TEST}")
    print("=" * 60)

    for weight_factor in WEIGHTS_TO_TEST:
        for alpha in ALPHAS_TO_TEST:
            for margin in MARGINS_TO_TEST:
                current_run += 1
                print(f"\n--- [{current_run}/{total_runs}] Run: W={weight_factor}, A={alpha:.2f}, M={margin:.2f} ---")

                command = [
                    "python", "train.py",
                    "--mode", "high_time",
                    "--alpha", str(alpha),
                    "--margin", str(margin),
                    "--weight_factor", str(weight_factor)
                ]

                try:
                    env = os.environ.copy()
                    env['TMPDIR'] = TMP_DIR

                    process = subprocess.run(command, check=True, capture_output=True, text=True, env=env)

                    run_id_line = next((line for line in process.stdout.split('\n') if "Automatically generated run ID" in line), None)
                    if not run_id_line:
                        print("  - ERROR: Could not determine run ID. Skipping.")
                        continue

                    run_id_prefix = run_id_line.split(': ')[-1].strip()
                    run_dir = find_latest_run_dir(BASE_DIR, run_id_prefix)
                    if not run_dir:
                        print(f"  - ERROR: Could not find run directory for {run_id_prefix}. Skipping.")
                        continue

                    print(f"  - Training complete. Results in: {run_dir.name}")

                    report_path = run_dir / "report.txt"
                    metrics = parse_report(report_path)
                    metrics['alpha'] = alpha
                    metrics['margin'] = margin
                    metrics['weight_factor'] = weight_factor
                    results_list.append(metrics)

                except subprocess.CalledProcessError as e:
                    print(f"  - TRAINING FAILED for W={weight_factor}, A={alpha:.2f}, M={margin:.2f}")
                    print(f"  - STDERR: {e.stderr}")
                    results_list.append({
                        'alpha': alpha,
                        'margin': margin,
                        'weight_factor': weight_factor,
                        'separation_gap': -1.0  # Mark as failed
                    })

    # --- Generate Final Reports ---
    print("\n" + "=" * 60)
    print("Tuning finished. Generating reports...")

    if not results_list:
        print("No results were collected. Exiting.")
        return

    df = pd.DataFrame(results_list)
    csv_path = f"tuning_results_{start_time.strftime('%Y%m%d-%H%M')}.csv"
    df.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"  - Detailed results saved to: {csv_path}")

    # Generate a set of heatmaps, one for each weight_factor
    output_dir = Path(f"heatmaps_{start_time.strftime('%Y%m%d-%H%M')}")
    output_dir.mkdir(exist_ok=True)

    for weight in df['weight_factor'].unique():
        sub_df = df[df['weight_factor'] == weight]
        if sub_df.empty:
            continue

        try:
            heatmap_df = sub_df.pivot(index='alpha', columns='margin', values='separation_gap')
            plt.figure(figsize=(10, 7))
            sns.heatmap(heatmap_df, annot=True, fmt=".4f", cmap="viridis", linewidths=.5, cbar_kws={'label': 'Separation Gap'})
            plt.title(f'Separation Gap for Weight Factor = {weight}', fontsize=16)
            plt.xlabel('Contrastive Margin', fontsize=12)
            plt.ylabel('Contrastive Alpha', fontsize=12)
            heatmap_path = output_dir / f"heatmap_weight_{weight}.png"
            plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  - Heatmap saved to: {heatmap_path}")
        except Exception as e:
            print(f"  - Could not generate heatmap for weight {weight}. Reason: {e}")

    # Find and print the best overall result
    best_run = df.loc[df['separation_gap'].idxmax()]
    print("\n--- Best Overall Result ---")
    print(best_run[['run_dir', 'alpha', 'margin', 'weight_factor', 'separation_gap']])

    end_time = datetime.now()
    print(f"\nTotal tuning time: {end_time - start_time}")
    print("=" * 60)

if __name__ == "__main__":
    main()