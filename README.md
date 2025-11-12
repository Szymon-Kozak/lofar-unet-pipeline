# signal-unet-detector

U‑Net experiments for detecting signals in radio filterbank slices. Includes training, validation, tuning, and simple inference. Outputs are written to training_runs/ per run.

## Requirements
Python 3.10+ recommended

pip install torch numpy matplotlib pandas seaborn tqdm blimpy setigen astropy


## Scripts
- train.py — two‑stage training (simplified → realistic), saves model_{mode}.pth, plots, and report.txt.
- validate.py — loads a trained run, scores candidate pairs from candidates.csv, writes a CSV and plots.
- tune.py — grid search over alpha, margin, weight_factor; aggregates metrics and heatmaps.
- inference.py — compare two slices with a trained run, print distance/confidence, save a figure.

## Quick start
Train:
python train.py --mode high_time --alpha 0.1 --margin 0.8 --weight_factor 100

Validate:
python validate.py --mode high_time --run_number 1 --margin 0.8