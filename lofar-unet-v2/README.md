# lofar-unet v2

Siamese U-Net pipeline for **two-site coincidence verification** of candidate
signals in LOFAR filterbank data: given two spectrogram slices (SWE and IRL
stations), decide whether they contain the *same* signal.

The model is trained on synthetic signals (setigen) injected into real — or
synthetic — radiometer noise. It has two heads:

- a **segmentation decoder** that predicts the per-pixel signal mask
  (ground truth is exact, because signals are injected), giving free saliency
  maps for candidate vetting, and
- a **projection head** producing an L2-normalised embedding; pair distance
  (∈ [0, 2]) is converted to a calibrated **P(match)** via Platt scaling.

## What changed vs. v1 (the scripts at the repo root)

| Area | v1 | v2 |
|---|---|---|
| Crash | `F.normalize` used, `torch.nn.functional` never imported | fixed |
| Decoder | sigmoid recon of z-scored data (unfittable) + `weight_factor` percentile hack | signal-mask segmentation (BCE + Dice); `weight_factor` gone |
| Labels | `empty_sky_match` flipped meaning between stages | label = 1 iff *same* signal in both frames, always |
| Negatives | random-easy only | + hard negatives (same class, perturbed geometry), annealed |
| Data RNG | forked workers produced identical samples | per-worker, per-epoch RNGs; fully seeded |
| Validation | eval on the training distribution, `EVAL_SAMPLES` bug | held-out frequency split, fixed val set, partial AUC for selection, operating points with confidence intervals at the end |
| Checkpoints | last-epoch bare `state_dict` | best-val-partial-AUC EMA weights + metadata (mode, shape, hparams, calibration) |
| Confidence | `max(0, 1 - d/margin)`, margin re-typed by the user | calibrated P(match) stored in the checkpoint |
| Tuning | grid search, subprocess + regex-scraping stdout | Optuna TPE + median pruning, in-process, resumable SQLite study |
| Portability | hard-coded `/datax2` paths | YAML config + automatic synthetic-background fallback, `--synthetic` |
| Extras | — | SNR curriculum, EMA weights, pair-consistent augmentations, tests |

## Install

Use Python 3.12 or 3.13 (on macOS avoid Python 3.14, which breaks astro
dependencies; `setuptools<81` is pinned in `pyproject.toml` for `blimpy 2.1.4`).

```bash
cd lofar-unet-v2
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest            # CPU-only, synthetic data, no LOFAR files needed
```

## Quick start (any machine, synthetic data)

```bash
python train.py --mode high_time --synthetic \
    --epochs-stage1 2 --epochs-stage2 2 --samples-per-epoch 64 \
    --n-val 64 --n-eval 128 --num-workers 0 \
    --runs-dir /tmp/lofar-smoke --run-id smoke

python inference.py --run /tmp/lofar-smoke/smoke_high_time \
    --scenario hard_negative --synthetic --output /tmp/lofar-smoke/inference.png
```

This checks that the pipeline runs without writing smoke outputs into
`training_runs/`. The model is barely trained and its P(match) is fitted on a
few dozen pairs, so the verdict printed by `inference.py` carries no meaning
at this scale.

## Cluster usage (real backgrounds)

Paths live in [configs/default.yaml](configs/default.yaml); on cluster nodes
pass `--config configs/cluster.yaml` so run outputs, `optuna.db`, and tuning
CSVs land in `/datax2/szymon/runs` outside the git checkout. If a filterbank
path exists it is used; otherwise the run falls back to synthetic noise with a
warning.

```bash
python train.py --config configs/cluster.yaml --mode high_time --alpha 0.5 --margin 1.0  # full training
python train.py --config configs/cluster.yaml --mode high_time --seeds 0 1 2             # one run per seed
python summarize.py --config configs/cluster.yaml                                        # mean and spread over seeds
python train.py --config configs/cluster.yaml --resume latest                            # continue an interrupted run
python tune.py --config configs/cluster.yaml --mode high_time --trials 25                # Optuna study (resumable)
python validate.py --config configs/cluster.yaml --run latest --candidates candidates.csv
```

`validate.py` and `inference.py` read mode, frame shape and calibration from
the checkpoint — no `--mode`/`--margin` to keep in sync.

`--resume` takes a run directory, run number, name prefix or `latest`. The run
continues with the settings saved in its `last.pt`, so no other training flag
is accepted with it. On CPU a resumed run reproduces the uninterrupted one
exactly (checked with `--num-workers 0`). With `--seeds`, an interrupted
sequence is continued by resuming the interrupted run and starting the
remaining seeds again.

## S/N definition

S/N is the matched-filter signal-to-noise ratio of the injected signal:
`sqrt(sum(signal**2)) / noise_std`, with `noise_std` the sigma-clipped standard
deviation of the frame before injection. One value therefore means the same
difficulty for every signal type and frame geometry. At S/N 20 a narrowband
line in `high_time` peaks at about 0.6 sigma per pixel (median over signal
widths), a 2-4 sample pulse at about 1.9 sigma.

Before generator version 2 the value was a per-pixel amplitude added on top of
the noise mean. On the synthetic backgrounds a nominal 1.5 was a matched-filter
S/N between about 20 and 140 depending on mode and signal type, so results
from those runs are not comparable with current ones. `metrics.json` records
`generator_version` and `snr_definition`, and `summarize.py` never averages
runs across generator versions.

## Training scheme

1. **Stage 1 — shared backgrounds**: both frames use the identical noise crop;
   the model learns signal geometry without background confounds.
2. **Stage 2 — independent backgrounds**: the target task; the hard-negative
   fraction ramps up and the projection head is briefly frozen.

Within each stage the injected S/N anneals from easy (40–150) to hard (6–60);
both ranges are provisional until the first campaign on real backgrounds. The
learning rate warms up linearly over the first epoch of a stage and then
follows a cosine, stepped per batch. Validation runs every epoch on a fixed,
frequency-held-out set (2,048 pairs by default) that is generated once, kept
in memory and scored from the embeddings alone (`UNet.embed`, no decoder); the
best checkpoint by val partial AUC (FPR <= 5%) is kept (EMA weights). Early
stopping applies in stage 2 and counts epochs from the start of that stage.

Pair cases: `same_signal` (label 1) / `signal_vs_empty`, `different_signals`,
`hard_negative`, `noise_vs_noise` (label 0).

## Evaluation

The final evaluation set has `n_eval` pairs, one fifth per pair case, so 80%
are mismatches. For each target false-positive rate (1e-2, 1e-3, 1e-4) one
distance threshold is set by all mismatches together. Reported at that
threshold:

- the fraction of matches recovered, overall and per S/N bin (completeness curve),
- the S/N at 50% and 90% completeness,
- the false-positive rate of each mismatch case.

A target is evaluated only if at least 10 false positives are expected at it,
which needs `n_eval` of 1,250 / 12,500 / 125,000 for the three rates. Smaller
evaluation sets report the target as not evaluated. AUC, partial AUC, recovered
fraction and the two S/N values carry 95% bootstrap intervals (200 replicates,
resampled within each pair case).

P(match) comes from logistic calibrators fitted on half of a class-balanced
subsample of the evaluation set; Brier score and expected calibration error
are measured on the other half. P(match) therefore assumes equal prior odds
of match and mismatch, and it is calibrated only over the S/N range of the
evaluation set. A calibrator fitted on a few dozen pairs (smoke runs) is not
usable.

## Run artifacts

Each run directory (`training_runs/run_N_..._mode/`) contains:
`model_<mode>.pt` (self-describing checkpoint), `metrics.json` (machine-readable:
settings, evaluation, and a manifest with the background identity, generator
version, git commit, package versions and machine), `history.jsonl` (one row
per epoch: losses, learning rate, validation scores, time spent waiting for
data and in the training step, pairs per second), `report.txt`,
`training_log.log`, and plots (loss curves, distance histogram, ROC on log-FPR
axis, GT-vs-predicted mask examples). While a run is training it also holds
`last.pt`, the state needed to resume; it is removed when the run completes.

## Layout

```
configs/default.yaml     environment overrides (paths, machine tuning)
src/lofar_unet/
  config.py              dataclass defaults + YAML/CLI merging
  data/                  backgrounds (real/synthetic), injections+masks, pair datasets
  models/unet.py         Siamese U-Net (segmentation + projection heads)
  losses.py              BCE+Dice segmentation, contrastive / InfoNCE embedding
  training/              engine (curriculum, EMA, early stop, resume), metrics, calibration
  checkpoint.py          metadata-rich save/load (weights_only) + run resolution + resume state
  reporting.py           plots, report.txt, metrics.json, run manifest
  summary.py             mean and spread of finished runs over seeds
train.py  tune.py  validate.py  inference.py  summarize.py    thin CLIs
tests/                   CPU-only pytest suite (synthetic data)
docs/                    PHD_ROADMAP.md (phased plan), RESEARCH_SPIKE.md (ideas and kill criteria)
```
