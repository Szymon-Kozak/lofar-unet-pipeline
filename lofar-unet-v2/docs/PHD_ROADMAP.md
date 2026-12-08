# Roadmap: two-site verifier as a PhD project, with LFT3 in view

Status: 2026-11-15. Phase 0 is implemented in this repository. Phases 1 to 6
are planned. Each planned item states a hypothesis, the cheapest experiment
that tests it, a kill criterion and where it touches the code, in the format of
[RESEARCH_SPIKE.md](RESEARCH_SPIKE.md).

No result on real LOFAR backgrounds exists yet. Every run so far used synthetic
noise at smoke scale and checks that the pipeline works. None of them says how
well the model detects anything.

Order of work: fix what is measured, use the two-station archive for realistic
data and false-alarm estimates, scale training, then change the model where
measurements show a gap.

---

## 1. Where the pipeline stood before Phase 0

Findings from reading and running the code. Items 1.1 and 1.5 to 1.7 are fixed
by Phase 0; the rest are inputs to later phases.

### 1.1 Injected S/N was higher than its label
`inject_signal` set `level = noise_mean + noise_std * snr`, and setigen adds
`level` to the data. The injected peak was therefore
`(noise_mean / noise_std + snr)` sigma per pixel. Measured on the synthetic
backgrounds (20 draws per cell, nominal S/N 1.5, the hardest value trained on):

| Mode | Signal type | Peak excess (sigma/pixel) | Matched-filter S/N, median (min to max) |
|---|---|---|---|
| high_time | drifting_narrowband | 3.67 | 128.5 (84 to 222) |
| high_time | frb_pulse | 3.67 | 39.3 (32 to 46) |
| high_time | blob | 3.67 | 141.5 (86 to 191) |
| mid_res | drifting_narrowband | 3.67 | 90.7 (55 to 157) |
| mid_res | frb_pulse | 3.67 | 55.6 (45 to 65) |
| mid_res | blob | 3.67 | 140.5 (85 to 188) |
| high_freq | drifting_narrowband | 3.68 | 22.8 (13 to 39) |
| high_freq | frb_pulse | 3.68 | 111.2 (90 to 129) |
| high_freq | blob | 3.68 | 55.1 (33 to 85) |

The synthetic noise has mean/std of about 2.2, which is where the +2.2 sigma
comes from. On real data the offset depends on how many spectra each pixel
averages. setigen's own model uses `4 * round(df * dt)` chi-squared degrees of
freedom (two polarisations), which for the configured resolutions gives
mean/std of about 10 (high_time, high_freq) and 7 (mid_res). If the real files
behave like that, a nominal 1.5 on real backgrounds was 9 to 12 sigma per
pixel, and synthetic and real runs differed in difficulty for this reason
alone. This expectation has not been checked against a real file.

### 1.2 Training runs are small
The default run is 45 epochs of 1,024 pairs: about 46,000 pairs and 1,440
optimiser steps.

### 1.3 Pairs are unrealistic
A `same_signal` pair has identical geometry and S/N at both sites. Both frames
are crops of one station's file. Validation is a frequency split of that file.
Hard negatives shift the signal by 3 to 19 channels, so offsets of 1 or 2
channels are undefined. A drift of 0.5 Hz/s moves a signal by less than 0.1
channel across a `high_time` frame (366 Hz channels, 72 s), so drift carries no
information in that mode.

### 1.4 Model shape
`UNet` has 3,894,689 parameters; the projection MLP holds 2,622,976 of them
(67%). One frame costs 8.5 GMACs in `high_time` and `mid_res` and 2.1 in
`high_freq`; the decoder accounts for 68% of that in every mode. Three
isotropic poolings leave 2 time bins at the bottleneck of a `high_freq` frame
(16 x 1024). The architecture is fixed in code (`UNet()` takes no settings from
the config).

### 1.5 Low false-positive rates could not be measured
The evaluation set had 1,024 mismatches, the checkpoint was selected on AUC
over 384 pairs, and per-S/N-bin metrics used a separate threshold in each bin.
The calibrators were fitted on the whole evaluation set and their quality was
not measured.

### 1.6 Three defects in the loop and the loss
- `info_nce_loss` never compared the two frames of a label-0 pair, so hard
  negatives had no effect under `--loss infonce`.
- `epochs_since_best` carried over from stage 1 into stage 2, so a plateau at
  the end of stage 1 could stop stage 2 at its first epoch without improvement.
- The cosine schedule gave no warm-up at `warmup_epochs=1`, and the learning
  rate changed once per epoch.

### 1.7 No run records
No resume, one seed per run and no confidence intervals. `metrics.json` held
the hyperparameters and the name of the background, but not the code version,
the machine or anything that identifies the background file.

---

## 2. Phase 0: foundations (implemented)

| Change | Where |
|---|---|
| S/N is the matched-filter value `sqrt(sum(signal**2)) / noise_std`; injection reaches the requested value to rounding error | `inject_signal` in [injections.py](../src/lofar_unet/data/injections.py) |
| Ground-truth mask is the signal footprint above 10% of its own peak, independent of S/N | same, `mask_peak_fraction` in [config.py](../src/lofar_unet/config.py) |
| Curriculum and evaluation ranges in the new units: easy 40 to 150, hard 6 to 60 (provisional) | `TrainConfig` |
| Learning rate: linear warm-up then cosine, per optimiser step | `_warmup_cosine` in [engine.py](../src/lofar_unet/training/engine.py) |
| Patience counts epochs within a stage | `_run` in engine.py |
| InfoNCE: a matched pair also competes against the in-pair similarity of every label-0 pair | `info_nce_loss` in [losses.py](../src/lofar_unet/losses.py) |
| Model selection and the Optuna objective use partial AUC over FPR <= 5% | [metrics.py](../src/lofar_unet/training/metrics.py), [tune.py](../tune.py) |
| Final evaluation: 80% mismatches; one global threshold per target FPR (1e-2, 1e-3, 1e-4); recovered fraction, completeness curve, S/N at 50% and 90% completeness, false-positive rate per mismatch case; a target is evaluated only with at least 10 expected false positives; 95% bootstrap intervals resampled within pair case | `evaluation_summary` in metrics.py, `EVAL_QUOTAS` in [datasets.py](../src/lofar_unet/data/datasets.py) |
| Calibrators fitted on half of a class-balanced subsample, Brier score and ECE on the other half | `fit_and_score` in [calibration.py](../src/lofar_unet/training/calibration.py) |
| Validation set (2,048 pairs) generated once, held in memory as float16 and scored from embeddings only, without the decoder | `_cache_pairs` and `_validation_distances` in engine.py, `UNet.embed` in [unet.py](../src/lofar_unet/models/unet.py) |
| `history.jsonl` per epoch with data time, step time and pairs per second; manifest in `metrics.json` | engine.py, `run_manifest` in [reporting.py](../src/lofar_unet/reporting.py) |
| Resume from `last.pt`; `--seeds`; table of mean and spread over seeds | `resume` in engine.py, [train.py](../train.py), [summarize.py](../summarize.py) |

Checks made on this laptop (Apple silicon, synthetic backgrounds):

- Injected S/N equals the request to rounding error (relative error below
  1e-15) for all three signal types in all three modes.
- A CPU run interrupted at the start of stage 2 and resumed gives the same
  per-epoch losses, validation scores and final metrics as the uninterrupted
  run, to the last digit.
- The tests fail when optimiser or scheduler state is not restored, when the
  patience counter is not reset, and with the old InfoNCE.
- Pair generation takes about 10 ms per pair in one process (9 to 12 ms
  across epochs of 512 `high_time` pairs). On the laptop GPU the training step
  takes about four times as long as generation, so generation is not the
  limit here; a CUDA card will change that ratio. With data-loader workers,
  macOS adds about 13 s of start-up per loader; this does not apply to Linux.
- One run exercised the whole evaluation: `high_time`, 12 epochs of 512 pairs
  (8.5 minutes), 2,560 evaluation pairs, one seed. At a false-positive rate of
  1e-2 it recovered 0.65 [0.57, 0.71] of the matches, with 50% completeness at
  S/N 20.8 [16.8, 23.9] and completeness rising from 0.00 in the faintest bin
  to 0.98 in the brightest. Hard negatives had the highest false-positive rate
  (0.027, against 0.010 for different signals and 0.002 for noise pairs). The
  two-feature verifier recovered 0.650 against 0.648 for distance alone. The
  rates 1e-3 and 1e-4 were reported as not evaluated. These numbers show that
  the harness works and that the S/N range brackets the 50% point on synthetic
  noise. They are not a statement about detection performance.
- With the model from that run, the validation partial AUC has a sampling
  standard deviation of 0.025 at 384 pairs (the old validation size), 0.014 at
  1,024, 0.010 at 2,048 and about 0.006 at 4,096 (a lower bound; the pool of
  pairs was small). A balanced class mix was less noisy than an 80% mismatch
  mix at every size. Epoch-to-epoch changes late in that run were 0.005 to
  0.015, which is why the default is 2,048 pairs.
- Embedding-only inference took 131 ms for 32 pairs on the laptop GPU, the
  full forward pass 355 ms. Scoring 2,048 validation pairs this way takes
  about 8 s, against about 53 s for an epoch of 1,024 training pairs.

What the new S/N means per pixel, measured (median over signal widths):

| Mode | Signal type | Peak at S/N 6 | at S/N 20 | at S/N 60 |
|---|---|---|---|---|
| high_time | drifting_narrowband | 0.17 | 0.57 | 1.71 |
| high_time | frb_pulse | 0.56 | 1.86 | 5.58 |
| mid_res | drifting_narrowband | 0.24 | 0.81 | 2.42 |
| high_freq | drifting_narrowband | 0.97 | 3.23 | 9.69 |
| high_freq | frb_pulse | 0.20 | 0.66 | 1.97 |

Values are in units of the noise standard deviation. A narrowband line in
`high_time` at S/N 20 peaks below one noise standard deviation in every
pixel; the model has to integrate along it.

Consequences to keep in mind:

- Results from runs made before generator version 2 are not comparable with
  current ones. `summarize.py` keeps them in separate groups.
- P(match) assumes equal prior odds and is calibrated over the evaluated S/N
  range only. A smoke checkpoint whose calibrator was fitted on 12 pairs gave a
  matching pair at S/N 104 a P(match) of 0.0%; its held-out ECE was 0.25.
- The S/N ranges are a first guess. They should bracket the S/N at 50%
  completeness with room on both sides; adjust them after the first real-data
  runs.

---

## 3. Measurement rules

These apply to every later item.

1. Headline numbers are the S/N at 50% completeness and the recovered fraction
   at a stated false-positive rate, with intervals, on held-out data. AUC is
   kept in the log for continuity.
2. A false-positive rate is quoted only when the evaluation set resolves it
   (1,250 / 12,500 / 125,000 evaluation pairs for 1e-2 / 1e-3 / 1e-4).
3. A false-positive rate on injected data depends on the mix of mismatch
   cases. The rate that matters for a search comes from real data (Phase 3,
   time slides).
4. Every comparison uses at least three seeds, and a difference counts when it
   exceeds the spread between seeds.
5. An item is kept if it improves one of the headline numbers on held-out real
   observations or lowers the false-alarm rate measured on time slides.
   Otherwise it is dropped.

---

## 4. Phase 1: baseline campaign (needs the cluster and real backgrounds)

### 4.1 Reference detectors on the same evaluation sets
- Hypothesis: the network recovers fainter pairs than classical detection at
  each site followed by hit matching.
- Experiment: score the evaluation pairs with (a) shift-and-sum deDoppler per
  frame plus matching of hits in frequency and drift, (b) a boxcar in time for
  pulses and blobs, (c) normalised cross-correlation over +-k channels as a
  floor. Feed the scores through `evaluation_summary`.
- Kill criterion: none; this is the yardstick. If the network does not beat
  (a) at equal false-positive rate, the faint-signal item of Phase 4
  (section 7, item 3) moves to the front.
- Code: a new module next to [metrics.py](../src/lofar_unet/training/metrics.py).

### 4.2 Run matrix
Mode x {real, synthetic backgrounds} x {contrastive, infonce}, three seeds
each (`--seeds 0 1 2`), plus training on one background type and evaluating on
the other. One Optuna study per mode.

### 4.3 Outputs
A table per mode of S/N at 50% completeness and recovered fraction at FPR
1e-3, network against reference detectors; completeness curves; the share of
time spent waiting for data per GPU type (`data_time_s` and `step_time_s` in
`history.jsonl`); final S/N ranges. The measured noise mean/std of the real
files, to settle the expectation in 1.1.

---

## 5. Phase 2: efficiency (in parallel with Phase 1)

Compute available: mixed GPUs from an RTX 2080 upward, up to four per node.
An 8 GB card is the floor to design for.

1. Cheapest first: more workers; persistent workers (derive the curriculum
   state from the sample index so workers need not restart every epoch);
   median/MAD for the noise estimate in place of astropy sigma clipping;
   `cudnn.benchmark`, `channels_last`, `--compile`.
2. If waiting for data is still above about a third of the step time: a batched
   injector and preprocessing in torch on the GPU, fed by crops from
   memory-mapped files. setigen stays the reference and generates the
   evaluation sets; the two generators are compared statistically. Kill
   criterion: no gain in pairs per second on the slowest GPU type in use.
3. Use extra GPUs for seeds and Optuna trials, one process each. Optuna's
   journal file storage is safer than SQLite on a shared filesystem. Multi-GPU
   training of a single run waits until a single run is the bottleneck.
4. On 8 GB cards, find the largest batch with mixed precision. If the
   contrastive loss needs more negatives than fit, add a queue of past
   embeddings.
5. A short proxy configuration for sweeps, accepted when its ranking of about
   eight configurations matches full runs.
6. Learning curve: S/N at 50% completeness against pairs seen, from 46,000 to
   millions. Stop scaling where it flattens.

---

## 6. Phase 3: data realism and real-data evidence

The archive holds tens of simultaneous two-station observations over several
dates and targets. This phase is expected to matter most, because it replaces
the one-file, one-station setup of 1.3.

### 6.1 Observation manifest and splits
List every observation (date, target, station, product, file hash). Split
train, validation and test by observation. Read windows or memory-map the
files; the current loader reads a whole file into memory.
Code: [backgrounds.py](../src/lofar_unet/data/backgrounds.py).

### 6.2 Frames from two stations
Frame 1 from the Swedish file, frame 2 from the Irish file of the same
observation, part and frequency. The pairing logic exists in
[validate.py](../validate.py).
- Hypothesis: a model trained on true two-station backgrounds has a lower
  false-alarm rate on real pairs than one trained on single-station crops.
- Kill criterion: no difference on time slides (6.5).

### 6.3 Site model for matching signals
Give the second site a frequency offset, a small drift difference, an
amplitude ratio, partly independent fading and a time offset. Take the
tolerance for "same signal" from the offsets `validate.py --scan-channels`
finds on real candidate pairs. Hard negatives start just outside that
tolerance, with a band in between that is used for neither label.
Code: `perturb_params` and `build_pair`.

### 6.4 Signal families
Add setigen's curved and sinusoidal paths, random-walk (RFI-like) paths, pulsed
and scintillated intensity, broadened lines. Set ranges per mode in physical
units and check that each parameter is visible at that resolution. Hold some
families out of training as a test of unseen morphology.

### 6.5 Real negatives: time slides
Pair station A at time t with station B at t + delta, or with another
frequency block. No astronomical signal can match across the slide, so every
match the model reports is a false alarm. This gives a false-alarm rate on
real data at large N and a supply of hard negatives. Single-site hits serve
the same purpose (spike item 2.4).

### 6.6 Real positives
Pulsar pulses seen at both stations, if they are visible at these time
resolutions (B1508+55 is the configured target). Common-view transmitters as a
sanity set. Otherwise injection and recovery on held-out observations at the
false-alarm rate fixed by time slides. From here on the headline metric is
completeness against S/N on held-out real observations at that rate.

### 6.7 Sim-to-real diagnostics
The transfer matrix from 4.2, and a two-sample test between embeddings of
synthetic and real backgrounds.

---

## 7. Phase 4: model, objective, training strategy

Each item is judged by the rules in section 3.

1. Architecture as configuration (widths, depth, pooling pattern, latent size,
   input channels), stored in the checkpoint. Needed before any of the items
   below can be compared. Code: [unet.py](../src/lofar_unet/models/unet.py),
   `load_checkpoint`.
2. Per-mode downsampling. Hypothesis: pooling only along frequency in
   `high_freq`, and mostly along time in `high_time`, lowers the S/N at 50%
   completeness. Kill: no change beyond seed spread.
3. Faint signals. A one-channel line at S/N 10 in `high_time` is about 0.4
   sigma per pixel. Hypothesis: the receptive field (about 68 pixels at the
   bottleneck) limits sensitivity to long lines. Experiments: strip or dilated
   kernels along time; a deDoppler plane as an extra input channel. Kill: no
   gain over the deDoppler reference of 4.1 at equal false-positive rate.
4. Pair head. Correlate the two feature maps over +-k channel shifts and feed
   a small convolutional head trained with BCE. It replaces the offset scan at
   inference and returns the offset. Cross-attention (spike 2.3) is the
   alternative. The embedding stays for retrieval. Kill: under one point of
   recovered fraction at FPR 1e-3 over the embedding distance.
5. Auxiliary outputs from the injection ground truth: drift, inter-site
   offset, S/N, signal class.
6. One model for the three resolutions (conditioning on resolution, or fusing
   three embeddings).
7. Training strategy ablations: no curriculum, the current one, S/N sampled
   where errors are; whether stage 1 is needed; whether the S/N restart at
   stage 2 helps; hard-negative distance tied to the tolerance of 6.3;
   in-batch mining; losses aimed at low false-positive rates.
8. Seed ensembles, and a conformal threshold calibrated on time slides so a
   stated false-alarm rate holds (spike 2.5).
9. Multi-objective search: S/N at 50% completeness against inference cost
   (parameters, operations, latency).

---

## 8. Phase 5: areas to explore

One or two of these can become thesis chapters. They start after Phase 3.

- Self-supervised pretraining on the unlabelled two-station archive (masked
  spectrogram modelling), judged by the time-slide false-alarm rate at matched
  compute. Risk: reconstruction objectives ignore signals below the noise.
- The token track of the spike document (T0 to T3). A second use: tokens as a
  lossy downlink format, scored by completeness after compression per bit.
- Open-set scoring: flag signals unlike any simulated family, tested on the
  families held out in 6.4.
- Multi-view verification: a shared encoder with a head over N stations, beams
  or polarisations.
- Distance to the matched filter, by signal class and mode.
- Cost-aware students: distillation, int8, tolerance to bit flips.

---

## 9. Phase 6: LFT3

Kept in view. No hardware work is planned yet, and the on-board ML task is not
defined by the mission.

### 9.1 Constraints from the mission paper
From DeBoer et al., arXiv:2607.25762 (the PDF in the repository root):

- Science payload 100 kg; 100 W by day, 20 W at night; nominal operation 20
  weeks.
- Downlink 100 GB per month through a relay orbiter, during lunar day.
  On-board storage 20 TB. The paper gives no uplink figure.
- Three spectrometers. Each has an FPGA (the PolarFire family is named via
  LuSEE-Night) running an 8-tap polyphase filterbank with 2,048 channels of
  50 kHz, a one-second ring buffer of raw samples and a simple outlier
  trigger, plus a small GPU enabled on demand (the Jetson AGX Orin family is
  under consideration) for zooming to about 10 Hz and for technosignature
  search. One spectrometer draws about 17 W; the GPU adds 20 to 50 W. The
  limit by day is thermal.
- Technosignature products at 10 Hz and 1 s, Stokes I, Q, U, V. Interference
  is rejected with simultaneous on and off beams (10 dual-polarisation UHF
  beams).
- Per lunar cycle: about 1.4e9 low-S/N events (about 580 per second) in the
  event catalogue, 10 seconds of baseband for downlink, and 255.6 GB of
  dynamic spectra before compression, which exceeds the budget.

### 9.2 Where training runs
It does not all have to run on the device.

- Data down is the costly direction. The current model is about 16 MB in
  float32 and 4 MB in int8. Whether weights can be sent up depends on the
  uplink and on mission rules, which the paper does not specify.
- Earth has no lunar backgrounds. This pipeline needs only backgrounds,
  because labels come from injections.
- Before launch: train on Earth with an instrument simulator, LOFAR data and
  LuSEE-Night spectra if they become available.
- On the device: inference, plus adaptation that needs no back-propagation
  (noise and bandpass statistics, interference masks, a score threshold set by
  the downlink budget).
- With Earth in the loop: downlink a small sample of backgrounds early,
  retrain, upload weights. Twenty weeks allow a few such rounds.
- Fine-tuning on the device is possible in principle, with on-board injections
  as labels. It costs power, a long run is exposed to radiation upsets, and
  the result is a model nobody on Earth has inspected. It would need a stored
  reference model to fall back to and an on-board test before a new model
  takes over.

### 9.3 Experiment that settles the question, with LOFAR data
Train on one station and deploy on the other with (a) no adaptation, (b)
statistics and threshold only, (c) fine-tuning of the head with local
injections, (d) full fine-tuning, (e) retraining on N megabytes of
"downlinked" backgrounds. Report S/N at 50% completeness and false-alarm rate
against energy and data spent. Depends on Phase 3.

### 9.4 Rules to follow during the LOFAR work
- Verification works from encoder and projection head (`UNet.embed`); the
  decoder and mask agreement are optional at inference.
- Student models use convolution, ReLU, pooling and normalisation that folds
  into the convolution. GroupNorm, transposed convolutions and attention stay
  in the teacher.
- Parameters, operations, latency and memory are recorded with every benchmark
  row.
- Preprocessing uses only the frame itself, so it runs on a stream.
- The instrument is described by configuration: resolution, band,
  polarisation channels.
- Scores are used as a ranking under a budget (the best K per cycle).

### 9.5 The second view on the Moon
LFT3 is one site. The second view can be another beam, the other polarisation,
a later epoch or an Earth station observing at the same time. For beams the
logic inverts: a signal in many beams is interference.

### 9.6 Questions for the LFT3 team
- How much can be uploaded, and can GPU software or models change after
  landing?
- What share of GPU time and power is available to ML?
- What does the GPU see: voltages or detected spectra, at which resolution,
  which Stokes parameters?
- How are baseband dumps selected, and how fast must a decision be, given the
  one-second ring buffer?
- How are stored weights protected against radiation?
- Is there a simulator or engineering-model data before launch? Is LuSEE-Night
  data accessible?

---

## 10. Thesis shape

1. Benchmark, false-alarm method and a verified baseline (Phases 0 and 1,
   time slides of section 6.5).
2. Two-station simulation and transfer to real data (Phase 3).
3. Sensitivity below one sigma per pixel, against the matched filter (Phase 4).
4. One exploration track (Phase 5).
5. On-board learning under a link budget (section 9.3 and cost-aware students).
