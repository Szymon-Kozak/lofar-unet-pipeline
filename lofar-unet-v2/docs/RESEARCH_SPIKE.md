# Research spike — beyond pairwise embeddings, and "tokenizing what happened to a signal"

Status: proposal / experiment plan (2026-09-03). Each item states a hypothesis,
the cheapest experiment that could kill it, and where it plugs into the v2
codebase. Items marked *implemented* have shipped as measurement capabilities;
everything else is gated on cluster results.

Update 2026-11-15: S/N values in this document (1.5 to 10, bins 1.5/3/5/7/10)
are the nominal units used before generator version 2. S/N is now the
matched-filter value, and the evaluation described in Part 1 has changed:
`per_snr_bin` became a completeness curve at one global threshold, TPR@FPR=1%
became operating points with a power rule and confidence intervals, and model
selection uses partial AUC. See [PHD_ROADMAP.md](PHD_ROADMAP.md), which also
orders the items below into phases.

Guiding constraint: **we know nothing until the first GPU-cluster runs on real
backgrounds**. Everything below is therefore ordered by information gained per
GPU-hour, and Part 1 defines the measurements that all later ideas are judged
against.

---

## 1. First cluster campaign: establish ground truth about the baseline

> *Superseded by [PHD_ROADMAP.md](PHD_ROADMAP.md) Phases 0–1 (Sections 3–4): use matched-filter S/N, `snr50` / recovered fraction at powered FPR targets with 95% CIs, and `--seeds 0 1 2`.*

The v2 smoke numbers (AUC ≈ 0.97) are on synthetic noise and mean nothing for
the real task. The first campaign should produce the following, per mode:

1. **AUC-vs-SNR curve, not a single AUC.** A single AUC over SNR ∈ [1.5, 10] is
   dominated by easy samples. Bin the fixed eval set by injected SNR (ground
   truth is in the sample params) and report AUC / TPR@FPR=1% per bin. The
   scientifically interesting number is *the SNR at which TPR@FPR=1% drops
   below ~0.5* — that is the pipeline's detection threshold.
   *(implemented; since 2026-11-15 as `operating_points[].completeness` and
   `snr50` in metrics.json, at one global threshold per false-positive rate)*
2. **Synthetic→real transfer gap.** Train on synthetic, eval on real
   backgrounds (and vice versa). If the gap is large, everything we conclude
   locally is suspect and domain adaptation moves up the priority list.
3. **Per-case error breakdown.** Metrics reported separately per negative case
   (`hard_negative`, `different_signals`, `signal_vs_empty`, `noise_vs_noise`),
   each scored as match-vs-that-case discrimination. Hypothesis: hard
   negatives dominate the error budget; if not, the fancy ideas below matter
   less than raw sensitivity. *(implemented: `per_case` in metrics.json)*
4. **Loss ablation on real data**: `--loss contrastive` vs `--loss infonce`;
   one Optuna study per mode (`tune.py`, 25 trials, pruning makes this cheap).
5. **Throughput**: AMP is already enabled on CUDA; add `--compile`, raise
   `--batch-size` until GPU utilisation saturates, and raise `--num-workers`
   (Linux forks are cheap; the macOS caveats don't apply).

Concrete run matrix (per mode ≈ 4 runs + 1 study):

```
python train.py --mode high_time --compile                      # real bg
python train.py --mode high_time --compile --synthetic          # transfer ref
python train.py --mode high_time --compile --loss infonce
python tune.py  --mode high_time --trials 25
```

Deliverable: a table (mode × {AUC, TPR@FPR1%, threshold-SNR, per-case AUC})
that becomes the baseline every idea below must beat.

---

## 2. Near-term upgrades to the current formulation (ranked)

### 2.1 Two-feature verifier: embedding distance × mask agreement — *implemented*
The decoder already predicts a signal mask per site. For a true coincidence
the two masks should agree; for chance coincidences and RFI they shouldn't.
The soft-IoU between the two predicted masks is now computed per pair, a
two-feature logistic (`PairCalibrator` in
[calibration.py](../src/lofar_unet/training/calibration.py)) is fitted next to
the distance-only Platt scaling, and both land in the checkpoint. The
cross-fitted combined AUC/TPR is reported next to distance-only in
metrics.json, so the kill criterion is evaluated automatically on every run.
- Hypothesis: mask agreement rescues exactly the hard-negative cases where
  global embeddings blur nearby signals.
- Kill criterion: no TPR@FPR=1% gain over distance alone on the eval set.

### 2.2 Frequency-offset alignment scan — *implemented (validate.py `--scan-channels`)*
The IRL files are barycentre-shifted (`.bary.`); residual sub-channel offsets
between sites read as "different signal" to the model. `validate.py` can now
extract a wider IRL slice and scan it over ±k channels, score every offset in
one batch, and keep the best (the chosen offset is recorded in the results
CSV). Hard negatives already teach the model that big offsets are mismatches;
the scan removes the penalty for *small instrumental* offsets.
- Kill criterion: the best-offset distribution on real candidate pairs
  collapses at 0 → residual offsets don't exist and the scan is dead weight.

### 2.3 Cross-attention pair verifier — *medium cost, likely the biggest verification win*
The Siamese design scores pairs by distance between *independently* computed
vectors — all spatial correspondence between the two frames is discarded
before the comparison. Add a small pair head: bottleneck feature maps of both
frames (128 × T/8 × F/8 from `self.bottleneck` in
[unet.py](../src/lofar_unet/models/unet.py)) → 2–4 cross-attention blocks →
CLS → P(match), trained with BCE on the same pair stream. Keep the contrastive
embedding for cheap retrieval and use the pair head as a second-stage verifier
(retrieve-then-rerank, as in face verification).
- Hypothesis: large gain on `hard_negative` AUC, where "how do the two frames
  differ *spatially*" is the whole question.
- Kill criterion: ≤1 point TPR@FPR=1% over 2.1 at matched compute.

### 2.4 RFI-mined real negatives — *cheap data, needs the cluster*
Strong single-site-only detections in real data are near-guaranteed non-astro.
Mine them into a negative-pair pool mixed into stage 2 (a
`RealNegativeDataset` alongside `build_pair` in
[datasets.py](../src/lofar_unet/data/datasets.py)). This attacks the
synthetic→real gap where it hurts: the negative manifold.

### 2.5 SNR-stratified / conformal calibration — *cheap*
One global Platt fit is miscalibrated at threshold SNR. Fit per-SNR-bin
calibration, or wrap the score in a conformal layer to get a distribution-free
FPR guarantee — this is what an observatory actually wants from "confidence".

---

## 3. The tokenization idea, taken seriously

> *"a U-Net able to reconstruct a signal must understand it in an abstraction
> incomprehensible to humans … could that be tokenized — clusters/classes as a
> vocabulary, like NLP, where order and existence of specific semantic vocab
> means something — telling a story about what happened to a signal
> recording?"*

This is a real, well-trodden research direction with strong precedents, and —
crucially — **our synthetic pipeline gives us something the NLP/audio world
never had: perfect ground truth about what actually happened to every training
signal.** That turns "is the vocabulary meaningful?" from philosophy into a
measurement.

### 3.1 The analogy, made precise

| NLP | Signal pipeline |
|---|---|
| character / phoneme | one discrete code at one bottleneck cell (a local time-frequency "morpheme") |
| word | a run of codes = an *event*: drift segment, scintillation fade, RFI burst, dispersion sweep |
| sentence | the token sequence of one observation |
| grammar | transition statistics — which events can follow which |
| semantics | the mapping tokens → physical generative factors (drift rate, width, SNR, RFI class…) |
| paraphrase / translation | the *same* sky signal recorded at two sites: two retellings of one story with different site-specific "noise words" |
| plagiarism detection | **coincidence verification: do the two stories describe the same events?** |

The last row is the key reframing: two-site verification becomes *comparing
token sequences*, which is robust to exactly the nuisances that hurt vector
distances (offsets, per-site noise), because site-specific tokens can be
identified and discounted.

What physically "happens" to a signal and could become vocabulary: Doppler
drift from relative acceleration, interstellar/ionospheric scintillation
fades, dispersion sweeps and scattering tails (broadband), bandpass ripple,
multipath, RFI contamination classes, quantisation artefacts. Each is a
morphologically distinct time-frequency texture — plausible cluster targets.

### 3.2 Prior art map (what to imitate, what to avoid)

- **VQ-VAE / VQ-VAE-2** (van den Oord et al., 2017/2019): discrete codebook
  bottlenecks; the standard recipe (EMA codebook updates + commitment loss).
- **HuBERT** (Hsu et al., 2021): vocabulary via *offline k-means on features*,
  then masked prediction of the pseudo-tokens; iterate. Important precedent:
  the vocabulary does **not** need to be learned end-to-end to be useful.
- **AudioLM** (Borsos et al., 2022) / **EnCodec, SoundStream**: language models
  over audio tokens generate coherent continuations — token sequences really
  do carry the "story" of a recording. The semantic vs acoustic token split
  maps nicely onto our intrinsic-signal vs site-noise split.
- **Chronos** (Ansari et al., 2024) / **TOTEM** (2024): time series → tokens →
  transformer works even with naive quantisation.
- **MAE/BEiT-style masked modeling**: the natural pretraining on unlabeled
  real filterbanks once a tokenizer exists.
- **SETI precedent**: Ma et al. (2023) used a (β-)VAE + classifier to re-mine
  Green Bank archives and surfaced new signals of interest — continuous
  latents, no sequence structure. Tokenization + sequence modeling is the
  natural next step nobody has published for technosignatures.

### 3.3 Staged plan, cheapest-first

**T0 — Probe the existing model (zero training, hours of work).**
Take the trained v2 encoder; harvest bottleneck feature columns (one per
time-step: 128 × F/8 pooled over frequency) from ~50k synthetic frames with
logged generative params; k-means with K ∈ {64, 256, 1024}. Measure **mutual
information between cluster id and each generative factor** (signal_type,
drift bin, SNR bin, width bin, RFI-present) plus cluster purity; visualise
cluster prototypes (average input patch per cluster).
- Decision gate: if no cluster aligns with any factor beyond chance, the
  current representation isn't token-ready → tokenization work moves *after*
  2.3 (a better encoder). If clusters do align — proceed, and we already have
  a labelled prototype sheet: a first human-readable "vocabulary poster".

**T1 — VQ bottleneck inside the U-Net (small model change).**
Insert a VQ layer (K ≈ 512, EMA codebook updates, commitment β ≈ 0.25) between
`self.bottleneck` and the two heads; the segmentation and contrastive losses
stay as-is, so tokens are forced to retain both *where the signal is* and
*what distinguishes signals*. Track codebook perplexity/usage (collapse
detector) and the AUC delta vs baseline.
- Decision gate: AUC drop > 1–2 points at matched compute → keep VQ as an
  *auxiliary* head (quantise a copy, don't gate the main path), or fall back
  to HuBERT-style offline k-means tokens (T0 output), which cannot hurt the
  detector at all.

**T2 — Sequence model over tokens = the "story" (the fun one).**
Serialize each observation as its time-ordered token sequence (T/8 tokens per
frame, or per-column tokens from T0). Train a small transformer LM (~10–20M
params) on *millions of synthetic sequences* (free: generation is on-the-fly)
plus real background sequences. Three products fall out:
1. **Storytelling**: label each token by its dominant generative factor from
   the T0/T1 MI analysis, and any observation decodes into a literal event
   sequence — *"carrier appears → drifts +0.3 Hz/s → 40 s fade → broadband
   burst (site-local)"* — with per-token uncertainty. This is the user-facing
   "what happened to the recording" narrative.
2. **Anomaly score for SETI mining**: sequence NLL under the LM ranks *weird
   stories*. Arguably the bigger prize than verification — a principled
   interestingness ranking over archival data.
3. **Two-site verification v3**: align the two sites' token sequences
   (Needleman–Wunsch / soft-DTW over code embeddings); score = alignment
   quality computed over *intrinsic* tokens only (tokens whose MI is with
   signal factors, not site/RFI factors). Compare against 2.3 on the same
   eval bins.

**T3 — Masked-token pretraining on real archives (stretch, needs cluster
quota).** BERT-style masked prediction over real two-site data, fine-tune the
verification heads. Only justified if T2 shows the token space transfers to
real data (gate: LM perplexity on real sequences within ~2× of synthetic).

### 3.4 Honest risks

- **Discretization at threshold SNR**: the SNR ≈ 1.5–3 regime is where we win
  or lose; quantisation may round the faintest signals into "noise" tokens.
  Mitigation: judge everything on the AUC-vs-SNR curve from Part 1; consider
  residual VQ (coarse + fine token) before giving up.
- **Codebook collapse / RFI shortcut**: the codebook may spend itself on
  colourful RFI and represent all astro signals with three tokens. Watch
  per-factor MI *and* per-class codebook usage, not just perplexity.
- **"Incomprehensible abstraction" ≠ meaningful**: reconstruction ability
  proves information retention, not disentanglement. That is exactly what the
  T0 MI protocol measures — do not skip it to get to the transformer.
- **A small LM on a small vocabulary can memorise synthetic grammar** and say
  nothing about reality; always report real-data perplexity next to synthetic.

---

## 4. Recommended order

1. Part 1 campaign (baseline tables, SNR curves, transfer gap) — everything
   else is uninterpretable without it. The 2.1/2.2 capabilities ship with the
   code, so their kill criteria come out of the same runs for free.
2. T0 probe (runs on the Part-1 checkpoints; produces the vocabulary
   feasibility verdict and the prototype poster).
3. Branch on T0: tokens look real → T1/T2; tokens look like noise → 2.3
   cross-attention verifier first, then revisit T0 on the better encoder.
4. 2.4 real-negative mining feeds every branch and can start any time the
   cluster is available.

Success criteria carried through all of it: **S/N at 50% completeness and recovered fraction at a powered FPR on held-out real backgrounds** (per [PHD_ROADMAP.md](PHD_ROADMAP.md) Section 3; originally drafted above as TPR@FPR=1% at nominal threshold SNR), and for the token track additionally **factor MI** and **real-data perplexity**. If a change doesn't move one of those, it's out.
