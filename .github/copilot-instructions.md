# LOFAR Siamese U-Net Pipeline — Workspace Instructions

## Repository layout

- Repo root (`train.py`, `tune.py`, `validate.py`, `inference.py`, `README.md`): legacy v1 scripts. Leave untouched for comparison unless explicitly asked.
- `lofar-unet-v2/`: active codebase (`src/lofar_unet/`, thin root CLIs, `configs/default.yaml`, `configs/cluster.yaml`, `tests/`, `docs/PHD_ROADMAP.md`, `docs/RESEARCH_SPIKE.md`).
- Local LFT3 mission PDF (`The_Lunar_Farside_Transients_and_Technology_Telesc.pdf`, DeBoer et al., arXiv:2607.25762): gitignored reference only.

## Git & multi-machine workflow (Option A)

- `personal-mac` (`~/Repos/lofar-unet-pipeline`) is the sole git commit and push authority (personal git identity and GitHub SSH key). Before running `git commit` or `git push`, verify the shell is on `personal-mac` and `git config user.email` is your personal address — never commit or push from the work laptop or from cluster nodes.
- Default development loop: VS Code Remote-SSH into `personal-mac` for `Build` and cluster work; keep any work-laptop clone as a read-only mirror updated via `git pull --ff-only` for offline reading and `Research` chats.
- Cluster nodes (`blc00_swe` / `blc00_irl`) execute clean committed git checkouts only (`git pull --ff-only`, `--config configs/cluster.yaml` writing to `/datax2/szymon/runs`) so `metrics.json` records a clean commit SHA.
- This is an academic PhD repository — ignore unrelated user-profile corporate/work skills or MCP servers when working here.

## Scientific and PhD rules

Follow [lofar-unet-v2/docs/PHD_ROADMAP.md](../lofar-unet-v2/docs/PHD_ROADMAP.md) Section 3 (measurement rules) and Section 9.4 (LFT3 constraints):

1. Headline metrics are S/N at 50% completeness (`snr50`) and recovered fraction (`tpr`) at a stated FPR, with 95% bootstrap intervals, on held-out data. AUC stays logged for continuity only.
2. Only quote an FPR target when the evaluation set resolves at least 10 expected false positives (`n_eval >= 1250 / 12500 / 125000` for `1e-2 / 1e-3 / 1e-4`).
3. Every experimental comparison requires at least three seeds (`--seeds 0 1 2`). A change counts only when the gain exceeds inter-seed spread.
4. Keep an idea only if it improves a headline metric on held-out real observations or reduces the time-slide false-alarm rate; otherwise drop it.
5. Never silently change S/N definitions (`GENERATOR_VERSION` / `SNR_DEFINITION` in `src/lofar_unet/data/injections.py`), pair-label semantics, or calibration priors. Bump `GENERATOR_VERSION` if injection physics change so `summarize.py` keeps runs separate.
6. LFT3 rules: verification must work from `UNet.embed` alone (decoder optional at inference); record parameters, MACs, latency, and memory on benchmark rows; preprocessing must use only the single frame itself (streamable); describe instrument settings in config, not hardcoded constants.

## Working style

- Protect human understanding. Explain assumptions, trade-offs, and non-obvious math or PyTorch details plainly before or alongside changes.
- Keep edits small and reviewable. Do not leave dead code, unused helpers, unused parameters, or speculative abstractions.
- Never quote metrics from memory. Read numbers directly from saved `metrics.json`, `history.jsonl`, `report.txt`, or test output.
- Write in plain, direct prose without filler or marketing phrasing.
- For cluster operations, load the personal `cluster-ops` skill (`~/.copilot/skills/cluster-ops/`). For workflow refreshers or model/effort selection, load the `workflow` skill.
