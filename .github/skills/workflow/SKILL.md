---
name: workflow
description: "Use when: asked how to work in this LOFAR repo, what the agents/skills do, how to pick up after a break, or which AI model and reasoning effort to choose for a task."
argument-hint: "[optional task description to route to an agent and model]"
---

# LOFAR PhD Workstation Workflow & Model Router

## How to respond when this skill is loaded

- **If the user gave no specific task** (or asked for a refresher / how this setup works): output the compact **Quick Refresher** below, plus a 2-line "Where you left off" pointer by checking `lofar-unet-v2/docs/PHD_ROADMAP.md` status and `lofar-unet-v2/training_runs/summary.md` (note if no Phase 1+ runs exist locally yet).
- **If the user described a task**: pick the single best **Agent + Model + Reasoning Effort** from the routing table below, state in 1-2 sentences why, flag any effort/cost caveat, and give the exact first step (which agent to select in the dropdown and what to ask first).

---

## Quick Refresher (3 Agents, 2 Skills)

| Role | Where | Default model + effort | Tools | Use for |
|---|---|---|---|---|
| **Research** | Agent picker | `gemini-4-neon` (`high`) | Read-only + `Critic`/`Explore` | Papers, roadmap, experiment design, result analysis, thesis prose |
| **Build** | Agent picker | `mai-code-2` (`high`) | Full dev + terminal + `Critic`/`Explore` | Scoped PyTorch/pipeline edits, `pytest`, smoke runs, plots |
| **Critic** | Agent picker OR subagent | `gpt-6.2-sol` (`high`) | Read-only | Fresh-context cross-family audit of plans, diffs, and `metrics.json` |
| **`/workflow`** | Repo skill (`.github/skills/`) | Current chat | — | This refresher + model/effort routing |
| **`/cluster-ops`** | Personal skill (`~/.copilot/skills/`) | Current chat (prefer `mai-code-2-flash`) | — | Cluster SSH (`blc00_swe` / `blc00_irl`), git deploy, GPU runs |

### Standard 5-step experiment loop (Option A: `personal-mac` git authority)

1. **Plan (`Research`)**: Pick one item from `lofar-unet-v2/docs/PHD_ROADMAP.md` (works on `personal-mac` via Remote-SSH or offline on the read-only work-laptop mirror). Agree on hypothesis, cheapest test, kill criterion, and small slices.
2. **Audit plan (`Critic`)**: Delegate to `Critic` (or open a fresh `Critic` chat) to catch leakage, S/N, or statistical flaws before coding.
3. **Implement & commit (`Build` on `personal-mac` via Remote-SSH)**: Connect to `personal-mac` at `~/Repos/lofar-unet-pipeline` (select `lofar-unet-v2/.venv/bin/python`; first connect installs `~/.vscode-server`). Build one reviewable slice at a time, run `pytest` and a `/tmp` MPS smoke run (`--runs-dir /tmp/lofar-smoke`), review the diff, then commit and push from `personal-mac` over SSH.
4. **Run on cluster (`Build` + `/cluster-ops`, picker on `MAI Code 2 Flash`)**: `git pull --ff-only` on `blc00_swe`/`blc00_irl`, launch multi-seed jobs with `--config configs/cluster.yaml`, and pull back `metrics.json`, `history.jsonl`, and plots (excluding `*.pt`).
5. **Interpret (`Research` + optional `Critic`)**: Inspect saved outputs, compare against the kill criterion, update `PHD_ROADMAP.md` or drop the idea, and `git pull --ff-only` on the work laptop whenever you want its read-only copy refreshed.

---

## Model & Effort Routing Matrix

General rule: **avoid `max` effort** on Claude and Gemini models (`high`, or `xhigh` on `Fable 5.2`, gives equal or better quality at lower cost without overthinking).

| Task type | Agent | Model + effort | Why / caveats |
|---|---|---|---|
| Whole-repo + paper synthesis, long context, technical/thesis prose | `Research` | `Gemini 4 Neon` (`high`) | Strong long-context recall, low hallucination, clean prose. Attach current docs/code when needed. |
| Ambiguous research design, hard strategy, or stuck on a hard problem | `Research` | Escalate to `Claude Fable 5.2` (`high` or `xhigh`) | Highest ceiling on science/math/coding; reserve for hard calls (high token cost, never `max`). |
| Hard physics derivations, formal proofs, or strict "abstain rather than guess" checks | `Research` or `Critic` | `Gemini 4 Carbon` (`high` physics, `medium` strict extraction) | Strongest research physics and low hallucination, but slower and pricier. |
| Independent audit of plans, diffs, leakage, stats, calibration, or CUDA kernels | `Critic` (or `Build` for CUDA) | `GPT-6.2 Sol` (`high`) | Fast, terse checklist compliance, strong ML engineering. Always verify cited files/numbers directly. |
| Scoped PyTorch coding, unit tests, data loaders, plotting | `Build` | `MAI Code 2` (`high`) | Best everyday coding value; keep specs concrete rather than open-ended science. |
| Tough multi-file refactor or stubborn debugging loops | `Build` | Escalate to `Gemini 4 Neon` (`high`) or `Claude Opus 5.5` (`high`) | Strong fallback when `MAI Code 2` loops; avoid `Opus 5.5` at `medium` for reviews. |
| SSH checks, git deploy, GPU monitoring, log tailing, trivial config tweaks | `Build` (+ `/cluster-ops`) | Drop to `MAI Code 2 Flash` or `GPT-6 Luna` | Minimal credit burn for mechanical shell work. |

### Fresh chat vs subagent rule

- **Subagent (`Critic`)**: use for a one-shot unbiased check inside your current `Research` or `Build` thread without polluting context.
- **Fresh chat**: use when iterating interactively with a different model or switching phases (e.g., finishing `Research` and starting `Build`).
