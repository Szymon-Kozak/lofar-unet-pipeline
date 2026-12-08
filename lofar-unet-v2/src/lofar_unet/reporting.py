"""Plots and machine-readable reports for training runs.

Writes both report.txt (human) and metrics.json (machine) — v1's tune.py had
to regex-scrape report.txt; nothing should ever need to do that again.
metrics.json also carries a manifest: the code, data and machine behind a run.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve

from . import __version__
from .config import PROJECT_ROOT
from .data.backgrounds import ArrayBackground
from .data.injections import GENERATOR_VERSION, SNR_DEFINITION
from .training.metrics import MIN_EXPECTED_FALSE_POSITIVES, PAUC_MAX_FPR

plt.style.use("dark_background")


def save_loss_curves(path: Path, history: list[dict]) -> None:
    """Loss and validation curves from the per-epoch history rows."""
    stages = [row["stage"] for row in history]
    stage_boundary = next((i for i, stage in enumerate(stages) if stage != stages[0]), None)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    ax1.plot([row["loss_total"] for row in history], label="Total")
    ax1.plot([row["loss_seg"] for row in history], label="Segmentation", ls="--")
    ax1.set_title("Training loss")
    ax2.plot([row["loss_embed"] for row in history], label="Embedding", color="lime", ls=":")
    ax3.plot([row["val_pauc"] for row in history], label="Val partial AUC", color="orange")
    ax3.plot([row["val_auc"] for row in history], label="Val AUC", color="orange", ls=":")
    ax3.set_xlabel("Epoch")
    ax3.set_ylim(0.0, 1.02)
    for ax in (ax1, ax2, ax3):
        if stage_boundary is not None:
            ax.axvline(x=stage_boundary - 0.5, color="yellow", ls=":", label="Stage 2 start")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_distance_histogram(path: Path, match_d: np.ndarray, mismatch_d: np.ndarray, margin: float | None) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    if mismatch_d.size:
        ax.hist(mismatch_d, bins=50, alpha=0.7, label="Mismatch", density=True)
    if match_d.size:
        ax.hist(match_d, bins=50, alpha=0.7, label="Match", density=True)
    if margin is not None:
        ax.axvline(x=margin, color="red", ls="--", label=f"Margin ({margin})")
    ax.set_title("Latent distance distribution (held-out eval)")
    ax.set_xlabel("Euclidean distance")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_roc_curve(path: Path, distances: np.ndarray, labels: np.ndarray, auc: float) -> None:
    fpr, tpr, _ = roc_curve(labels, -distances)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], ls=":", color="gray")
    ax.set_xscale("log")
    ax.set_xlim(min(1e-3, 1.0 / (labels == 0).sum()), 1.0)
    ax.set_xlabel("False positive rate (log)")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — match vs mismatch")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_mask_examples(path: Path, examples: list[dict]) -> None:
    """Grid: input | ground-truth mask | predicted mask, one row per example."""
    if not examples:
        return
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3 * n), squeeze=False)
    for row, ex in enumerate(examples):
        for col, (key, title, cmap) in enumerate(
            [("img", "Input", "viridis"), ("gt", "GT mask", "magma"), ("pred", "Predicted mask", "magma")]
        ):
            ax = axes[row][col]
            ax.imshow(ex[key], aspect="auto", origin="lower", cmap=cmap, interpolation="nearest")
            if row == 0:
                ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row][0].set_ylabel(f"label={int(ex['label'])}", fontsize=9)
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_pair_figure(
    path: Path,
    img1: np.ndarray,
    img2: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    headline: str,
    box_text: str,
    box_color: str,
    titles: tuple[str, str] = ("Candidate 1", "Candidate 2"),
) -> None:
    """2x2 panel used by validate.py and inference.py: slices on top, saliency below."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    panels = [
        (axes[0][0], img1, titles[0], "viridis"),
        (axes[0][1], img2, titles[1], "viridis"),
        (axes[1][0], pred1, f"{titles[0]} — predicted signal", "magma"),
        (axes[1][1], pred2, f"{titles[1]} — predicted signal", "magma"),
    ]
    for ax, data, title, cmap in panels:
        ax.imshow(data, aspect="auto", origin="lower", cmap=cmap, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Time")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(headline, fontsize=13)
    props = dict(boxstyle="round", facecolor=box_color, alpha=0.85)
    fig.text(0.5, 0.5, box_text, transform=fig.transFigure, fontsize=13, va="center", ha="center",
             bbox=props, fontweight="bold", color="black")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _git_state() -> dict | None:
    """Commit and dirty flag of the project checkout; None outside a git repository."""

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)

    try:
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            return None
        status = git("status", "--porcelain", "--", ".")
    except (OSError, subprocess.TimeoutExpired):
        return None
    return {"sha": head.stdout.strip(), "dirty": bool(status.stdout.strip())}


def run_manifest(background: ArrayBackground, device: torch.device) -> dict:
    """What produced a run, beyond its hyperparameters: data, code and machine."""
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "background": background.identity,
        "generator_version": GENERATOR_VERSION,
        "snr_definition": SNR_DEFINITION,
        "git": _git_state(),
        "versions": {
            "python": platform.python_version(),
            "lofar_unet": __version__,
            **{name: metadata.version(name) for name in ("torch", "numpy", "setigen", "blimpy", "scikit-learn")},
        },
        "host": platform.node(),
        "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def _interval(value: float, ci: list[float], fmt: str = ".4f") -> str:
    return f"{value:{fmt}} [{ci[0]:{fmt}}, {ci[1]:{fmt}}]"


def write_report(
    run_dir: Path,
    mode: str,
    run_name: str,
    hparams: dict,
    metrics: dict,
    extra: dict,
    breakdown: dict,
    manifest: dict,
) -> None:
    metrics_payload = {
        "mode": mode,
        "run": run_name,
        "hparams": hparams,
        "metrics": metrics,
        **extra,
        "breakdown": breakdown,
        "manifest": manifest,
    }
    with open(run_dir / "metrics.json", "w") as fh:
        json.dump(metrics_payload, fh, indent=2)

    lines = [
        f"=== Model Training Report: {mode.upper()} ===",
        f"Run: {run_name}",
        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "--- Hyperparameters ---",
        *[f"{k}: {v}" for k, v in hparams.items()],
        "",
        "--- Held-out evaluation (95% bootstrap intervals in brackets) ---",
        f"Eval pairs         : {metrics['n_pairs']} ({metrics['n_match']} match / {metrics['n_mismatch']} mismatch)",
        f"ROC AUC            : {_interval(metrics['auc'], metrics['auc_ci'])}",
        f"Partial AUC        : {_interval(metrics['pauc'], metrics['pauc_ci'])}  (FPR <= {PAUC_MAX_FPR}, standardised)",
        f"Match distances    : mu={metrics['match_mean']:.4f}, sigma={metrics['match_std']:.4f}",
        f"Mismatch distances : mu={metrics['mismatch_mean']:.4f}, sigma={metrics['mismatch_std']:.4f}",
        f"Separation Gap     : {metrics['separation_gap']:.4f}",
        "",
        "--- Operating points (one distance threshold set by all mismatches; matched-filter S/N) ---",
    ]
    for point in breakdown["operating_points"]:
        if not point["powered"]:
            lines.append(
                f"FPR {point['fpr']:g}: not evaluated, {point['expected_false_positives']:.1f} expected "
                f"false positives (need {MIN_EXPECTED_FALSE_POSITIVES})"
            )
            continue
        lines += [
            f"FPR {point['fpr']:g}: match if distance < {point['threshold_distance']:.4f}",
            f"  recovered matches : {_interval(point['tpr'], point['tpr_ci'])}",
            f"  S/N at 50% / 90%  : {_interval(point['snr50'], point['snr50_ci'], '.1f')} / "
            f"{_interval(point['snr90'], point['snr90_ci'], '.1f')}",
            "  completeness by S/N: "
            + "  ".join(
                f"[{row['snr_lo']:.1f}, {row['snr_hi']:.1f}) {row['completeness']:.2f} (n={row['n']})"
                for row in point["completeness"]
            ),
            "  false-positive rate by case: "
            + "  ".join(f"{case}={rate:.2g}" for case, rate in point["false_positive_rate_by_case"].items()),
        ]

    lines += ["", "--- Match vs negative case ---"]
    for case, entry in breakdown["per_case"].items():
        lines.append(f"vs {case:<18}: AUC={entry['auc']:.4f}  n={entry['n_negatives']}")

    combined = breakdown["combined_verifier"]
    lines += [
        "",
        "--- Two-feature verifier (distance + mask agreement, cross-fitted) ---",
        f"AUC / partial AUC  : {combined['auc_combined']:.4f} / {combined['pauc_combined']:.4f}",
        *[f"recovered at FPR {row['fpr']:g}: {row['tpr']:.4f}" for row in combined["tpr_combined"]],
    ]

    calibration = breakdown["calibration"]
    if calibration:
        lines += [
            "",
            f"--- Calibration (fitted on {calibration['n_fit']} pairs, scored on "
            f"{calibration['n_held_out']} held-out pairs, equal priors) ---",
            f"distance only      : Brier={calibration['distance']['brier']:.4f}  ECE={calibration['distance']['ece']:.4f}",
            f"distance + mask    : Brier={calibration['pair']['brier']:.4f}  ECE={calibration['pair']['ece']:.4f}",
        ]

    lines.append("")
    for key, value in extra.items():
        lines.append(f"{key}: {value}")
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
