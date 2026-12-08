"""Aggregate finished runs: mean and spread over seeds of the headline metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Runs that differ only in these settings are replicates of one configuration.
_REPLICATE_KEYS = {"seed", "run_id", "num_workers", "device", "compile"}


def _headline(payload: dict) -> dict[str, float]:
    metrics = payload["metrics"]
    values = {"auc": metrics.get("auc"), "pauc": metrics.get("pauc")}
    for point in payload.get("breakdown", {}).get("operating_points", []):
        if point["powered"]:
            values[f"recovered@fpr={point['fpr']:g}"] = point["tpr"]
            values[f"snr50@fpr={point['fpr']:g}"] = point["snr50"]
    return values


def summarize_runs(runs_root: Path) -> pd.DataFrame:
    """One row per group of runs that differ only by seed.

    Columns: the mode, every setting that varies between groups, the number of
    runs, then mean and standard deviation of each headline metric. Runs made
    with another data-generator version or background form their own groups.
    """
    settings_rows: list[dict] = []
    value_rows: list[dict] = []
    for path in sorted(Path(runs_root).glob("*/metrics.json")):
        payload = json.loads(path.read_text())
        settings = {key: str(value) for key, value in payload["hparams"].items() if key not in _REPLICATE_KEYS}
        settings["mode"] = payload["mode"]
        settings["background"] = str(payload.get("background"))
        settings["generator_version"] = str(payload.get("manifest", {}).get("generator_version"))
        settings_rows.append(settings)
        value_rows.append(_headline(payload))
    if not settings_rows:
        return pd.DataFrame()

    settings = pd.DataFrame(settings_rows).fillna("-")
    values = pd.DataFrame(value_rows, dtype=float)
    grouped = values.groupby([settings[column] for column in settings.columns], sort=False)
    stats = grouped.agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    table = stats.reset_index()
    table["n_runs"] = grouped.size().to_numpy()
    varying = [column for column in settings.columns if column != "mode" and settings[column].nunique() > 1]
    return table[["mode", *varying, "n_runs", *stats.columns]]


def to_markdown(table: pd.DataFrame) -> str:
    """Markdown table with one 'mean ± std' cell per metric."""
    metrics = [column[: -len("_mean")] for column in table.columns if column.endswith("_mean")]
    plain = [column for column in table.columns if not column.endswith(("_mean", "_std"))]

    def cell(mean: float, std: float) -> str:
        if not np.isfinite(mean):
            return "-"
        return f"{mean:.4g} ± {std:.2g}" if np.isfinite(std) else f"{mean:.4g}"

    lines = [
        "| " + " | ".join([*plain, *metrics]) + " |",
        "|" + " --- |" * (len(plain) + len(metrics)),
    ]
    for _, row in table.iterrows():
        cells = [str(row[column]) for column in plain]
        cells += [cell(row[f"{metric}_mean"], row[f"{metric}_std"]) for metric in metrics]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
