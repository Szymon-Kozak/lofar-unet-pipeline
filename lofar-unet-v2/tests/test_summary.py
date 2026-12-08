"""Grouping of runs over seeds."""

from __future__ import annotations

import json

import pytest

from lofar_unet.summary import summarize_runs, to_markdown


def _write_run(root, name: str, seed: int, alpha: float, auc: float, snr50: float) -> None:
    payload = {
        "mode": "high_time",
        "hparams": {"alpha": alpha, "seed": seed, "run_id": name, "snr_hard": [6.0, 60.0]},
        "background": "synthetic(seed=1234)",
        "metrics": {"auc": auc, "pauc": auc - 0.1},
        "breakdown": {
            "operating_points": [
                {"fpr": 0.01, "powered": True, "tpr": 0.5, "snr50": snr50},
                {"fpr": 0.001, "powered": False},
            ]
        },
        "manifest": {"generator_version": 2},
    }
    (root / name).mkdir()
    (root / name / "metrics.json").write_text(json.dumps(payload))


def test_runs_differing_only_by_seed_are_grouped(tmp_path):
    _write_run(tmp_path, "a_s0", seed=0, alpha=0.5, auc=0.90, snr50=20.0)
    _write_run(tmp_path, "a_s1", seed=1, alpha=0.5, auc=0.94, snr50=24.0)
    _write_run(tmp_path, "b_s0", seed=0, alpha=1.0, auc=0.80, snr50=float("nan"))

    table = summarize_runs(tmp_path)
    assert list(table["alpha"]) == ["0.5", "1.0"] and list(table["n_runs"]) == [2, 1]
    assert "snr_hard" not in table.columns  # identical everywhere, so not shown
    assert table.loc[0, "auc_mean"] == pytest.approx(0.92)
    assert table.loc[0, "auc_std"] == pytest.approx(0.0283, abs=1e-4)
    assert table.loc[0, "snr50@fpr=0.01_mean"] == pytest.approx(22.0)
    assert not any("fpr=0.001" in column for column in table.columns)  # never resolvable

    lines = to_markdown(table).splitlines()
    assert "0.92 ± 0.028" in lines[2]
    assert lines[3].split(" | ")[3:5] == ["0.8", "0.7"]  # a single run has no spread
    assert lines[3].rstrip(" |").endswith("-")  # S/N at 50% not bracketed


def test_no_runs_gives_an_empty_table(tmp_path):
    assert summarize_runs(tmp_path).empty
