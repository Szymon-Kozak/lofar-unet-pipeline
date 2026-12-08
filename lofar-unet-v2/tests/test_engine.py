"""End-to-end runs of the training engine on a tiny CPU configuration."""

from __future__ import annotations

import json

import pytest
import torch

from lofar_unet.checkpoint import RESUME_FILENAME, load_checkpoint
from lofar_unet.config import Config, ModeConfig, PathsConfig, SyntheticHeader, TrainConfig
from lofar_unet.data.injections import GENERATOR_VERSION
from lofar_unet.summary import summarize_runs
from lofar_unet.training import engine

MODE = "tiny"


def _config(runs_root, **overrides) -> Config:
    settings = dict(
        batch_size=4, samples_per_epoch=8, epochs_stage1=2, epochs_stage2=2,
        n_val=16, n_eval=40, num_workers=0, device="cpu", synthetic=True, seed=0,
    )
    settings.update(overrides)
    mode = ModeConfig(name=MODE, frame_shape=(32, 32), synthetic_header=SyntheticHeader(df_hz=100.0, dt_s=1.0))
    return Config(modes={MODE: mode}, paths=PathsConfig(training_runs=str(runs_root)), train=TrainConfig(**settings))


def _history(run_dir) -> list[dict]:
    """Per-epoch rows without the wall-clock fields."""
    rows = [json.loads(line) for line in (run_dir / "history.jsonl").read_text().splitlines()]
    return [{key: value for key, value in row.items() if not key.endswith("_s")} for row in rows]


def test_warmup_cosine_schedule():
    schedule = engine._warmup_cosine(total_steps=20, warmup_steps=4)
    warmup = [schedule(step) for step in range(5)]
    decay = [schedule(step) for step in range(4, 21)]
    assert warmup[0] == pytest.approx(0.2)  # the first step is damped
    assert warmup == sorted(warmup) and warmup[-1] == pytest.approx(1.0)
    assert decay == sorted(decay, reverse=True) and decay[-1] == pytest.approx(0.05)


def test_run_records(tmp_path):
    result = engine.train(_config(tmp_path, run_id="records"), MODE)
    run_dir = tmp_path / f"records_{MODE}"
    assert result["run_dir"] == str(run_dir) and result["mode"] == MODE

    rows = [json.loads(line) for line in (run_dir / "history.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [0, 1, 2, 3]
    # two steps per epoch: stage 1 warms up over the first epoch and has decayed to the floor after the second
    assert rows[0]["lr"] == pytest.approx(3e-4) and rows[1]["lr"] == pytest.approx(1.5e-5)
    assert all(row["data_time_s"] > 0 and row["pairs_per_s"] > 0 for row in rows)

    payload = json.loads((run_dir / "metrics.json").read_text())
    assert payload["manifest"]["generator_version"] == GENERATOR_VERSION
    assert payload["manifest"]["background"]["synthetic_seed"] == 1234
    assert payload["hparams"]["seed"] == 0 and payload["hparams"]["snr_hard"] == [6.0, 60.0]
    assert payload["metrics"]["auc_ci"][0] <= payload["metrics"]["auc"] <= payload["metrics"]["auc_ci"][1]
    points = payload["breakdown"]["operating_points"]
    assert [point["fpr"] for point in points] == [0.01, 0.001, 0.0001]
    assert not any(point["powered"] for point in points)  # 32 mismatches resolve no target
    assert payload["breakdown"]["calibration"]["n_held_out"] > 0
    assert not (run_dir / RESUME_FILENAME).exists()

    _, meta, calibrator = load_checkpoint(run_dir / f"model_{MODE}.pt")
    assert calibrator is not None and meta["pair_calibration"] is not None
    assert meta["val_pauc"] == pytest.approx(result["best_val_pauc"])

    table = summarize_runs(tmp_path)
    assert table.loc[0, "n_runs"] == 1
    assert table.loc[0, "auc_mean"] == pytest.approx(payload["metrics"]["auc"])


def test_patience_restarts_at_stage_two(tmp_path, monkeypatch):
    scripted = iter([0.9, 0.5, 0.5, 0.5])
    real = engine.compute_metrics

    def compute(distances, labels):
        metrics = real(distances, labels)
        metrics["pauc"] = next(scripted, metrics["pauc"])
        return metrics

    monkeypatch.setattr(engine, "compute_metrics", compute)
    engine.train(_config(tmp_path, run_id="patience", epochs_stage2=3, patience=2), MODE)
    # stage 1 ends on an epoch without improvement; stage 2 still gets its two epochs of patience
    assert len(_history(tmp_path / f"patience_{MODE}")) == 4


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory):
    runs_root = tmp_path_factory.mktemp("uninterrupted")
    engine.train(_config(runs_root, run_id="full"), MODE)
    return runs_root / f"full_{MODE}"


class _Killed(Exception):
    pass


@pytest.mark.parametrize("killed_at", [2, 3], ids=["stage_boundary", "mid_stage"])
def test_resume_matches_uninterrupted_run(tmp_path, uninterrupted, killed_at):
    config = _config(tmp_path, run_id="resumed")

    def kill(epoch, _score):
        if epoch == killed_at:
            raise _Killed

    with pytest.raises(_Killed):
        engine.train(config, MODE, epoch_callback=kill)
    run_dir = tmp_path / f"resumed_{MODE}"
    assert (run_dir / RESUME_FILENAME).exists()

    engine.resume(config, run_dir)
    assert not (run_dir / RESUME_FILENAME).exists()

    resumed_rows, full_rows = _history(run_dir), _history(uninterrupted)
    assert [row["epoch"] for row in resumed_rows] == [0, 1, 2, 3]
    for resumed_row, full_row in zip(resumed_rows, full_rows):
        assert resumed_row.pop("stage") == full_row.pop("stage")
        assert resumed_row == pytest.approx(full_row, rel=1e-6, nan_ok=True)

    resumed_model, resumed_meta, _ = load_checkpoint(run_dir / f"model_{MODE}.pt")
    full_model, full_meta, _ = load_checkpoint(uninterrupted / f"model_{MODE}.pt")
    for resumed_param, full_param in zip(resumed_model.parameters(), full_model.parameters()):
        assert torch.allclose(resumed_param, full_param, atol=1e-6)
    assert resumed_meta["final_metrics"]["auc"] == pytest.approx(full_meta["final_metrics"]["auc"])
