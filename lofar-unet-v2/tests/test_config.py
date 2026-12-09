"""YAML config loading and validation."""

from __future__ import annotations

import pytest

from lofar_unet.config import PROJECT_ROOT, load_config


def test_default_and_cluster_configs_load():
    default = load_config()
    assert default.paths.training_runs == "training_runs"
    assert set(default.modes) == {"high_freq", "high_time", "mid_res"}

    cluster = load_config(PROJECT_ROOT / "configs" / "cluster.yaml")
    assert cluster.paths.training_runs == "/datax2/szymon/runs"
    assert cluster.train.batch_size == 16 and cluster.train.num_workers == 8
    assert cluster.modes["high_time"].filterbank_path == default.modes["high_time"].filterbank_path

    cluster_irl = load_config(PROJECT_ROOT / "configs" / "cluster_irl.yaml")
    assert cluster_irl.paths.training_runs == "/datax2/szymonk/runs"
    assert cluster_irl.train.batch_size == 32 and cluster_irl.train.num_workers == 8 and cluster_irl.train.compile
    assert cluster_irl.modes["high_time"].filterbank_path == default.modes["high_time"].filterbank_path


def test_valid_training_overrides_coerce_types(tmp_path):
    cfg_path = tmp_path / "override.yaml"
    cfg_path.write_text("paths:\n  training_runs: /tmp/runs\ntraining:\n  batch_size: 16\n  snr_hard: [10, 50]\n")
    cfg = load_config(cfg_path)
    assert cfg.paths.training_runs == "/tmp/runs"
    assert cfg.train.batch_size == 16
    assert cfg.train.snr_hard == (10.0, 50.0)


@pytest.mark.parametrize(
    "content,expected",
    [
        ("extra_section:\n  foo: 1\n", "Unknown top-level config key"),
        ("paths:\n  unknown_root: /tmp\n", "Unknown paths key"),
        ("paths:\n  filterbanks:\n    bad_mode: /tmp/x.fil\n", "Unknown filterbank mode"),
        ("training:\n  batchsize: 64\n", "Unknown training key"),
        ("training:\n  mask_threshold_sigma: 0.1\n", "Unknown training key"),
    ],
)
def test_unknown_yaml_keys_raise(tmp_path, content, expected):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(content)
    with pytest.raises(ValueError, match=expected):
        load_config(cfg_path)
