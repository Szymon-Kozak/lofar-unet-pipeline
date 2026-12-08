"""Metric sanity and calibration behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from lofar_unet.training.calibration import DistanceCalibrator, PairCalibrator, calibration_scores, fit_and_score
from lofar_unet.training.metrics import (
    combined_feature_metrics,
    completeness_curve,
    compute_metrics,
    evaluation_summary,
    match_threshold,
    per_case_metrics,
    snr_at_completeness,
    snr_bin_edges,
)

SNR_RANGE = (6.0, 60.0)


def _toy_distances(rng, separated: bool):
    match = rng.normal(0.3 if separated else 1.0, 0.1, 200).clip(0, 2)
    mismatch = rng.normal(1.5 if separated else 1.0, 0.1, 200).clip(0, 2)
    distances = np.concatenate([match, mismatch])
    labels = np.concatenate([np.ones(200), np.zeros(200)])
    return distances, labels


def _toy_eval_set(rng, n_match: int, n_mismatch: int):
    """Matches get closer with S/N (d = 0.735 at S/N 15.3); half the mismatches are near misses."""
    snrs = np.concatenate([rng.uniform(*SNR_RANGE, n_match), np.full(n_mismatch, np.nan)])
    match = 1.5 - 0.05 * snrs[:n_match] + rng.normal(0, 0.05, n_match)
    near_miss = rng.normal(1.0, 0.2, n_mismatch // 2)
    far = rng.normal(1.4, 0.2, n_mismatch - n_mismatch // 2)
    distances = np.concatenate([match, near_miss, far]).clip(0, 2)
    labels = np.concatenate([np.ones(n_match), np.zeros(n_mismatch)])
    cases = np.array(
        ["same_signal"] * n_match + ["hard_negative"] * near_miss.size + ["noise_vs_noise"] * far.size
    )
    return distances, labels, snrs, cases


def test_metrics_separable():
    distances, labels = _toy_distances(np.random.default_rng(0), separated=True)
    metrics = compute_metrics(distances, labels)
    assert metrics["auc"] > 0.99
    assert metrics["pauc"] > 0.99
    assert metrics["separation_gap"] == pytest.approx(1.2, abs=0.1)


def test_metrics_overlapping():
    distances, labels = _toy_distances(np.random.default_rng(0), separated=False)
    metrics = compute_metrics(distances, labels)
    assert 0.35 < metrics["auc"] < 0.65


def test_metrics_degenerate_labels():
    metrics = compute_metrics(np.array([0.1, 0.2]), np.array([1, 1]))
    assert np.isnan(metrics["auc"]) and np.isnan(metrics["pauc"])


def test_match_threshold_bounds_false_positives():
    mismatch = np.random.default_rng(6).uniform(0, 2, 1000)
    for fpr, allowed in ((0.01, 10), (0.001, 1), (0.0001, 0)):
        assert (mismatch < match_threshold(mismatch, fpr)).sum() == allowed


def test_completeness_curve_locates_the_detection_threshold():
    snrs = np.random.default_rng(7).uniform(*SNR_RANGE, 5000)
    edges = snr_bin_edges(SNR_RANGE)
    curve = completeness_curve(snrs, snrs > 20.0, edges)

    assert len(curve) == 8 and sum(row["n"] for row in curve) == 5000
    assert curve[0]["completeness"] == 0.0 and curve[-1]["completeness"] == 1.0
    snr50, snr90 = snr_at_completeness(curve, 0.5), snr_at_completeness(curve, 0.9)
    assert 17.0 < snr50 < 23.0  # true threshold 20, resolution of one bin
    assert snr50 < snr90 < 30.0

    # not bracketed by the evaluated range: everything or nothing recovered
    assert np.isnan(snr_at_completeness(completeness_curve(snrs, np.ones(5000, bool), edges), 0.5))
    assert np.isnan(snr_at_completeness(completeness_curve(snrs, np.zeros(5000, bool), edges), 0.5))


def test_evaluation_summary_reports_only_resolvable_targets():
    edges = snr_bin_edges(SNR_RANGE)
    small = evaluation_summary(*_toy_eval_set(np.random.default_rng(8), 300, 500), edges)
    assert [point["powered"] for point in small["operating_points"]] == [False, False, False]
    assert small["operating_points"][0]["expected_false_positives"] == pytest.approx(5.0)
    assert "tpr" not in small["operating_points"][0]
    assert np.all(np.isfinite(small["auc_ci"]))

    large = evaluation_summary(*_toy_eval_set(np.random.default_rng(8), 300, 2000), edges)
    assert [point["powered"] for point in large["operating_points"]] == [True, False, False]


def test_evaluation_summary_operating_point():
    distances, labels, snrs, cases = _toy_eval_set(np.random.default_rng(9), 4000, 4000)
    summary = evaluation_summary(distances, labels, snrs, cases, snr_bin_edges(SNR_RANGE))
    point = summary["operating_points"][0]
    threshold = point["threshold_distance"]

    assert (distances[labels == 0] < threshold).mean() <= 0.01
    by_case = point["false_positive_rate_by_case"]
    assert by_case["hard_negative"] > by_case["noise_vs_noise"]

    # matches cross the threshold where 1.5 - 0.05 * snr == threshold
    expected_snr50 = (1.5 - threshold) / 0.05
    assert point["snr50"] == pytest.approx(expected_snr50, rel=0.15)
    assert point["snr50_ci"][0] <= point["snr50"] <= point["snr50_ci"][1]
    expected_tpr = (SNR_RANGE[1] - expected_snr50) / (SNR_RANGE[1] - SNR_RANGE[0])
    assert point["tpr"] == pytest.approx(expected_tpr, abs=0.03)
    assert point["tpr_ci"][0] <= point["tpr"] <= point["tpr_ci"][1]
    assert point["tpr_ci"][1] - point["tpr_ci"][0] < 0.15
    assert summary["pauc_ci"][0] < summary["pauc_ci"][1]


def test_evaluation_summary_degenerate_labels():
    summary = evaluation_summary(
        np.array([0.1, 0.2]), np.array([1, 1]), np.array([10.0, 20.0]),
        np.array(["same_signal"] * 2), snr_bin_edges(SNR_RANGE),
    )
    assert summary["operating_points"] == [] and np.isnan(summary["auc_ci"][0])


def test_calibrator_monotonic_and_roundtrip():
    distances, labels = _toy_distances(np.random.default_rng(1), separated=True)
    calibrator = DistanceCalibrator.fit(distances, labels)
    assert calibrator is not None
    # P(match) must decrease with distance
    p_close, p_mid, p_far = (calibrator.predict_proba(d) for d in (0.2, 0.9, 1.8))
    assert p_close > p_mid > p_far
    assert p_close > 0.9 and p_far < 0.1

    restored = DistanceCalibrator.from_dict(calibrator.to_dict())
    assert restored.predict_proba(0.7) == pytest.approx(calibrator.predict_proba(0.7))


def test_calibrator_degenerate_returns_none():
    assert DistanceCalibrator.fit(np.array([0.1, 0.2]), np.array([1, 1])) is None


def test_per_case_metrics():
    rng = np.random.default_rng(2)
    match = rng.normal(0.3, 0.1, 100)
    easy_neg = rng.normal(1.6, 0.1, 50)     # well separated
    hard_neg = rng.normal(0.6, 0.15, 50)    # overlapping
    distances = np.concatenate([match, easy_neg, hard_neg])
    labels = np.concatenate([np.ones(100), np.zeros(100)])
    cases = np.array(["same_signal"] * 100 + ["noise_vs_noise"] * 50 + ["hard_negative"] * 50)

    result = per_case_metrics(distances, labels, cases)
    assert set(result) == {"noise_vs_noise", "hard_negative"}
    assert result["noise_vs_noise"]["auc"] > result["hard_negative"]["auc"]
    assert result["hard_negative"]["n_negatives"] == 50


def test_combined_feature_metrics_uses_second_feature():
    rng = np.random.default_rng(4)
    n = 4000
    labels = np.tile([1, 0], n // 2)
    distances = rng.uniform(0, 2, n)                              # useless feature
    agreements = np.where(labels == 1, 0.8, 0.1) + rng.normal(0, 0.05, n)  # informative
    result = combined_feature_metrics(distances, agreements, labels)
    assert result["auc_combined"] > 0.95 and result["pauc_combined"] > 0.95
    assert [row["fpr"] for row in result["tpr_combined"]] == [0.01]  # 2000 mismatches resolve 1% only
    assert result["tpr_combined"][0]["tpr"] > 0.9

    too_few = combined_feature_metrics(distances[:10], agreements[:10], labels[:10])
    assert np.isnan(too_few["auc_combined"]) and too_few["tpr_combined"] == []


def test_pair_calibrator_fit_predict_roundtrip():
    rng = np.random.default_rng(5)
    n = 300
    labels = np.tile([1, 0], n // 2)
    distances = np.where(labels == 1, 0.3, 1.4) + rng.normal(0, 0.1, n)
    agreements = np.where(labels == 1, 0.7, 0.1) + rng.normal(0, 0.05, n)

    calibrator = PairCalibrator.fit(distances, agreements, labels)
    assert calibrator is not None
    assert calibrator.predict_proba(0.3, 0.7) > 0.9
    assert calibrator.predict_proba(1.4, 0.1) < 0.1

    restored = PairCalibrator.from_dict(calibrator.to_dict())
    assert restored.predict_proba(0.8, 0.4) == pytest.approx(calibrator.predict_proba(0.8, 0.4))
    assert PairCalibrator.fit(distances, agreements, np.ones(n)) is None


def test_calibration_scores():
    labels = np.array([1, 1, 0, 0])
    assert calibration_scores(labels.astype(float), labels) == {"brier": 0.0, "ece": 0.0}
    uninformative = calibration_scores(np.full(4, 0.5), labels)
    assert uninformative["brier"] == pytest.approx(0.25) and uninformative["ece"] == pytest.approx(0.0)
    overconfident = calibration_scores(np.full(4, 0.9), labels)
    assert overconfident["ece"] == pytest.approx(0.4)


def test_fit_and_score_uses_a_balanced_held_out_half():
    rng = np.random.default_rng(10)
    labels = np.concatenate([np.ones(1000), np.zeros(4000)])  # 20% matches, like the eval quotas
    distances = np.where(labels == 1, 0.5, 1.2) + rng.normal(0, 0.2, 5000)
    agreements = np.where(labels == 1, 0.6, 0.4) + rng.normal(0, 0.1, 5000)

    calibrator, pair_calibrator, report = fit_and_score(distances, agreements, labels)
    assert report["n_fit"] == 1000 and report["n_held_out"] == 1000
    assert report["distance"]["brier"] < 0.06 and report["pair"]["brier"] < 0.06
    assert report["distance"]["ece"] < 0.05
    # equal priors: a distance halfway between the two classes is a coin flip
    assert calibrator.predict_proba(0.85) == pytest.approx(0.5, abs=0.15)
    assert pair_calibrator.predict_proba(0.5, 0.6) > 0.9

    assert fit_and_score(distances, agreements, np.ones(5000)) == (None, None, None)
