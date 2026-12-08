"""Evaluation metrics over pair distances.

Distances are scored with smaller = more likely a match, so ROC scores are
``-distance``.

Model selection uses the standardised partial AUC over FPR <= 5% (``pauc``):
a search operates at the low-false-alarm end of the ROC, and plain AUC is
dominated by easy pairs.

The final evaluation fixes one distance threshold per target false-positive
rate, set by all mismatches together, and reports the fraction of matches
recovered below it: overall, per S/N bin (the completeness curve) and as the
S/N at 50% and 90% completeness. A target is only evaluated when the
mismatches can resolve it (MIN_EXPECTED_FALSE_POSITIVES).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

FPR_TARGETS = (1e-2, 1e-3, 1e-4)
MIN_EXPECTED_FALSE_POSITIVES = 10
PAUC_MAX_FPR = 0.05
SNR_BINS = 8
BOOTSTRAP_REPLICATES = 200


def compute_metrics(distances: np.ndarray, labels: np.ndarray) -> dict:
    distances = np.asarray(distances, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    match_d = distances[labels == 1]
    mismatch_d = distances[labels == 0]

    metrics: dict = {
        "n_pairs": int(labels.size),
        "n_match": int(match_d.size),
        "n_mismatch": int(mismatch_d.size),
        "match_mean": float(match_d.mean()) if match_d.size else float("nan"),
        "match_std": float(match_d.std()) if match_d.size else float("nan"),
        "mismatch_mean": float(mismatch_d.mean()) if mismatch_d.size else float("nan"),
        "mismatch_std": float(mismatch_d.std()) if mismatch_d.size else float("nan"),
    }
    metrics["separation_gap"] = metrics["mismatch_mean"] - metrics["match_mean"]

    if match_d.size and mismatch_d.size:
        scores = -distances  # smaller distance = higher match score
        metrics["auc"] = float(roc_auc_score(labels, scores))
        metrics["pauc"] = float(roc_auc_score(labels, scores, max_fpr=PAUC_MAX_FPR))
    else:
        metrics["auc"] = metrics["pauc"] = float("nan")
    return metrics


def snr_bin_edges(snr_range: tuple[float, float]) -> np.ndarray:
    """Geometrically spaced bin edges over the evaluated S/N range."""
    return np.geomspace(snr_range[0], snr_range[1], SNR_BINS + 1)


def powered_targets(n_mismatch: int) -> list[float]:
    """Target false-positive rates that ``n_mismatch`` mismatches can resolve."""
    return [fpr for fpr in FPR_TARGETS if fpr * n_mismatch >= MIN_EXPECTED_FALSE_POSITIVES]


def match_threshold(mismatch_distances: np.ndarray, fpr: float) -> float:
    """Distance below which a pair is called a match, letting at most ``fpr`` of the mismatches through."""
    allowed = int(fpr * mismatch_distances.size)
    return float(np.partition(mismatch_distances, allowed)[allowed])


def completeness_curve(snrs: np.ndarray, recovered: np.ndarray, edges: np.ndarray) -> list[dict]:
    """Fraction of matches recovered per S/N bin (the last bin includes its upper edge)."""
    bins = np.clip(np.searchsorted(edges, snrs, side="right") - 1, 0, len(edges) - 2)
    rows: list[dict] = []
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        in_bin = bins == index
        rows.append(
            {
                "snr_lo": float(lo),
                "snr_hi": float(hi),
                "n": int(in_bin.sum()),
                "completeness": float(recovered[in_bin].mean()) if in_bin.any() else float("nan"),
            }
        )
    return rows


def snr_at_completeness(curve: list[dict], level: float) -> float:
    """S/N at which the recovered fraction first reaches ``level``.

    Interpolated in log S/N between bin centres, on the running maximum of the
    curve. NaN when the evaluated S/N range does not bracket the level.
    """
    rows = [row for row in curve if row["n"] > 0]
    centres = np.log([np.sqrt(row["snr_lo"] * row["snr_hi"]) for row in rows])
    fraction = np.maximum.accumulate([row["completeness"] for row in rows])
    reached = np.flatnonzero(fraction >= level)
    if reached.size == 0 or reached[0] == 0:
        return float("nan")
    i = reached[0]
    t = (level - fraction[i - 1]) / (fraction[i] - fraction[i - 1])
    return float(np.exp(centres[i - 1] + t * (centres[i] - centres[i - 1])))


def per_case_metrics(distances: np.ndarray, labels: np.ndarray, cases: np.ndarray) -> dict:
    """Match-vs-single-negative-case AUC, per negative case.

    Answers "how well do we reject *this* failure mode" (e.g. hard negatives)
    instead of blending all negatives into one AUC.
    """
    distances = np.asarray(distances, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    cases = np.asarray(cases)
    positive = labels == 1

    result: dict = {}
    for case in sorted(set(cases[~positive])):
        subset = positive | (cases == case)
        sub_labels, sub_scores = labels[subset], -distances[subset]
        entry = {
            "n_negatives": int((cases == case).sum()),
            "mean_distance": float(distances[cases == case].mean()),
        }
        if np.unique(sub_labels).size == 2:
            entry["auc"] = float(roc_auc_score(sub_labels, sub_scores))
        else:
            entry["auc"] = float("nan")
        result[str(case)] = entry
    return result


def _operating_point(
    match: np.ndarray, mismatch: np.ndarray, match_snrs: np.ndarray, edges: np.ndarray, fpr: float
) -> tuple[float, list[dict], dict[str, float]]:
    """(threshold, completeness curve, statistics) at one target false-positive rate."""
    threshold = match_threshold(mismatch, fpr)
    recovered = match < threshold
    curve = completeness_curve(match_snrs, recovered, edges)
    stats = {
        "tpr": float(recovered.mean()),
        "snr50": snr_at_completeness(curve, 0.5),
        "snr90": snr_at_completeness(curve, 0.9),
    }
    return threshold, curve, stats


def _headline(
    distances: np.ndarray, labels: np.ndarray, snrs: np.ndarray, edges: np.ndarray, fprs: list[float]
) -> dict[str, float]:
    """Flat dict of every statistic that gets a confidence interval."""
    scores = -distances
    match, mismatch = distances[labels == 1], distances[labels == 0]
    stats = {
        "auc": float(roc_auc_score(labels, scores)),
        "pauc": float(roc_auc_score(labels, scores, max_fpr=PAUC_MAX_FPR)),
    }
    for fpr in fprs:
        _, _, point = _operating_point(match, mismatch, snrs[labels == 1], edges, fpr)
        stats.update({f"{name}@{fpr:g}": value for name, value in point.items()})
    return stats


def evaluation_summary(
    distances: np.ndarray, labels: np.ndarray, snrs: np.ndarray, cases: np.ndarray, snr_edges: np.ndarray
) -> dict:
    """AUC / partial-AUC intervals plus one entry per target false-positive rate.

    Intervals are 95% percentile intervals from a seeded bootstrap that
    resamples within each pair case, so the mix of mismatch types stays fixed.
    An interval is NaN unless the statistic is defined in every replicate.
    Targets the mismatches cannot resolve carry only ``powered: False``.
    """
    distances = np.asarray(distances, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    snrs = np.asarray(snrs, dtype=np.float64)
    cases = np.asarray(cases)
    match, mismatch = distances[labels == 1], distances[labels == 0]
    nan_ci = [float("nan"), float("nan")]
    if not (match.size and mismatch.size):
        return {"auc_ci": nan_ci, "pauc_ci": nan_ci, "operating_points": []}

    powered = powered_targets(mismatch.size)
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(cases == case) for case in np.unique(cases)]
    replicates: list[dict[str, float]] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        idx = np.concatenate([rng.choice(group, size=group.size) for group in groups])
        replicates.append(_headline(distances[idx], labels[idx], snrs[idx], snr_edges, powered))
    ci: dict[str, list[float]] = {}
    for key in replicates[0]:
        column = np.array([replicate[key] for replicate in replicates])
        ci[key] = [float(v) for v in np.percentile(column, [2.5, 97.5])] if np.isfinite(column).all() else nan_ci

    operating_points: list[dict] = []
    for fpr in FPR_TARGETS:
        entry: dict = {
            "fpr": fpr,
            "expected_false_positives": float(fpr * mismatch.size),
            "powered": fpr in powered,
        }
        if entry["powered"]:
            threshold, curve, stats = _operating_point(match, mismatch, snrs[labels == 1], snr_edges, fpr)
            entry["threshold_distance"] = threshold
            for name, value in stats.items():
                entry[name] = value
                entry[f"{name}_ci"] = ci[f"{name}@{fpr:g}"]
            entry["completeness"] = curve
            entry["false_positive_rate_by_case"] = {
                str(case): float(np.mean(distances[cases == case] < threshold))
                for case in np.unique(cases[labels == 0])
            }
        operating_points.append(entry)
    return {"auc_ci": ci["auc"], "pauc_ci": ci["pauc"], "operating_points": operating_points}


def combined_feature_metrics(distances: np.ndarray, agreements: np.ndarray, labels: np.ndarray) -> dict:
    """Cross-fitted [distance, mask-agreement] logistic score vs distance alone.

    Two-fold cross-fitting keeps the comparison honest: each half is scored by
    a model fitted on the other half. This is the automatic kill-criterion
    check for the two-feature verifier (spike item 2.1); compare the values
    with ``pauc`` and the operating-point ``tpr`` of the distance alone.
    """
    from sklearn.linear_model import LogisticRegression

    distances = np.asarray(distances, dtype=np.float64)
    agreements = np.asarray(agreements, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    nan_result = {"auc_combined": float("nan"), "pauc_combined": float("nan"), "tpr_combined": []}
    n = labels.size
    if n < 20 or np.unique(labels).size < 2:
        return nan_result

    features = np.stack([distances, agreements], axis=1)
    scores = np.zeros(n, dtype=np.float64)
    # Seeded permutation split: robust to any label ordering in the eval set.
    permutation = np.random.default_rng(0).permutation(n)
    fold_a = np.zeros(n, dtype=bool)
    fold_a[permutation[: n // 2]] = True
    for fit_idx, score_idx in ((fold_a, ~fold_a), (~fold_a, fold_a)):
        if np.unique(labels[fit_idx]).size < 2:
            return nan_result
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        model.fit(features[fit_idx], labels[fit_idx])
        scores[score_idx] = model.decision_function(features[score_idx])

    match, mismatch = -scores[labels == 1], -scores[labels == 0]
    return {
        "auc_combined": float(roc_auc_score(labels, scores)),
        "pauc_combined": float(roc_auc_score(labels, scores, max_fpr=PAUC_MAX_FPR)),
        "tpr_combined": [
            {"fpr": fpr, "tpr": float(np.mean(match < match_threshold(mismatch, fpr)))}
            for fpr in powered_targets(mismatch.size)
        ],
    }
