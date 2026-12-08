"""Distance-to-probability calibration (Platt scaling).

v1 reported ``max(0, 1 - d/margin)`` as a "confidence", which is uncalibrated
and forces every downstream script to know the training margin. Instead we fit
a logistic map P(match | d) = sigmoid(slope * d + intercept) on held-out
evaluation distances and store the two floats inside the checkpoint.

``fit_and_score`` fits on one half of a class-balanced subsample of the
evaluation set and reports Brier score and expected calibration error on the
other half, so the reported calibration quality is not measured on the data
the calibrators were fitted to. P(match) therefore assumes equal prior odds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DistanceCalibrator:
    slope: float
    intercept: float

    @classmethod
    def fit(cls, distances: np.ndarray, labels: np.ndarray) -> "DistanceCalibrator | None":
        """Fit Platt scaling; returns None when labels are degenerate."""
        distances = np.asarray(distances, dtype=np.float64).reshape(-1, 1)
        labels = np.asarray(labels, dtype=np.int64)
        if np.unique(labels).size < 2:
            return None
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        model.fit(distances, labels)
        return cls(slope=float(model.coef_[0][0]), intercept=float(model.intercept_[0]))

    def predict_proba(self, distance: np.ndarray | float) -> np.ndarray | float:
        z = self.slope * np.asarray(distance, dtype=np.float64) + self.intercept
        p = 1.0 / (1.0 + np.exp(-z))
        return float(p) if np.isscalar(distance) else p

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "DistanceCalibrator":
        return cls(slope=float(payload["slope"]), intercept=float(payload["intercept"]))


@dataclass(frozen=True)
class PairCalibrator:
    """Two-feature verifier: P(match | distance, mask_agreement).

    The decoder's predicted signal masks for the two sites should agree for a
    true coincidence; their soft-IoU is combined with the latent distance in a
    logistic model (spike item 2.1). Stored in the checkpoint next to the
    distance-only calibrator so downstream scripts can prefer it when present.
    """

    w_distance: float
    w_agreement: float
    intercept: float

    @classmethod
    def fit(cls, distances: np.ndarray, agreements: np.ndarray, labels: np.ndarray) -> "PairCalibrator | None":
        distances = np.asarray(distances, dtype=np.float64)
        agreements = np.asarray(agreements, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if np.unique(labels).size < 2:
            return None
        from sklearn.linear_model import LogisticRegression

        features = np.stack([distances, agreements], axis=1)
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        model.fit(features, labels)
        return cls(
            w_distance=float(model.coef_[0][0]),
            w_agreement=float(model.coef_[0][1]),
            intercept=float(model.intercept_[0]),
        )

    def predict_proba(self, distance: np.ndarray | float, agreement: np.ndarray | float) -> np.ndarray | float:
        z = (
            self.w_distance * np.asarray(distance, dtype=np.float64)
            + self.w_agreement * np.asarray(agreement, dtype=np.float64)
            + self.intercept
        )
        p = 1.0 / (1.0 + np.exp(-z))
        return float(p) if np.isscalar(distance) else p

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "PairCalibrator":
        return cls(
            w_distance=float(payload["w_distance"]),
            w_agreement=float(payload["w_agreement"]),
            intercept=float(payload["intercept"]),
        )


def calibration_scores(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """Brier score and expected calibration error over ten equal-width probability bins."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    bins = np.minimum((probabilities * 10).astype(int), 9)
    ece = 0.0
    for index in np.unique(bins):
        in_bin = bins == index
        ece += in_bin.mean() * abs(probabilities[in_bin].mean() - labels[in_bin].mean())
    return {"brier": float(np.mean((probabilities - labels) ** 2)), "ece": float(ece)}


def fit_and_score(
    distances: np.ndarray, agreements: np.ndarray, labels: np.ndarray
) -> tuple[DistanceCalibrator | None, PairCalibrator | None, dict | None]:
    """Fit both calibrators on half of a class-balanced subsample; score them on the other half.

    The subsample holds equal numbers of matches and mismatches drawn at
    random (seeded), which makes P(match) refer to equal prior odds whatever
    the class mix of the evaluation set. Returns (None, None, None) when a
    class has fewer than two pairs.
    """
    distances = np.asarray(distances, dtype=np.float64)
    agreements = np.asarray(agreements, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(0)
    match, mismatch = (rng.permutation(np.flatnonzero(labels == value)) for value in (1, 0))
    n = min(match.size, mismatch.size)
    if n < 2:
        return None, None, None
    half = n // 2
    fit = np.concatenate([match[:half], mismatch[:half]])
    held_out = np.concatenate([match[half:n], mismatch[half:n]])

    distance_calibrator = DistanceCalibrator.fit(distances[fit], labels[fit])
    pair_calibrator = PairCalibrator.fit(distances[fit], agreements[fit], labels[fit])
    report = {
        "n_fit": int(fit.size),
        "n_held_out": int(held_out.size),
        "distance": calibration_scores(distance_calibrator.predict_proba(distances[held_out]), labels[held_out]),
        "pair": calibration_scores(
            pair_calibrator.predict_proba(distances[held_out], agreements[held_out]), labels[held_out]
        ),
    }
    return distance_calibrator, pair_calibrator, report
