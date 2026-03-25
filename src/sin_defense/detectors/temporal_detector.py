"""Detects multi-window coordinated attacks via monotonic trends, autocorrelation, and z-score bursts."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sin_defense.features.schema import FeatureBundle
from .schema import DetectionResult

logger = logging.getLogger(__name__)

# Features monitored for temporal coordination signals.
_MONITORED = ("num_edges", "density", "avg_clustering", "largest_wcc_fraction")


def _pearson(x: list[float]) -> float:
    """Pearson autocorrelation (lag-1) of a sequence.

    Returns the correlation between x[:-1] and x[1:].
    Returns 0.0 for sequences shorter than 3 or with zero variance.
    """
    if len(x) < 3:
        return 0.0
    a = np.asarray(x[:-1], dtype=float)
    b = np.asarray(x[1:], dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _monotonic_score(values: list[float]) -> float:
    """Score for a sustained monotonic decrease.

    Returns 1.0 if the entire sequence is strictly decreasing,
    0.0 if it is entirely increasing, and a fraction otherwise.
    """
    if len(values) < 2:
        return 0.0
    decreasing = sum(1 for a, b in zip(values, values[1:]) if b < a)
    return decreasing / (len(values) - 1)


def _burst_score(current_zscore: float, historical_abs_zscores: list[float]) -> float:
    """Return normalised score for an anomalous z-score burst.

    A burst is when |current| > mean(|historical|) + 1.5 * std(|historical|).
    Score is sigmoid-transformed excess above the threshold.
    """
    if len(historical_abs_zscores) < 2:
        return 0.0
    hist = np.asarray(historical_abs_zscores, dtype=float)
    mu, sigma = float(np.mean(hist)), float(np.std(hist))
    excess = abs(current_zscore) - (mu + 1.5 * sigma)
    if excess <= 0:
        return 0.0
    # sigmoid of excess (scale so excess=1 → score≈0.73)
    return float(1.0 / (1.0 + np.exp(-excess)))


@dataclass
class TemporalCoordinationDetector:
    """Scores each window for coordinated multi-window attacks (monotonic trend + autocorr + burst)."""

    lookback: int = 6
    monotonic_weight: float = 0.4
    correlation_weight: float = 0.3
    burst_weight: float = 0.3
    detection_threshold: float = 0.45

    # Internal rolling buffers; populated during detect().
    _feature_history: dict[str, deque] = field(
        default_factory=dict, init=False, repr=False
    )
    _zscore_history: deque = field(default_factory=deque, init=False, repr=False)

    DETECTOR_TYPE = "temporal_coordination"

    def __post_init__(self) -> None:
        total = self.monotonic_weight + self.correlation_weight + self.burst_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.3f}. "
                "Adjust monotonic_weight, correlation_weight, burst_weight."
            )
        if not (0.0 < self.detection_threshold <= 1.0):
            raise ValueError("detection_threshold must be in (0, 1].")
        if self.lookback < 2:
            raise ValueError("lookback must be >= 2.")
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self._feature_history = {
            name: deque(maxlen=self.lookback) for name in _MONITORED
        }
        self._zscore_history = deque(maxlen=self.lookback)

    def detect(self, bundles: list[FeatureBundle]) -> list[DetectionResult]:
        """Score each bundle for temporal coordination attacks. Resets state each call."""
        self._reset_buffers()
        results = []
        for bundle in bundles:
            result = self._score_one(bundle)
            results.append(result)
            self._update_buffers(bundle)

        n_flagged = sum(1 for r in results if r.label)
        logger.info(
            "TemporalCoordinationDetector: %d/%d windows flagged (threshold=%.2f).",
            n_flagged, len(results), self.detection_threshold,
        )
        return results

    def _update_buffers(self, bundle: FeatureBundle) -> None:
        flat = bundle.to_flat_dict()
        for name in _MONITORED:
            val = flat.get(name, 0.0)
            self._feature_history[name].append(float(val))
        edge_z = float(flat.get("edge_zscore", 0.0))
        self._zscore_history.append(edge_z)

    def _score_one(self, bundle: FeatureBundle) -> DetectionResult:
        flat = bundle.to_flat_dict()

        mono_scores = []
        for name in _MONITORED:
            hist = list(self._feature_history[name])
            if len(hist) >= 2:
                mono_scores.append(_monotonic_score(hist))
        mono = float(np.mean(mono_scores)) if mono_scores else 0.0

        edge_hist = list(self._feature_history["num_edges"])
        corr = _pearson(edge_hist)
        # corr=-1 (monotone decrease) → score 1.0; corr=+1 → score 0.0
        corr_score = float((1.0 - corr) / 2.0)

        current_z = float(flat.get("edge_zscore", 0.0))
        burst = _burst_score(current_z, list(self._zscore_history))

        coordination_score = (
            self.monotonic_weight * mono
            + self.correlation_weight * corr_score
            + self.burst_weight * burst
        )
        coordination_score = float(np.clip(coordination_score, 0.0, 1.0))

        label = coordination_score >= self.detection_threshold

        rationale: dict[str, Any] = {
            "detector_type": self.DETECTOR_TYPE,
            "top_technique": "COORDINATED" if label else "NONE",
            "coordination_score": coordination_score,
            "monotonic_score": mono,
            "correlation_score": corr_score,
            "burst_score": burst,
            "lag1_pearson": corr,
            "lookback_used": len(edge_hist),
        }

        return DetectionResult(
            window_index=bundle.window_index,
            window_start=bundle.window_start,
            dataset_name=bundle.static.dataset_name,
            attack_score=coordination_score,
            label=label,
            confidence=coordination_score,
            rationale=rationale,
        )
