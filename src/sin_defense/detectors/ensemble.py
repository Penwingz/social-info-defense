"""Ensemble detector: combines rule-based and temporal coordination detectors.

Aggregates DetectionResult objects from multiple sub-detectors using a
configurable weighted average of their attack_scores.  Each sub-detector
runs independently; the ensemble score is:

    ensemble_score = sum(weight_i * score_i) / sum(weight_i)

The final label is set when ensemble_score >= detection_threshold.

Architecture
------------
- Sub-detectors are registered as (detector, weight) pairs.
- Any detector with a ``detect(list[FeatureBundle]) -> list[DetectionResult]``
  interface is valid — rule-based, temporal, or future learned detectors.
- The rationale carries per-detector scores and the top contributor.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from sin_defense.features.schema import FeatureBundle
from .schema import DetectionResult

logger = logging.getLogger(__name__)


class Detector(Protocol):
    """Structural protocol for any detector component."""

    def detect(self, bundles: list[FeatureBundle]) -> list[DetectionResult]: ...


@dataclass
class WeightedDetector:
    """A detector paired with its ensemble weight."""

    detector: Detector
    weight: float
    name: str

    def __post_init__(self) -> None:
        if self.weight <= 0.0:
            raise ValueError(f"Detector weight must be > 0, got {self.weight!r}.")


class EnsembleDetector:
    """Weighted ensemble of heterogeneous detectors.

    Args:
        members           : List of WeightedDetector entries.
        detection_threshold: Minimum ensemble score to flag a window (default 0.45).
    """

    DETECTOR_TYPE = "ensemble"

    def __init__(
        self,
        members: list[WeightedDetector],
        detection_threshold: float = 0.45,
    ) -> None:
        if not members:
            raise ValueError("EnsembleDetector requires at least one member detector.")
        if not (0.0 < detection_threshold <= 1.0):
            raise ValueError("detection_threshold must be in (0, 1].")
        self.members = members
        self.detection_threshold = detection_threshold

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def default(
        cls,
        rule_weight: float = 0.6,
        temporal_weight: float = 0.4,
        detection_threshold: float = 0.45,
    ) -> "EnsembleDetector":
        """Build the standard two-detector ensemble used in the MVP.

        Imports lazily to avoid circular dependencies at module load time.
        """
        from .rule_detector import RuleBasedDetector
        from .temporal_detector import TemporalCoordinationDetector

        return cls(
            members=[
                WeightedDetector(RuleBasedDetector(), weight=rule_weight, name="rule"),
                WeightedDetector(TemporalCoordinationDetector(), weight=temporal_weight, name="temporal"),
            ],
            detection_threshold=detection_threshold,
        )

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------

    def detect(self, bundles: list[FeatureBundle]) -> list[DetectionResult]:
        """Run all member detectors and merge scores.

        Args:
            bundles: Chronologically ordered list of FeatureBundle objects.

        Returns:
            List of merged DetectionResult, one per window.
        """
        if not bundles:
            return []

        # Collect results per member.
        all_results: list[tuple[WeightedDetector, list[DetectionResult]]] = []
        for member in self.members:
            results = member.detector.detect(bundles)
            if len(results) != len(bundles):
                raise RuntimeError(
                    f"Detector {member.name!r} returned {len(results)} results "
                    f"for {len(bundles)} bundles."
                )
            all_results.append((member, results))

        total_weight = sum(m.weight for m in self.members)
        merged = []

        for i, bundle in enumerate(bundles):
            per_detector_scores: dict[str, float] = {}
            ensemble_score = 0.0

            for member, results in all_results:
                s = results[i].attack_score
                per_detector_scores[member.name] = s
                ensemble_score += member.weight * s

            ensemble_score /= total_weight
            ensemble_score = float(np.clip(ensemble_score, 0.0, 1.0))

            # Top contributor is the member with the highest weighted contribution.
            top_name = max(
                per_detector_scores,
                key=lambda n: per_detector_scores[n],
            )

            rationale: dict[str, Any] = {
                "detector_type": self.DETECTOR_TYPE,
                "top_technique": top_name,
                "per_detector_scores": per_detector_scores,
                "ensemble_weights": {m.name: m.weight for m in self.members},
                "total_weight": total_weight,
            }

            merged.append(
                DetectionResult(
                    window_index=bundle.window_index,
                    window_start=bundle.window_start,
                    dataset_name=bundle.static.dataset_name,
                    attack_score=ensemble_score,
                    label=ensemble_score >= self.detection_threshold,
                    confidence=ensemble_score,
                    rationale=rationale,
                )
            )

        n_flagged = sum(1 for r in merged if r.label)
        logger.info(
            "EnsembleDetector: %d/%d windows flagged (threshold=%.2f).",
            n_flagged, len(merged), self.detection_threshold,
        )
        return merged
