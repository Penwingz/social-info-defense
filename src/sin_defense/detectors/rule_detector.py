"""Rule-based detector: ports the 8 ROAM/DICE/GUARDIAN/SELADON/SHRINK/T-ROAM/TAME/FADE
signatures into a typed, modular, testable architecture.

Each technique is represented as a TechniqueSignature (a list of RuleConditions).
The detector evaluates every bundle against every signature, returns a
DetectionResult per window carrying scores and rationale.

Design principles
-----------------
- Rules operate on FeatureBundle.to_flat_dict() so adding new features is zero-friction.
- Temporal signatures (T-ROAM, TAME, FADE) are only evaluated when TemporalFeatures
  are present; otherwise they contribute 0.0 to the aggregate score.
- Confidence = max technique score; attack_score = weighted average of all scores.
- detection_threshold controls the binary label decision.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from sin_defense.features.schema import FeatureBundle
from .schema import DetectionResult

logger = logging.getLogger(__name__)

Operator = Literal["lt", "gt", "eq", "neq", "abs_gt"]


@dataclass(frozen=True)
class RuleCondition:
    """A single threshold condition on one feature.

    Operators
    ---------
    lt     : feature_value < threshold
    gt     : feature_value > threshold
    eq     : |feature_value - threshold| < 1e-3
    neq    : |feature_value - threshold| >= 1e-3
    abs_gt : |feature_value| > threshold  (for anomaly z-scores)
    """

    feature: str
    operator: Operator
    threshold: float
    weight: float = 1.0  # relative importance within a signature


@dataclass(frozen=True)
class TechniqueSignature:
    """Named set of RuleConditions that together describe one hiding technique.

    Args:
        name        : Technique identifier (e.g. "ROAM").
        conditions  : List of RuleConditions that must be checked.
        is_temporal : If True, only evaluated when TemporalFeatures are available.
        description : Human-readable summary used in rationale output.
    """

    name: str
    conditions: tuple[RuleCondition, ...]
    is_temporal: bool = False
    description: str = ""


# ---------------------------------------------------------------------------
# Canonical signature definitions
# (thresholds calibrated to relative / z-score features to remain dataset-agnostic)
# ---------------------------------------------------------------------------

_SIGNATURES: tuple[TechniqueSignature, ...] = (
    # ROAM — Removing One Arc at a time to reduce betweenness while preserving degree
    TechniqueSignature(
        name="ROAM",
        description="Strategic edge removal to hide a node's betweenness centrality.",
        conditions=(
            RuleCondition("rel_delta_num_edges", "lt", -0.08),   # edges removed
            RuleCondition("delta_degree_mean", "gt", -0.05),      # degree barely changes
            RuleCondition("delta_avg_clustering", "lt", -0.03),   # clustering decreases
            RuleCondition("delta_largest_wcc_fraction", "gt", -0.05),  # connectivity held
        ),
    ),
    # DICE — Disconnect community bridges to hide community structure
    TechniqueSignature(
        name="DICE",
        description="Removal of cross-community edges to obscure community membership.",
        conditions=(
            RuleCondition("rel_delta_num_edges", "lt", -0.08),    # edges removed
            RuleCondition("delta_avg_clustering", "lt", -0.03),   # clustering drops
            RuleCondition("delta_degree_assortativity", "gt", 0.03),  # assort. rises (communities isolate)
            RuleCondition("delta_largest_wcc_fraction", "gt", -0.08), # WCC mostly intact
        ),
    ),
    # GUARDIAN — Add edges to reduce centrality uniqueness
    TechniqueSignature(
        name="GUARDIAN",
        description="Edge addition to dilute the target node's structural uniqueness.",
        conditions=(
            RuleCondition("rel_delta_num_edges", "gt", 0.05),     # edges added
            RuleCondition("delta_degree_std", "lt", -0.03),       # degree distribution flattens
            RuleCondition("delta_degree_assortativity", "gt", 0.05),  # assortativity increases
        ),
    ),
    # SELADON — Leverage structural equivalence to blend a node in
    TechniqueSignature(
        name="SELADON",
        description="Edge rewiring to create structural equivalence around a target node.",
        conditions=(
            RuleCondition("rel_delta_num_edges", "gt", 0.03),     # net edge addition
            RuleCondition("delta_avg_clustering", "gt", 0.03),    # clustering increases
            RuleCondition("delta_degree_std", "lt", -0.03),       # degree std decreases
            RuleCondition("delta_degree_assortativity", "gt", 0.08),  # high assortativity jump
        ),
    ),
    # SHRINK — Aggressive edge removal while preserving function
    TechniqueSignature(
        name="SHRINK",
        description="Optimization-based removal of edges to minimise network footprint.",
        conditions=(
            RuleCondition("rel_delta_num_edges", "lt", -0.10),    # significant removal
            RuleCondition("delta_avg_clustering", "lt", -0.05),   # clustering drops noticeably
            RuleCondition("delta_largest_wcc_fraction", "gt", -0.10),  # connectivity preserved
        ),
    ),
    # T-ROAM — Temporal ROAM: coordinated edge removal across time windows
    TechniqueSignature(
        name="T-ROAM",
        description="Temporally distributed ROAM: edge removal spread across multiple windows.",
        is_temporal=True,
        conditions=(
            RuleCondition("rel_delta_num_edges", "lt", -0.08),    # edges removed
            RuleCondition("edge_zscore", "lt", -1.5),             # statistically anomalous drop
            RuleCondition("density_zscore", "lt", -1.0),          # density also anomalous
        ),
    ),
    # TAME — Temporal Activity Manipulation: shift edges between windows
    TechniqueSignature(
        name="TAME",
        description="Timing manipulation: edges shifted across time windows to flatten activity.",
        is_temporal=True,
        conditions=(
            RuleCondition("edge_zscore", "abs_gt", 1.5),          # large z-score anomaly
            RuleCondition("rel_delta_num_edges", "gt", -0.03),    # net edge count barely changes
            RuleCondition("density_zscore", "abs_gt", 1.0),       # density anomalous
        ),
    ),
    # FADE — Frequency-based Activity Distribution: smooth out high-activity windows
    TechniqueSignature(
        name="FADE",
        description="Activity redistribution: high-activity windows flattened to hide spikes.",
        is_temporal=True,
        conditions=(
            RuleCondition("clustering_zscore", "lt", -1.0),       # clustering anomaly
            RuleCondition("degree_std_zscore", "lt", -0.8),       # degree distribution smoothed
            RuleCondition("rel_delta_num_edges", "gt", -0.03),    # little net edge change
        ),
    ),
)


def _eval_condition(value: float, cond: RuleCondition) -> bool:
    """Return True if ``value`` satisfies ``cond``."""
    t = cond.threshold
    op = cond.operator
    if op == "lt":
        return value < t
    if op == "gt":
        return value > t
    if op == "eq":
        return abs(value - t) < 1e-3
    if op == "neq":
        return abs(value - t) >= 1e-3
    if op == "abs_gt":
        return abs(value) > t
    raise ValueError(f"Unknown operator: {op!r}")


def _score_signature(
    flat: dict[str, Any],
    sig: TechniqueSignature,
) -> tuple[float, list[str]]:
    """Evaluate one TechniqueSignature against a flat feature dict.

    Returns
    -------
    score      : Weighted fraction of conditions satisfied ∈ [0, 1].
    fired      : List of condition feature names that were satisfied.
    """
    total_weight = 0.0
    matched_weight = 0.0
    fired: list[str] = []

    for cond in sig.conditions:
        if cond.feature not in flat:
            # Feature missing — skip condition but don't penalise.
            continue
        total_weight += cond.weight
        if _eval_condition(float(flat[cond.feature]), cond):
            matched_weight += cond.weight
            fired.append(cond.feature)

    if total_weight == 0.0:
        return 0.0, fired
    return matched_weight / total_weight, fired


class RuleBasedDetector:
    """Evaluate all 8 rule signatures against a sequence of FeatureBundles.

    Args:
        detection_threshold : Minimum attack_score to set ``label=True`` (default 0.5).
        signatures          : Tuple of TechniqueSignature objects.  Defaults to all 8
                              canonical signatures.  Override for ablation studies.
    """

    DETECTOR_TYPE = "rule_based"

    def __init__(
        self,
        detection_threshold: float = 0.5,
        signatures: tuple[TechniqueSignature, ...] | None = None,
    ) -> None:
        if not (0.0 < detection_threshold <= 1.0):
            raise ValueError("detection_threshold must be in (0, 1].")
        self.detection_threshold = detection_threshold
        self.signatures = signatures if signatures is not None else _SIGNATURES

    def detect(self, bundles: list[FeatureBundle]) -> list[DetectionResult]:
        """Run all signatures over every bundle and return one DetectionResult per window.

        Args:
            bundles: Ordered list of FeatureBundle objects from FeaturePipeline.

        Returns:
            Parallel list of DetectionResult objects.
        """
        results = []
        for bundle in bundles:
            result = self._detect_one(bundle)
            results.append(result)

        n_flagged = sum(1 for r in results if r.label)
        logger.info(
            "RuleBasedDetector: %d/%d windows flagged (threshold=%.2f).",
            n_flagged,
            len(results),
            self.detection_threshold,
        )
        return results

    def _detect_one(self, bundle: FeatureBundle) -> DetectionResult:
        flat = bundle.to_flat_dict()
        has_temporal = bundle.temporal is not None

        per_technique: dict[str, float] = {}
        per_fired: dict[str, list[str]] = {}

        for sig in self.signatures:
            if sig.is_temporal and not has_temporal:
                per_technique[sig.name] = 0.0
                per_fired[sig.name] = []
                continue
            score, fired = _score_signature(flat, sig)
            per_technique[sig.name] = score
            per_fired[sig.name] = fired

        # Aggregate: mean of all technique scores.
        attack_score = sum(per_technique.values()) / max(len(per_technique), 1)
        attack_score = min(max(attack_score, 0.0), 1.0)

        # Confidence = highest single-technique score (best rule match).
        top_name = max(per_technique, key=lambda k: per_technique[k])
        confidence = per_technique[top_name]

        label = attack_score >= self.detection_threshold

        rationale: dict[str, Any] = {
            "detector_type": self.DETECTOR_TYPE,
            "top_technique": top_name,
            "top_technique_score": per_technique[top_name],
            "technique_scores": per_technique,
            "fired_conditions": per_fired,
            "has_temporal_features": has_temporal,
        }

        return DetectionResult(
            window_index=bundle.window_index,
            window_start=bundle.window_start,
            dataset_name=bundle.static.dataset_name,
            attack_score=attack_score,
            label=label,
            confidence=confidence,
            rationale=rationale,
        )
