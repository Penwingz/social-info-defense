"""Tests for src/sin_defense/detectors/rule_detector.py

Covers:
- DetectionResult schema validation
- RuleCondition operator evaluation
- TechniqueSignature scoring (all 5 operators)
- RuleBasedDetector on clean vs attacked synthetic windows
- Rationale structure and required keys
- Temporal signature gating (skipped when no temporal features)
- Threshold sensitivity
- Full pipeline integration (data → features → detection)
"""

from __future__ import annotations

from datetime import datetime

import networkx as nx
import numpy as np
import pytest

from sin_defense.data import TemporalWindowBuilder, WikiTalkLoader
from sin_defense.detectors import (
    DetectionResult,
    RuleBasedDetector,
    RuleCondition,
    TechniqueSignature,
)
from sin_defense.detectors.rule_detector import _eval_condition, _score_signature
from sin_defense.features import FeaturePipeline
from sin_defense.features.schema import FeatureBundle, StaticFeatures, TemporalFeatures


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _static(
    window_index: int = 0,
    num_nodes: int = 50,
    num_edges: int = 100,
    density: float = 0.04,
    avg_clustering: float = 0.2,
    degree_std: float = 3.0,
    degree_assortativity: float = 0.0,
) -> StaticFeatures:
    return StaticFeatures(
        window_index=window_index,
        window_start=datetime(2010, 1 + window_index, 1),
        window_end=datetime(2010, 1 + window_index, 28),
        dataset_name="test",
        num_nodes=num_nodes,
        num_edges=num_edges,
        density=density,
        avg_clustering=avg_clustering,
        degree_std=degree_std,
        degree_assortativity=degree_assortativity,
        num_weakly_connected_components=1,
        largest_wcc_fraction=0.95,
    )


def _temporal(
    window_index: int = 1,
    rel_delta_num_edges: float = 0.0,
    delta_avg_clustering: float = 0.0,
    delta_degree_std: float = 0.0,
    delta_degree_assortativity: float = 0.0,
    delta_degree_mean: float = 0.0,
    delta_largest_wcc_fraction: float = 0.0,
    edge_zscore: float = 0.0,
    density_zscore: float = 0.0,
    clustering_zscore: float = 0.0,
    degree_std_zscore: float = 0.0,
) -> TemporalFeatures:
    return TemporalFeatures(
        window_index=window_index,
        window_start=datetime(2010, 1 + window_index, 1),
        dataset_name="test",
        rel_delta_num_edges=rel_delta_num_edges,
        delta_avg_clustering=delta_avg_clustering,
        delta_degree_std=delta_degree_std,
        delta_degree_assortativity=delta_degree_assortativity,
        delta_degree_mean=delta_degree_mean,
        delta_largest_wcc_fraction=delta_largest_wcc_fraction,
        edge_zscore=edge_zscore,
        density_zscore=density_zscore,
        clustering_zscore=clustering_zscore,
        degree_std_zscore=degree_std_zscore,
    )


def _bundle(
    window_index: int = 1,
    rel_delta_num_edges: float = 0.0,
    delta_avg_clustering: float = 0.0,
    delta_degree_std: float = 0.0,
    delta_degree_assortativity: float = 0.0,
    edge_zscore: float = 0.0,
    density_zscore: float = 0.0,
    clustering_zscore: float = 0.0,
    degree_std_zscore: float = 0.0,
    with_temporal: bool = True,
) -> FeatureBundle:
    sf = _static(window_index=window_index)
    tf = (
        _temporal(
            window_index=window_index,
            rel_delta_num_edges=rel_delta_num_edges,
            delta_avg_clustering=delta_avg_clustering,
            delta_degree_std=delta_degree_std,
            delta_degree_assortativity=delta_degree_assortativity,
            edge_zscore=edge_zscore,
            density_zscore=density_zscore,
            clustering_zscore=clustering_zscore,
            degree_std_zscore=degree_std_zscore,
        )
        if with_temporal
        else None
    )
    return FeatureBundle(static=sf, temporal=tf)


# ---------------------------------------------------------------------------
# DetectionResult schema
# ---------------------------------------------------------------------------


def test_detection_result_valid() -> None:
    r = DetectionResult(
        window_index=0,
        window_start=datetime(2010, 1, 1),
        dataset_name="test",
        attack_score=0.6,
        label=True,
        confidence=0.7,
        rationale={"detector_type": "rule_based", "top_technique": "ROAM"},
    )
    assert r.attack_score == 0.6
    assert r.label is True


def test_detection_result_bad_score() -> None:
    with pytest.raises(ValueError, match="attack_score"):
        DetectionResult(
            window_index=0,
            window_start=datetime(2010, 1, 1),
            dataset_name="test",
            attack_score=1.5,  # out of range
            label=True,
            confidence=0.5,
        )


def test_detection_result_bad_confidence() -> None:
    with pytest.raises(ValueError, match="confidence"):
        DetectionResult(
            window_index=0,
            window_start=datetime(2010, 1, 1),
            dataset_name="test",
            attack_score=0.5,
            label=True,
            confidence=-0.1,  # out of range
        )


# ---------------------------------------------------------------------------
# _eval_condition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op,val,thr,expected", [
    ("lt", -0.1, 0.0, True),
    ("lt", 0.1, 0.0, False),
    ("gt", 0.1, 0.0, True),
    ("gt", -0.1, 0.0, False),
    ("eq", 0.0005, 0.0, True),
    ("eq", 0.1, 0.0, False),
    ("neq", 0.1, 0.0, True),
    ("neq", 0.0, 0.0, False),
    ("abs_gt", -2.0, 1.5, True),
    ("abs_gt", 2.0, 1.5, True),
    ("abs_gt", 0.5, 1.5, False),
])
def test_eval_condition_operators(op, val, thr, expected) -> None:
    cond = RuleCondition(feature="x", operator=op, threshold=thr)
    assert _eval_condition(val, cond) == expected


def test_eval_condition_unknown_op() -> None:
    cond = RuleCondition(feature="x", operator="bad_op", threshold=0.0)  # type: ignore
    with pytest.raises(ValueError, match="Unknown operator"):
        _eval_condition(0.0, cond)


# ---------------------------------------------------------------------------
# _score_signature
# ---------------------------------------------------------------------------


def test_score_signature_all_match() -> None:
    sig = TechniqueSignature(
        name="TEST",
        conditions=(
            RuleCondition("a", "lt", 0.0),
            RuleCondition("b", "gt", 0.0),
        ),
    )
    flat = {"a": -1.0, "b": 1.0}
    score, fired = _score_signature(flat, sig)
    assert score == pytest.approx(1.0)
    assert set(fired) == {"a", "b"}


def test_score_signature_none_match() -> None:
    sig = TechniqueSignature(
        name="TEST",
        conditions=(RuleCondition("a", "lt", 0.0),),
    )
    flat = {"a": 1.0}  # 1.0 is NOT < 0.0
    score, fired = _score_signature(flat, sig)
    assert score == pytest.approx(0.0)
    assert fired == []


def test_score_signature_missing_feature_ignored() -> None:
    sig = TechniqueSignature(
        name="TEST",
        conditions=(
            RuleCondition("present", "lt", 0.0),
            RuleCondition("missing", "lt", 0.0),
        ),
    )
    flat = {"present": -1.0}  # "missing" not in flat
    score, fired = _score_signature(flat, sig)
    # Only 1 evaluatable condition, and it fires → score=1.0
    assert score == pytest.approx(1.0)
    assert fired == ["present"]


def test_score_signature_weighted() -> None:
    sig = TechniqueSignature(
        name="TEST",
        conditions=(
            RuleCondition("a", "gt", 0.0, weight=3.0),  # fires
            RuleCondition("b", "gt", 0.0, weight=1.0),  # does NOT fire
        ),
    )
    flat = {"a": 1.0, "b": -1.0}
    score, fired = _score_signature(flat, sig)
    assert score == pytest.approx(3.0 / 4.0)
    assert "a" in fired
    assert "b" not in fired


# ---------------------------------------------------------------------------
# RuleBasedDetector — basic API
# ---------------------------------------------------------------------------


def test_detector_output_length() -> None:
    bundles = [_bundle(i) for i in range(10)]
    detector = RuleBasedDetector()
    results = detector.detect(bundles)
    assert len(results) == 10


def test_detector_result_types() -> None:
    bundles = [_bundle(i) for i in range(5)]
    for r in RuleBasedDetector().detect(bundles):
        assert isinstance(r, DetectionResult)
        assert 0.0 <= r.attack_score <= 1.0
        assert 0.0 <= r.confidence <= 1.0
        assert isinstance(r.label, bool)


def test_detector_rationale_required_keys() -> None:
    bundles = [_bundle(0)]
    r = RuleBasedDetector().detect(bundles)[0]
    assert "detector_type" in r.rationale
    assert "top_technique" in r.rationale
    assert "technique_scores" in r.rationale
    assert "fired_conditions" in r.rationale
    assert r.rationale["detector_type"] == "rule_based"


def test_detector_empty_input() -> None:
    results = RuleBasedDetector().detect([])
    assert results == []


def test_detector_bad_threshold() -> None:
    with pytest.raises(ValueError, match="detection_threshold"):
        RuleBasedDetector(detection_threshold=0.0)


# ---------------------------------------------------------------------------
# Attack signal: ROAM-like window should score higher than clean window
# ---------------------------------------------------------------------------


def test_roam_attack_scores_higher_than_clean() -> None:
    clean = _bundle(
        rel_delta_num_edges=0.02,   # slight growth — no removal
        delta_avg_clustering=0.01,  # clustering stable
        edge_zscore=0.1,
    )
    attacked = _bundle(
        rel_delta_num_edges=-0.15,  # edges removed
        delta_avg_clustering=-0.08, # clustering drops
        edge_zscore=-1.8,
    )
    detector = RuleBasedDetector(detection_threshold=0.3)
    r_clean = detector.detect([clean])[0]
    r_attack = detector.detect([attacked])[0]
    assert r_attack.attack_score > r_clean.attack_score


def test_guardian_attack_detected() -> None:
    """GUARDIAN: edge addition + degree_std decrease + assortativity increase."""
    bundle = _bundle(
        rel_delta_num_edges=0.12,         # edges added
        delta_degree_std=-0.08,           # degree distribution flattens
        delta_degree_assortativity=0.10,  # assortativity rises
    )
    detector = RuleBasedDetector(detection_threshold=0.2)
    result = detector.detect([bundle])[0]
    # GUARDIAN should be among the top scorers
    scores = result.rationale["technique_scores"]
    assert scores["GUARDIAN"] > 0.5


def test_seladon_attack_detected() -> None:
    """SELADON: edge addition + clustering up + degree_std down + high assortativity jump."""
    bundle = _bundle(
        rel_delta_num_edges=0.08,
        delta_avg_clustering=0.07,
        delta_degree_std=-0.06,
        delta_degree_assortativity=0.12,
    )
    scores = RuleBasedDetector().detect([bundle])[0].rationale["technique_scores"]
    assert scores["SELADON"] > 0.5


def test_tame_temporal_flags_when_temporal_present() -> None:
    """TAME: large z-score anomaly with minimal net edge change."""
    bundle = _bundle(
        rel_delta_num_edges=-0.01,  # net edge count barely changes
        edge_zscore=2.5,            # anomalous timing spike
        density_zscore=1.8,
        with_temporal=True,
    )
    scores = RuleBasedDetector().detect([bundle])[0].rationale["technique_scores"]
    assert scores["TAME"] > 0.5


def test_temporal_signatures_zero_without_temporal_features() -> None:
    """T-ROAM, TAME, FADE must contribute 0.0 when no temporal features exist."""
    bundle = _bundle(with_temporal=False)
    r = RuleBasedDetector().detect([bundle])[0]
    scores = r.rationale["technique_scores"]
    for temporal_sig in ("T-ROAM", "TAME", "FADE"):
        assert scores[temporal_sig] == 0.0
    assert r.rationale["has_temporal_features"] is False


# ---------------------------------------------------------------------------
# Threshold sensitivity
# ---------------------------------------------------------------------------


def test_threshold_controls_label() -> None:
    """Same bundle should flip label as threshold moves above/below attack_score."""
    bundle = _bundle(
        rel_delta_num_edges=-0.12,
        delta_avg_clustering=-0.06,
        edge_zscore=-2.0,
        density_zscore=-1.8,
    )
    r_low = RuleBasedDetector(detection_threshold=0.1).detect([bundle])[0]
    r_high = RuleBasedDetector(detection_threshold=0.99).detect([bundle])[0]
    # Low threshold → easy to flag.
    assert r_low.label is True
    # High threshold → much harder to flag.
    assert r_high.label is False


# ---------------------------------------------------------------------------
# Custom signatures (ablation)
# ---------------------------------------------------------------------------


def test_custom_signature_override() -> None:
    """Detector accepts a custom signature tuple for ablation studies."""
    custom = (
        TechniqueSignature(
            name="CUSTOM",
            conditions=(RuleCondition("rel_delta_num_edges", "lt", -0.05),),
        ),
    )
    bundle = _bundle(rel_delta_num_edges=-0.20)
    detector = RuleBasedDetector(signatures=custom, detection_threshold=0.5)
    results = detector.detect([bundle])
    assert results[0].rationale["technique_scores"]["CUSTOM"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Full pipeline integration
# ---------------------------------------------------------------------------


def test_full_pipeline_detection() -> None:
    """data → features → rule detection end-to-end on synthetic wiki-talk."""
    df = WikiTalkLoader.generate_synthetic(n_nodes=100, n_edges=2000, seed=0)
    state = TemporalWindowBuilder(freq="M", min_edges=1).build(df, "wiki")
    bundles = FeaturePipeline(lookback=4).run(state)

    detector = RuleBasedDetector(detection_threshold=0.3)
    results = detector.detect(bundles)

    assert len(results) == len(bundles)
    for r in results:
        assert isinstance(r, DetectionResult)
        assert 0.0 <= r.attack_score <= 1.0
        # All 8 technique scores present.
        assert len(r.rationale["technique_scores"]) == 8


def test_window_index_preserved_end_to_end() -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=80, n_edges=1500, seed=7)
    state = TemporalWindowBuilder(freq="M", min_edges=1).build(df, "wiki")
    bundles = FeaturePipeline().run(state)
    results = RuleBasedDetector().detect(bundles)

    bundle_indices = [b.window_index for b in bundles]
    result_indices = [r.window_index for r in results]
    assert bundle_indices == result_indices
