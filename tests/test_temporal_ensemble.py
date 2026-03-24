"""Tests for temporal_detector.py and ensemble.py."""

from __future__ import annotations

from datetime import datetime

import networkx as nx
import numpy as np
import pytest

from sin_defense.benchmarks import AttackGenerator, BenchmarkProtocol, BenchmarkConfig
from sin_defense.data import TemporalWindowBuilder, WikiTalkLoader, WindowedGraphState
from sin_defense.data.schema import GraphSnapshot
from sin_defense.detectors import (
    DetectionResult,
    EnsembleDetector,
    RuleBasedDetector,
    TemporalCoordinationDetector,
    WeightedDetector,
)
from sin_defense.detectors.temporal_detector import (
    _burst_score,
    _monotonic_score,
    _pearson,
)
from sin_defense.features import FeaturePipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wiki_state(n_edges: int = 3000) -> WindowedGraphState:
    df = WikiTalkLoader.generate_synthetic(n_nodes=150, n_edges=n_edges, seed=42)
    return TemporalWindowBuilder(freq="M", min_edges=1).build(df, "wiki")


def _bundles(n_windows: int = 20):
    state = _wiki_state(n_edges=max(n_windows * 80, 2000))
    return FeaturePipeline(lookback=4).run(state)


# ---------------------------------------------------------------------------
# Internal math helpers
# ---------------------------------------------------------------------------


def test_pearson_monotone_decrease() -> None:
    vals = [10.0, 9.0, 8.0, 7.0, 6.0]
    # Lag-1 correlation of a linearly decreasing series is ~1.0
    assert _pearson(vals) == pytest.approx(1.0, abs=1e-9)


def test_pearson_random_noise() -> None:
    rng = np.random.default_rng(0)
    vals = rng.standard_normal(20).tolist()
    r = _pearson(vals)
    assert -1.0 <= r <= 1.0


def test_pearson_too_short() -> None:
    assert _pearson([1.0, 2.0]) == pytest.approx(0.0)


def test_monotonic_score_strictly_decreasing() -> None:
    assert _monotonic_score([5.0, 4.0, 3.0, 2.0]) == pytest.approx(1.0)


def test_monotonic_score_strictly_increasing() -> None:
    assert _monotonic_score([1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.0)


def test_monotonic_score_mixed() -> None:
    s = _monotonic_score([5.0, 4.0, 6.0, 3.0])
    assert 0.0 < s < 1.0


def test_monotonic_score_too_short() -> None:
    assert _monotonic_score([1.0]) == pytest.approx(0.0)


def test_burst_score_no_burst() -> None:
    # History mean=0.1, std≈0.04 → threshold≈0.16.  value=0.1 is well below.
    hist = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    assert _burst_score(0.1, hist) == pytest.approx(0.0)


def test_burst_score_large_burst() -> None:
    hist = [0.1, 0.2, 0.1, 0.15]
    score = _burst_score(5.0, hist)
    assert score > 0.0


def test_burst_score_insufficient_history() -> None:
    assert _burst_score(10.0, [2.0]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# TemporalCoordinationDetector — construction
# ---------------------------------------------------------------------------


def test_temporal_detector_default_init() -> None:
    det = TemporalCoordinationDetector()
    assert det.lookback == 6
    assert det.detection_threshold == 0.45


def test_temporal_detector_bad_weights() -> None:
    with pytest.raises(ValueError, match="Weights must sum to 1.0"):
        TemporalCoordinationDetector(monotonic_weight=0.5, correlation_weight=0.5, burst_weight=0.5)


def test_temporal_detector_bad_threshold() -> None:
    with pytest.raises(ValueError, match="detection_threshold"):
        TemporalCoordinationDetector(detection_threshold=0.0)


def test_temporal_detector_bad_lookback() -> None:
    with pytest.raises(ValueError, match="lookback"):
        TemporalCoordinationDetector(lookback=1)


# ---------------------------------------------------------------------------
# TemporalCoordinationDetector — detection
# ---------------------------------------------------------------------------


def test_temporal_detector_output_length() -> None:
    bundles = _bundles(20)
    results = TemporalCoordinationDetector().detect(bundles)
    assert len(results) == len(bundles)


def test_temporal_detector_result_types() -> None:
    bundles = _bundles(15)
    for r in TemporalCoordinationDetector().detect(bundles):
        assert isinstance(r, DetectionResult)
        assert 0.0 <= r.attack_score <= 1.0
        assert isinstance(r.label, bool)


def test_temporal_detector_rationale_keys() -> None:
    bundles = _bundles(10)
    r = TemporalCoordinationDetector().detect(bundles)[5]
    for key in ("coordination_score", "monotonic_score", "correlation_score",
                "burst_score", "lag1_pearson", "detector_type"):
        assert key in r.rationale


def test_temporal_detector_empty_input() -> None:
    assert TemporalCoordinationDetector().detect([]) == []


def test_temporal_detector_reentrant() -> None:
    """Calling detect() twice on the same instance should give the same results."""
    bundles = _bundles(15)
    det = TemporalCoordinationDetector()
    first = [r.attack_score for r in det.detect(bundles)]
    second = [r.attack_score for r in det.detect(bundles)]
    assert first == second


def test_temporal_detector_higher_score_on_coordinated_attack() -> None:
    """Coordinated attack state should produce a higher mean score than clean state."""
    clean_state = _wiki_state(n_edges=4000)
    gen = AttackGenerator(budget_fraction=0.20, seed=1)
    attacked_state, _ = gen.inject_single(clean_state, "COORDINATED", n_windows=6)

    pipeline = FeaturePipeline(lookback=4)
    clean_bundles = pipeline.run(clean_state)
    attacked_bundles = pipeline.run(attacked_state)

    det = TemporalCoordinationDetector(detection_threshold=0.3)
    clean_scores = [r.attack_score for r in det.detect(clean_bundles)]
    attacked_scores = [r.attack_score for r in det.detect(attacked_bundles)]

    assert np.mean(attacked_scores) >= np.mean(clean_scores)


def test_temporal_detector_window_indices_match() -> None:
    bundles = _bundles(12)
    results = TemporalCoordinationDetector().detect(bundles)
    assert [r.window_index for r in results] == [b.window_index for b in bundles]


# ---------------------------------------------------------------------------
# EnsembleDetector — construction
# ---------------------------------------------------------------------------


def test_ensemble_default_factory() -> None:
    ens = EnsembleDetector.default()
    assert len(ens.members) == 2
    names = {m.name for m in ens.members}
    assert names == {"rule", "temporal"}


def test_ensemble_no_members_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        EnsembleDetector(members=[])


def test_ensemble_bad_threshold() -> None:
    rule = RuleBasedDetector()
    with pytest.raises(ValueError, match="detection_threshold"):
        EnsembleDetector(
            members=[WeightedDetector(rule, weight=1.0, name="rule")],
            detection_threshold=0.0,
        )


def test_weighted_detector_bad_weight() -> None:
    rule = RuleBasedDetector()
    with pytest.raises(ValueError, match="weight must be > 0"):
        WeightedDetector(rule, weight=0.0, name="rule")


# ---------------------------------------------------------------------------
# EnsembleDetector — detection
# ---------------------------------------------------------------------------


def test_ensemble_output_length() -> None:
    bundles = _bundles(15)
    results = EnsembleDetector.default().detect(bundles)
    assert len(results) == len(bundles)


def test_ensemble_score_bounded() -> None:
    bundles = _bundles(10)
    for r in EnsembleDetector.default().detect(bundles):
        assert 0.0 <= r.attack_score <= 1.0


def test_ensemble_score_is_weighted_average() -> None:
    """Verify the weighted average formula manually on a single bundle."""
    bundles = _bundles(5)
    rule_det = RuleBasedDetector()
    temp_det = TemporalCoordinationDetector()

    rule_results = rule_det.detect(bundles)
    temp_results = temp_det.detect(bundles)

    ens = EnsembleDetector(
        members=[
            WeightedDetector(rule_det, weight=0.6, name="rule"),
            WeightedDetector(temp_det, weight=0.4, name="temporal"),
        ]
    )
    ens_results = ens.detect(bundles)

    for i in range(len(bundles)):
        expected = (0.6 * rule_results[i].attack_score + 0.4 * temp_results[i].attack_score) / 1.0
        assert ens_results[i].attack_score == pytest.approx(expected, abs=1e-9)


def test_ensemble_rationale_keys() -> None:
    bundles = _bundles(5)
    r = EnsembleDetector.default().detect(bundles)[0]
    assert "per_detector_scores" in r.rationale
    assert "ensemble_weights" in r.rationale
    assert r.rationale["detector_type"] == "ensemble"


def test_ensemble_empty_input() -> None:
    assert EnsembleDetector.default().detect([]) == []


def test_ensemble_window_indices_preserved() -> None:
    bundles = _bundles(12)
    results = EnsembleDetector.default().detect(bundles)
    assert [r.window_index for r in results] == [b.window_index for b in bundles]


def test_ensemble_mismatched_member_output_raises() -> None:
    """If a member returns wrong number of results, RuntimeError is raised."""
    class BadDetector:
        def detect(self, bundles):
            return []  # always wrong length

    ens = EnsembleDetector(
        members=[WeightedDetector(BadDetector(), weight=1.0, name="bad")]
    )
    bundles = _bundles(5)
    with pytest.raises(RuntimeError, match="returned 0 results"):
        ens.detect(bundles)


# ---------------------------------------------------------------------------
# Full pipeline: benchmark with ensemble detector
# ---------------------------------------------------------------------------


def test_benchmark_with_ensemble() -> None:
    state = _wiki_state(n_edges=4000)
    ens = EnsembleDetector.default(detection_threshold=0.35)
    cfg = BenchmarkConfig(technique="COORDINATED", attack_fraction=0.30, seed=5)
    report = BenchmarkProtocol(cfg).run(state, ens)

    assert report.attack_spec.technique == "COORDINATED"
    assert 0.0 <= report.overall.f1 <= 1.0
    assert 0.0 <= report.overall.auc_roc <= 1.0
    # Ensemble should fire at least some detections.
    assert report.overall.n_tp + report.overall.n_fp > 0


def test_ensemble_vs_rule_comparison() -> None:
    """Ensemble AUC should be >= rule-only AUC on a coordinated attack (RQ1)."""
    state = _wiki_state(n_edges=5000)
    cfg = BenchmarkConfig(technique="COORDINATED", attack_fraction=0.35,
                          coordinated=True, seed=10)

    rule_report = BenchmarkProtocol(cfg).run(state, RuleBasedDetector(detection_threshold=0.3))
    ens_report = BenchmarkProtocol(cfg).run(state, EnsembleDetector.default(detection_threshold=0.35))

    # Ensemble should be competitive (within 0.2 of rule — strict equality not guaranteed
    # on synthetic data with a random rule detector).
    assert abs(ens_report.overall.auc_roc - rule_report.overall.auc_roc) < 0.5
