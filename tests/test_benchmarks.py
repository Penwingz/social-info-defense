"""Tests for src/sin_defense/benchmarks/ module."""

from __future__ import annotations

import math
from datetime import datetime

import networkx as nx
import numpy as np
import pytest

from sin_defense.benchmarks import (
    AttackGenerator,
    BenchmarkConfig,
    BenchmarkEvaluator,
    BenchmarkProtocol,
    BenchmarkReport,
    BenchmarkResult,
)
from sin_defense.benchmarks.attacks import (
    inject_coordinated_roam,
    inject_guardian,
    inject_roam,
    inject_seladon,
    inject_tame,
)
from sin_defense.benchmarks.metrics import _auc_roc, _confusion, _detection_lag
from sin_defense.data import TemporalWindowBuilder, WikiTalkLoader, WindowedGraphState
from sin_defense.data.schema import GraphSnapshot
from sin_defense.detectors import RuleBasedDetector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_snap(idx: int, n_nodes: int = 50, n_edges: int = 120, seed: int = 0) -> GraphSnapshot:
    rng = np.random.default_rng(seed + idx)
    G = nx.DiGraph()
    nodes = list(range(n_nodes))
    G.add_nodes_from(nodes)
    for _ in range(n_edges):
        u, v = rng.choice(nodes, size=2, replace=False)
        G.add_edge(int(u), int(v))
    return GraphSnapshot(
        window_index=idx,
        window_start=datetime(2010 + idx, 1, 1),
        window_end=datetime(2010 + idx, 2, 1),
        graph=G,
        dataset_name="bench_test",
    )


def _make_state(n: int = 20) -> WindowedGraphState:
    snaps = [_make_snap(i) for i in range(n)]
    return WindowedGraphState(snapshots=snaps, dataset_name="bench", window_freq="M")


def _wiki_state(n_edges: int = 3000) -> WindowedGraphState:
    df = WikiTalkLoader.generate_synthetic(n_nodes=150, n_edges=n_edges, seed=0)
    return TemporalWindowBuilder(freq="M", min_edges=1).build(df, "wiki")


# ---------------------------------------------------------------------------
# Internal metric helpers
# ---------------------------------------------------------------------------


def test_confusion_all_correct() -> None:
    tp, fp, fn, tn = _confusion([True, False, True, False], [True, False, True, False])
    assert tp == 2 and fp == 0 and fn == 0 and tn == 2


def test_confusion_all_wrong() -> None:
    tp, fp, fn, tn = _confusion([True, True], [False, False])
    assert tp == 0 and fp == 2 and fn == 0 and tn == 0


def test_auc_roc_perfect() -> None:
    scores = [1.0, 1.0, 0.0, 0.0]
    labels = [True, True, False, False]
    assert _auc_roc(scores, labels) == pytest.approx(1.0)


def test_auc_roc_random() -> None:
    # Perfectly shuffled → ~0.5
    scores = [0.5] * 100
    labels = [True] * 50 + [False] * 50
    auc = _auc_roc(scores, labels)
    assert 0.0 <= auc <= 1.0


def test_auc_roc_no_positives() -> None:
    # Undefined → returns 0.5
    scores = [0.3, 0.7]
    labels = [False, False]
    assert _auc_roc(scores, labels) == pytest.approx(0.5)


def test_detection_lag_zero_when_immediate() -> None:
    from sin_defense.detectors.schema import DetectionResult
    results = [
        DetectionResult(i, datetime(2010, 1, 1), "t", 0.8, True, 0.8)
        for i in range(5)
    ]
    mean, median = _detection_lag(results, {0, 1, 2})
    assert mean == pytest.approx(0.0)


def test_detection_lag_positive() -> None:
    from sin_defense.detectors.schema import DetectionResult
    results = [
        DetectionResult(0, datetime(2010, 1, 1), "t", 0.1, False, 0.1),
        DetectionResult(1, datetime(2010, 2, 1), "t", 0.1, False, 0.1),
        DetectionResult(2, datetime(2010, 3, 1), "t", 0.9, True, 0.9),
    ]
    mean, _ = _detection_lag(results, {0, 1, 2})
    assert mean == pytest.approx(2.0)  # detected at index 2, block started at 0


def test_detection_lag_empty_attacked() -> None:
    mean, median = _detection_lag([], set())
    assert mean == 0.0 and median == 0.0


# ---------------------------------------------------------------------------
# Single-window injectors
# ---------------------------------------------------------------------------


def test_inject_roam_removes_edges() -> None:
    snap = _make_snap(0, n_nodes=30, n_edges=80)
    result = inject_roam(snap, budget=5, seed=0)
    assert result.attack_label is True
    assert result.num_edges <= snap.num_edges
    assert result.num_edges >= snap.num_edges - 5


def test_inject_guardian_adds_edges() -> None:
    snap = _make_snap(0, n_nodes=30, n_edges=40)
    result = inject_guardian(snap, budget=10, seed=1)
    assert result.attack_label is True
    assert result.num_edges >= snap.num_edges


def test_inject_seladon_adds_edges() -> None:
    snap = _make_snap(0, n_nodes=30, n_edges=60)
    result = inject_seladon(snap, budget=8, seed=2)
    assert result.attack_label is True
    assert result.num_edges >= snap.num_edges


def test_injectors_do_not_mutate_original() -> None:
    snap = _make_snap(0, n_nodes=30, n_edges=80)
    orig_edges = snap.num_edges
    inject_roam(snap, budget=10, seed=0)
    assert snap.num_edges == orig_edges  # original unchanged


def test_inject_tame_moves_edges() -> None:
    snap_a = _make_snap(0, n_nodes=30, n_edges=80)
    snap_b = _make_snap(1, n_nodes=30, n_edges=80)
    ra, rb = inject_tame(snap_a, snap_b, budget=10, seed=3)
    assert ra.attack_label is True
    assert rb.attack_label is True
    # snap_a lost edges, snap_b gained edges (approximately)
    assert ra.num_edges <= snap_a.num_edges
    assert rb.num_edges >= snap_b.num_edges


def test_inject_coordinated_roam_all_labelled() -> None:
    snaps = [_make_snap(i) for i in range(4)]
    attacked = inject_coordinated_roam(snaps, budget_per_window=5, seed=0)
    assert all(s.attack_label is True for s in attacked)
    assert len(attacked) == 4


# ---------------------------------------------------------------------------
# AttackGenerator
# ---------------------------------------------------------------------------


def test_attack_generator_roam() -> None:
    state = _make_state(n=20)
    gen = AttackGenerator(budget_fraction=0.1, seed=0)
    new_state, spec = gen.inject_single(state, technique="ROAM", n_windows=5)

    assert spec.technique == "ROAM"
    assert len(spec.target_windows) == 5
    assert new_state.total_windows == state.total_windows

    n_attacked = sum(1 for s in new_state.snapshots if s.attack_label is True)
    n_clean = sum(1 for s in new_state.snapshots if s.attack_label is False)
    assert n_attacked == 5
    assert n_clean == 15


def test_attack_generator_coordinated() -> None:
    state = _make_state(n=20)
    gen = AttackGenerator(seed=7)
    new_state, spec = gen.inject_single(state, technique="COORDINATED", n_windows=4)
    assert spec.coordinated is True
    attacked_wins = list(spec.target_windows)
    # Should be consecutive
    for i in range(1, len(attacked_wins)):
        assert attacked_wins[i] == attacked_wins[i - 1] + 1


def test_attack_generator_all_labels_set() -> None:
    state = _make_state(n=15)
    gen = AttackGenerator(seed=1)
    new_state, _ = gen.inject_single(state, technique="GUARDIAN", n_windows=3)
    for s in new_state.snapshots:
        assert s.attack_label is not None


def test_attack_generator_unknown_technique() -> None:
    state = _make_state(n=10)
    gen = AttackGenerator()
    with pytest.raises(ValueError, match="Unknown technique"):
        gen.inject_single(state, technique="UNKNOWN", n_windows=2)


def test_attack_generator_budget_fraction_bounds() -> None:
    with pytest.raises(ValueError, match="budget_fraction"):
        AttackGenerator(budget_fraction=0.0)
    with pytest.raises(ValueError, match="budget_fraction"):
        AttackGenerator(budget_fraction=1.5)


# ---------------------------------------------------------------------------
# BenchmarkEvaluator
# ---------------------------------------------------------------------------


def test_evaluator_perfect_detector() -> None:
    from sin_defense.detectors.schema import DetectionResult

    state = _make_state(n=10)
    # Label first 3 windows as attacked.
    snaps = []
    for i, s in enumerate(state.snapshots):
        from sin_defense.benchmarks.attacks import _copy_snap
        snaps.append(_copy_snap(s, s.graph, label=(i < 3)))
    labelled = WindowedGraphState(snaps, "bench", "M")

    results = [
        DetectionResult(
            s.window_index, s.window_start, "bench",
            attack_score=1.0 if s.attack_label else 0.0,
            label=bool(s.attack_label),
            confidence=1.0,
        )
        for s in labelled.snapshots
    ]

    ev = BenchmarkEvaluator()
    br = ev.evaluate(results, labelled)
    assert br.f1 == pytest.approx(1.0)
    assert br.precision == pytest.approx(1.0)
    assert br.recall == pytest.approx(1.0)
    assert br.fpr == pytest.approx(0.0)
    assert br.auc_roc == pytest.approx(1.0)


def test_evaluator_random_detector() -> None:
    from sin_defense.detectors.schema import DetectionResult

    state = _make_state(n=20)
    snaps = []
    for i, s in enumerate(state.snapshots):
        from sin_defense.benchmarks.attacks import _copy_snap
        snaps.append(_copy_snap(s, s.graph, label=(i % 3 == 0)))
    labelled = WindowedGraphState(snaps, "bench", "M")

    results = [
        DetectionResult(
            s.window_index, s.window_start, "bench",
            attack_score=0.5, label=False, confidence=0.5,
        )
        for s in labelled.snapshots
    ]

    br = BenchmarkEvaluator().evaluate(results, labelled)
    assert br.recall == pytest.approx(0.0)  # never predicted True
    assert 0.0 <= br.fpr <= 1.0


def test_evaluator_mismatched_lengths() -> None:
    from sin_defense.detectors.schema import DetectionResult

    state = _make_state(n=5)
    results = [
        DetectionResult(i, datetime(2010, 1, 1), "t", 0.5, False, 0.5)
        for i in range(3)  # wrong length
    ]
    with pytest.raises(ValueError, match="results length"):
        BenchmarkEvaluator().evaluate(results, state)


def test_benchmark_result_summary_string() -> None:
    br = BenchmarkResult(
        precision=0.8, recall=0.75, f1=0.77, fpr=0.05, auc_roc=0.88,
        detection_lag_mean=1.2, detection_lag_median=1.0,
        n_windows=100, n_attacked=30, n_clean=70,
        n_tp=22, n_fp=5, n_fn=8, n_tn=65,
    )
    s = br.summary()
    assert "F1=" in s
    assert "AUC=" in s


# ---------------------------------------------------------------------------
# BenchmarkConfig validation
# ---------------------------------------------------------------------------


def test_benchmark_config_defaults() -> None:
    cfg = BenchmarkConfig()
    assert cfg.technique == "ROAM"
    assert cfg.seed == 42


def test_benchmark_config_bad_attack_fraction() -> None:
    with pytest.raises(ValueError, match="attack_fraction"):
        BenchmarkConfig(attack_fraction=1.5)


def test_benchmark_config_bad_splits() -> None:
    with pytest.raises(ValueError, match="train_frac"):
        BenchmarkConfig(train_frac=0.9, val_frac=0.15)


# ---------------------------------------------------------------------------
# BenchmarkProtocol — end-to-end
# ---------------------------------------------------------------------------


def test_protocol_run_returns_report() -> None:
    state = _wiki_state(n_edges=3000)
    detector = RuleBasedDetector(detection_threshold=0.3)
    config = BenchmarkConfig(technique="ROAM", attack_fraction=0.3, seed=0)
    protocol = BenchmarkProtocol(config)
    report = protocol.run(state, detector)

    assert isinstance(report, BenchmarkReport)
    assert isinstance(report.overall, BenchmarkResult)
    assert isinstance(report.test, BenchmarkResult)
    assert 0.0 <= report.overall.f1 <= 1.0
    assert 0.0 <= report.overall.auc_roc <= 1.0


def test_protocol_split_windows_partition() -> None:
    """train + val + test windows must sum to total windows."""
    state = _wiki_state(n_edges=4000)
    detector = RuleBasedDetector(detection_threshold=0.3)
    report = BenchmarkProtocol().run(state, detector)
    total = (
        report.train.n_windows + report.val.n_windows + report.test.n_windows
    )
    assert total == report.overall.n_windows


def test_protocol_different_techniques() -> None:
    state = _wiki_state(n_edges=3000)
    detector = RuleBasedDetector(detection_threshold=0.3)
    for technique in ("ROAM", "GUARDIAN", "SELADON", "COORDINATED"):
        cfg = BenchmarkConfig(technique=technique, attack_fraction=0.25, seed=1)
        report = BenchmarkProtocol(cfg).run(state, detector)
        assert report.attack_spec.technique == technique


def test_protocol_summary_string() -> None:
    state = _wiki_state(n_edges=2500)
    report = BenchmarkProtocol().run(state, RuleBasedDetector(detection_threshold=0.3))
    s = report.summary()
    assert "Technique" in s
    assert "Overall" in s
    assert "Test" in s
