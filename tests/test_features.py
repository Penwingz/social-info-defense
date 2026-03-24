"""Tests for src/sin_defense/features/ module.

All tests use synthetic WindowedGraphState objects (no real dataset needed).
"""

from __future__ import annotations

from datetime import datetime

import networkx as nx
import numpy as np
import pytest

from sin_defense.data import TemporalWindowBuilder, WikiTalkLoader, WindowedGraphState
from sin_defense.data.schema import GraphSnapshot
from sin_defense.features import (
    FeatureBundle,
    FeaturePipeline,
    StaticFeatureExtractor,
    StaticFeatures,
    TemporalFeatureExtractor,
    TemporalFeatures,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_snapshot(idx: int, n_nodes: int = 20, n_edges: int = 40, seed: int = 0) -> GraphSnapshot:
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
        dataset_name="test",
    )


def _make_state(n_windows: int = 10) -> WindowedGraphState:
    snaps = [_make_snapshot(i) for i in range(n_windows)]
    return WindowedGraphState(snapshots=snaps, dataset_name="synthetic", window_freq="M")


# ---------------------------------------------------------------------------
# StaticFeatures schema
# ---------------------------------------------------------------------------


def test_static_features_to_dict_keys() -> None:
    sf = StaticFeatures(
        window_index=0,
        window_start=datetime(2010, 1, 1),
        window_end=datetime(2010, 2, 1),
        dataset_name="test",
        num_nodes=10,
        num_edges=20,
    )
    d = sf.to_dict()
    assert "num_nodes" in d
    assert "num_edges" in d
    assert "density" in d


def test_temporal_features_to_dict_keys() -> None:
    tf = TemporalFeatures(
        window_index=1,
        window_start=datetime(2010, 2, 1),
        dataset_name="test",
    )
    d = tf.to_dict()
    assert "delta_num_edges" in d
    assert "edge_zscore" in d


def test_feature_bundle_flat_dict_merge() -> None:
    sf = StaticFeatures(
        window_index=0,
        window_start=datetime(2010, 1, 1),
        window_end=datetime(2010, 2, 1),
        dataset_name="test",
        num_nodes=5,
    )
    tf = TemporalFeatures(
        window_index=0,
        window_start=datetime(2010, 1, 1),
        dataset_name="test",
        delta_num_edges=3.0,
    )
    bundle = FeatureBundle(static=sf, temporal=tf)
    flat = bundle.to_flat_dict()
    assert "num_nodes" in flat
    assert "delta_num_edges" in flat


# ---------------------------------------------------------------------------
# StaticFeatureExtractor
# ---------------------------------------------------------------------------


def test_static_extractor_basic_graph() -> None:
    snap = _make_snapshot(0, n_nodes=30, n_edges=60)
    extractor = StaticFeatureExtractor()
    sf = extractor.extract(snap)

    assert sf.num_nodes == snap.num_nodes
    assert sf.num_edges == snap.num_edges
    assert 0.0 <= sf.density <= 1.0
    assert sf.degree_mean >= 0.0
    assert sf.degree_std >= 0.0
    assert sf.avg_clustering >= 0.0
    assert sf.num_weakly_connected_components >= 1
    assert 0.0 < sf.largest_wcc_fraction <= 1.0


def test_static_extractor_empty_graph() -> None:
    G = nx.DiGraph()
    snap = GraphSnapshot(
        window_index=0,
        window_start=datetime(2010, 1, 1),
        window_end=datetime(2010, 2, 1),
        graph=G,
    )
    sf = StaticFeatureExtractor().extract(snap)
    assert sf.num_nodes == 0
    assert sf.num_edges == 0
    assert sf.density == 0.0


def test_static_extractor_in_out_degree_symmetry() -> None:
    """For a directed graph, in_degree_mean should equal out_degree_mean."""
    snap = _make_snapshot(0, n_nodes=20, n_edges=50)
    sf = StaticFeatureExtractor().extract(snap)
    # In a DiGraph, sum(in_degree) == sum(out_degree) == num_edges,
    # so in_degree_mean == out_degree_mean.
    assert abs(sf.in_degree_mean - sf.out_degree_mean) < 1e-9


def test_static_extractor_extract_all_length() -> None:
    state = _make_state(n_windows=8)
    extractor = StaticFeatureExtractor()
    feats = extractor.extract_all(state.snapshots)
    assert len(feats) == 8
    for sf in feats:
        assert isinstance(sf, StaticFeatures)


def test_static_extractor_window_index_preserved() -> None:
    state = _make_state(n_windows=5)
    feats = StaticFeatureExtractor().extract_all(state.snapshots)
    assert [sf.window_index for sf in feats] == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# TemporalFeatureExtractor
# ---------------------------------------------------------------------------


def test_temporal_extractor_first_window_zeros() -> None:
    """Window 0 has no history — all temporal fields should be 0.0."""
    state = _make_state(n_windows=5)
    static_feats = StaticFeatureExtractor().extract_all(state.snapshots)
    temporal_feats = TemporalFeatureExtractor(lookback=3).extract_all(static_feats)

    tf0 = temporal_feats[0]
    assert tf0.delta_num_edges == 0.0
    assert tf0.edge_zscore == 0.0


def test_temporal_extractor_delta_computed() -> None:
    """From window 1 onward, deltas should reflect actual differences."""
    state = _make_state(n_windows=5)
    static_feats = StaticFeatureExtractor().extract_all(state.snapshots)
    temporal_feats = TemporalFeatureExtractor(lookback=3).extract_all(static_feats)

    for i in range(1, len(static_feats)):
        expected_delta = float(static_feats[i].num_edges - static_feats[i - 1].num_edges)
        assert temporal_feats[i].delta_num_edges == pytest.approx(expected_delta)


def test_temporal_extractor_length_matches() -> None:
    state = _make_state(n_windows=12)
    static_feats = StaticFeatureExtractor().extract_all(state.snapshots)
    temporal_feats = TemporalFeatureExtractor(lookback=6).extract_all(static_feats)
    assert len(temporal_feats) == len(static_feats)


def test_temporal_extractor_zscore_type() -> None:
    state = _make_state(n_windows=15)
    static_feats = StaticFeatureExtractor().extract_all(state.snapshots)
    temporal_feats = TemporalFeatureExtractor(lookback=6).extract_all(static_feats)
    for tf in temporal_feats:
        assert isinstance(tf.edge_zscore, float)
        assert isinstance(tf.density_zscore, float)


def test_temporal_extractor_empty_input() -> None:
    result = TemporalFeatureExtractor(lookback=3).extract_all([])
    assert result == []


def test_temporal_extractor_bad_lookback() -> None:
    with pytest.raises(ValueError, match="lookback"):
        TemporalFeatureExtractor(lookback=1)


def test_temporal_extractor_rolling_std_nonneg() -> None:
    state = _make_state(n_windows=20)
    static_feats = StaticFeatureExtractor().extract_all(state.snapshots)
    temporal_feats = TemporalFeatureExtractor(lookback=6).extract_all(static_feats)
    for tf in temporal_feats:
        assert tf.rolling_edge_std >= 0.0
        assert tf.rolling_density_std >= 0.0


# ---------------------------------------------------------------------------
# FeaturePipeline (end-to-end)
# ---------------------------------------------------------------------------


def test_pipeline_output_length() -> None:
    state = _make_state(n_windows=10)
    pipeline = FeaturePipeline(lookback=4)
    bundles = pipeline.run(state)
    assert len(bundles) == 10


def test_pipeline_bundle_types() -> None:
    state = _make_state(n_windows=6)
    bundles = FeaturePipeline().run(state)
    for b in bundles:
        assert isinstance(b, FeatureBundle)
        assert isinstance(b.static, StaticFeatures)
        assert isinstance(b.temporal, TemporalFeatures)


def test_pipeline_window_indices_sequential() -> None:
    state = _make_state(n_windows=8)
    bundles = FeaturePipeline().run(state)
    assert [b.window_index for b in bundles] == list(range(8))


def test_pipeline_empty_state() -> None:
    state = WindowedGraphState(snapshots=[], dataset_name="empty", window_freq="M")
    bundles = FeaturePipeline().run(state)
    assert bundles == []


def test_pipeline_flat_dict_has_all_keys() -> None:
    state = _make_state(n_windows=5)
    bundles = FeaturePipeline(lookback=3).run(state)
    for b in bundles:
        flat = b.to_flat_dict()
        for key in ("num_nodes", "num_edges", "density", "avg_clustering",
                    "delta_num_edges", "edge_zscore"):
            assert key in flat, f"Missing key: {key}"


def test_pipeline_on_wiki_talk_synthetic() -> None:
    """Integration: full pipeline from raw edge DataFrame to FeatureBundle list."""
    df = WikiTalkLoader.generate_synthetic(n_nodes=100, n_edges=2000, seed=42)
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df, dataset_name="wiki_talk_test")

    pipeline = FeaturePipeline(lookback=4)
    bundles = pipeline.run(state)

    assert len(bundles) == state.total_windows
    # All bundles should have valid topology
    for b in bundles:
        assert b.static.num_nodes > 0
        assert b.static.num_edges > 0
