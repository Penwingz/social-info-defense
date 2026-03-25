"""Tests for src/sin_defense/data/ module.

All tests use synthetic data so they run without the real datasets.
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from sin_defense.data import (
    GraphSnapshot,
    OgbnMagLoader,
    TemporalWindowBuilder,
    WikiTalkLoader,
    WindowedGraphState,
)


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------


def test_graph_snapshot_basic() -> None:
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0)])
    snap = GraphSnapshot(
        window_index=0,
        window_start=datetime(2010, 1, 1),
        window_end=datetime(2010, 2, 1),
        graph=G,
        dataset_name="test",
    )
    assert snap.num_nodes == 3
    assert snap.num_edges == 3
    assert snap.window_index == 0
    assert snap.dataset_name == "test"


def test_graph_snapshot_invalid_window() -> None:
    G = nx.DiGraph()
    with pytest.raises(ValueError, match="window_start"):
        GraphSnapshot(
            window_index=0,
            window_start=datetime(2010, 2, 1),
            window_end=datetime(2010, 1, 1),  # end before start
            graph=G,
        )


def test_windowed_graph_state_properties() -> None:
    def _snap(idx: int, year: int) -> GraphSnapshot:
        G = nx.DiGraph()
        G.add_edge(0, 1)
        return GraphSnapshot(
            window_index=idx,
            window_start=datetime(year, 1, 1),
            window_end=datetime(year, 2, 1),
            graph=G,
        )

    snaps = [_snap(i, 2010 + i) for i in range(5)]
    state = WindowedGraphState(snapshots=snaps, dataset_name="demo", window_freq="M")

    assert state.total_windows == 5
    assert len(state) == 5
    start, end = state.time_range
    assert start == datetime(2010, 1, 1)
    assert end == datetime(2014, 2, 1)


def test_windowed_graph_state_get_snapshot() -> None:
    G = nx.DiGraph()
    G.add_edge(0, 1)
    snap = GraphSnapshot(
        window_index=7,
        window_start=datetime(2015, 1, 1),
        window_end=datetime(2015, 2, 1),
        graph=G,
    )
    state = WindowedGraphState(snapshots=[snap], dataset_name="x", window_freq="M")
    assert state.get_snapshot(7) is snap
    with pytest.raises(KeyError):
        state.get_snapshot(99)


def test_windowed_graph_state_empty() -> None:
    state = WindowedGraphState(snapshots=[], dataset_name="empty", window_freq="M")
    assert state.total_windows == 0
    with pytest.raises(ValueError):
        _ = state.time_range


def test_graph_snapshot_attack_label() -> None:
    G = nx.DiGraph()
    G.add_edge(0, 1)
    clean = GraphSnapshot(
        window_index=0, window_start=datetime(2010, 1, 1),
        window_end=datetime(2010, 2, 1), graph=G, attack_label=False,
    )
    attacked = GraphSnapshot(
        window_index=1, window_start=datetime(2010, 2, 1),
        window_end=datetime(2010, 3, 1), graph=G, attack_label=True,
    )
    unlabelled = GraphSnapshot(
        window_index=2, window_start=datetime(2010, 3, 1),
        window_end=datetime(2010, 4, 1), graph=G,
    )
    assert clean.attack_label is False
    assert attacked.attack_label is True
    assert unlabelled.attack_label is None


def test_windowed_graph_state_chronological_split() -> None:
    def _snap(idx: int, year: int, month: int = 1) -> GraphSnapshot:
        G = nx.DiGraph()
        G.add_edge(0, 1)
        return GraphSnapshot(
            window_index=idx,
            window_start=datetime(year, month, 1),
            window_end=datetime(year, month, 28),
            graph=G,
        )

    snaps = [_snap(i, 2010 + (i // 12), (i % 12) + 1) for i in range(20)]
    state = WindowedGraphState(snapshots=snaps, dataset_name="wiki", window_freq="M")
    train, val, test = state.chronological_split(train_frac=0.7, val_frac=0.15)

    assert train.total_windows == 14   # floor(20 * 0.70)
    assert val.total_windows == 3      # floor(20 * 0.15)
    assert test.total_windows == 3     # remainder
    # No overlap
    assert train.total_windows + val.total_windows + test.total_windows == 20
    # Chronological ordering preserved
    assert train.snapshots[-1].window_start < val.snapshots[0].window_start
    assert val.snapshots[-1].window_start < test.snapshots[0].window_start
    # Dataset names suffixed
    assert "train" in train.dataset_name
    assert "val" in val.dataset_name
    assert "test" in test.dataset_name


def test_chronological_split_bad_fracs() -> None:
    state = WindowedGraphState(snapshots=[], dataset_name="x", window_freq="M")
    with pytest.raises(ValueError, match="test set"):
        state.chronological_split(train_frac=0.9, val_frac=0.15)


def test_windowed_graph_state_save_load(tmp_path: Path) -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=50, n_edges=300, seed=99)
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df, dataset_name="save_test")

    pkl_path = tmp_path / "test_state.pkl"
    state.save(pkl_path)
    assert pkl_path.exists()

    loaded = WindowedGraphState.load(pkl_path)
    assert loaded.dataset_name == state.dataset_name
    assert loaded.total_windows == state.total_windows
    assert loaded.window_freq == state.window_freq
    # Spot-check first snapshot
    orig = state.snapshots[0]
    restored = loaded.snapshots[0]
    assert orig.window_index == restored.window_index
    assert orig.num_edges == restored.num_edges


def test_windowed_graph_state_load_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        WindowedGraphState.load(tmp_path / "nonexistent.pkl")


# ---------------------------------------------------------------------------
# WikiTalkLoader tests
# ---------------------------------------------------------------------------


def test_wiki_talk_loader_synthetic_shape() -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=50, n_edges=200, seed=0)
    assert list(df.columns) == ["source", "target", "timestamp"]
    assert len(df) == 200
    assert df.dtypes["source"] == "int64"
    assert df.dtypes["timestamp"] == "int64"


def test_wiki_talk_loader_synthetic_no_self_loops() -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=20, n_edges=500, seed=1)
    assert (df["source"] == df["target"]).sum() == 0


def test_wiki_talk_loader_synthetic_time_bounds() -> None:
    t_start = 978_307_200
    t_end = 1_569_888_000
    df = WikiTalkLoader.generate_synthetic(seed=2)
    assert df["timestamp"].min() >= t_start
    assert df["timestamp"].max() < t_end


def test_wiki_talk_loader_missing_file() -> None:
    loader = WikiTalkLoader(raw_path="/nonexistent/path/wiki-Talk.txt")
    with pytest.raises(FileNotFoundError, match="wiki-talk-temporal raw file not found"):
        loader.load_edges()


# ---------------------------------------------------------------------------
# OgbnMagLoader tests
# ---------------------------------------------------------------------------


def test_ogbn_mag_loader_synthetic_is_digraph() -> None:
    G = OgbnMagLoader.generate_synthetic(n_papers=100, n_citations=200, seed=42)
    assert isinstance(G, nx.DiGraph)
    assert G.number_of_nodes() > 0
    assert G.number_of_edges() > 0


def test_ogbn_mag_loader_synthetic_no_self_loops() -> None:
    G = OgbnMagLoader.generate_synthetic(n_papers=50, n_citations=300, seed=3)
    self_loops = list(nx.selfloop_edges(G))
    assert len(self_loops) == 0


# ---------------------------------------------------------------------------
# TemporalWindowBuilder tests
# ---------------------------------------------------------------------------


def test_window_builder_monthly_count() -> None:
    """Synthetic data spanning 2 years should produce ~24 monthly windows."""
    df = WikiTalkLoader.generate_synthetic(
        n_nodes=200,
        n_edges=2000,
        seed=10,
        time_start=1_262_304_000,  # 2010-01-01
        time_end=1_325_376_000,    # 2012-01-01
    )
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df, dataset_name="wiki_talk_test")

    assert isinstance(state, WindowedGraphState)
    assert state.total_windows >= 10  # expect ~24 months
    assert state.dataset_name == "wiki_talk_test"
    assert state.window_freq == "M"


def test_window_builder_snapshot_has_graph() -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=100, n_edges=1000, seed=11)
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df)

    for snap in state:
        assert isinstance(snap.graph, nx.DiGraph)
        assert snap.num_nodes > 0
        assert snap.num_edges > 0


def test_window_builder_chronological_order() -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=100, n_edges=1000, seed=12)
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df)

    starts = [s.window_start for s in state]
    assert starts == sorted(starts)


def test_window_builder_min_edges_filter() -> None:
    """With a very high min_edges, most windows should be filtered out."""
    df = WikiTalkLoader.generate_synthetic(n_nodes=50, n_edges=100, seed=13)
    builder = TemporalWindowBuilder(freq="M", min_edges=10_000)
    state = builder.build(df)
    assert state.total_windows == 0


def test_window_builder_missing_columns() -> None:
    df = pd.DataFrame({"source": [0, 1], "target": [1, 2]})  # no timestamp
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    with pytest.raises(ValueError, match="timestamp"):
        builder.build(df)


def test_window_builder_empty_dataframe() -> None:
    df = pd.DataFrame(columns=["source", "target", "timestamp"])
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df)
    assert state.total_windows == 0


def test_window_builder_window_index_sequential() -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=100, n_edges=2000, seed=14)
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df)

    indices = [s.window_index for s in state]
    assert indices == list(range(len(indices)))


def test_window_builder_meta_keys() -> None:
    df = WikiTalkLoader.generate_synthetic(n_nodes=50, n_edges=500, seed=15)
    builder = TemporalWindowBuilder(freq="M", min_edges=1)
    state = builder.build(df)

    for snap in state:
        assert "period_label" in snap.meta
        assert "raw_edge_count" in snap.meta
        assert snap.meta["raw_edge_count"] >= 1
