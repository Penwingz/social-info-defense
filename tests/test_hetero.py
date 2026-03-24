"""Tests for the heterogeneous graph extension (RQ2).

Covers:
- HeteroRelation and HeteroGraphSnapshot schema
- OgbnMagLoader.generate_synthetic_hetero()
- HeteroFeatureExtractor (static features)
- HeteroTemporalExtractor (delta features)
- HeteroFeaturePipeline (end-to-end)
"""

from __future__ import annotations

import math
from datetime import datetime

import networkx as nx
import pytest

from sin_defense.data.hetero_schema import HeteroGraphSnapshot, HeteroRelation
from sin_defense.data.loaders import OgbnMagLoader
from sin_defense.features.hetero import (
    HeteroFeatureBundle,
    HeteroFeatureExtractor,
    HeteroFeaturePipeline,
    HeteroStaticFeatures,
    HeteroTemporalExtractor,
    HeteroTemporalFeatures,
    _coefficient_of_variation,
    _entropy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_relation(src_type: str, dst_type: str, relation: str, n_edges: int, seed: int = 0) -> HeteroRelation:
    """Create a HeteroRelation with a small random DiGraph."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n_src, n_dst = 20, 20
    G = nx.DiGraph()
    srcs = rng.integers(0, n_src, size=n_edges)
    dsts = rng.integers(0, n_dst, size=n_edges)
    G.add_edges_from(zip(srcs.tolist(), dsts.tolist()))
    return HeteroRelation(src_type=src_type, dst_type=dst_type, relation=relation, graph=G)


def _make_snap(window_index: int = 0, n_cites: int = 100, n_writes: int = 80, n_venue: int = 30) -> HeteroGraphSnapshot:
    """Build a simple 3-relation HeteroGraphSnapshot."""
    relations = {
        "paper-cites-paper": _make_relation("paper", "paper", "cites", n_cites, seed=0),
        "author-writes-paper": _make_relation("author", "paper", "writes", n_writes, seed=1),
        "paper-published_at-venue": _make_relation("paper", "venue", "published_at", n_venue, seed=2),
    }
    return HeteroGraphSnapshot(
        window_index=window_index,
        window_start=datetime(2010 + window_index, 1, 1),
        window_end=datetime(2010 + window_index, 6, 1),
        relations=relations,
        node_type_counts={"paper": 150, "author": 300, "venue": 30},
        dataset_name="test",
    )


# ---------------------------------------------------------------------------
# HeteroRelation tests
# ---------------------------------------------------------------------------

class TestHeteroRelation:
    def test_key_format(self):
        rel = _make_relation("paper", "author", "written_by", 10)
        assert rel.key == "paper-written_by-author"

    def test_num_edges(self):
        G = nx.DiGraph()
        G.add_edges_from([(0, 1), (1, 2), (0, 2)])
        rel = HeteroRelation(src_type="a", dst_type="b", relation="r", graph=G)
        assert rel.num_edges == 3

    def test_num_src_nodes(self):
        G = nx.DiGraph()
        G.add_edges_from([(0, 1), (2, 3)])
        rel = HeteroRelation(src_type="a", dst_type="b", relation="r", graph=G)
        assert rel.num_src_nodes == 4  # DiGraph counts all nodes


# ---------------------------------------------------------------------------
# HeteroGraphSnapshot tests
# ---------------------------------------------------------------------------

class TestHeteroGraphSnapshot:
    def test_total_nodes(self):
        snap = _make_snap()
        assert snap.total_nodes == 150 + 300 + 30

    def test_total_edges(self):
        snap = _make_snap(n_cites=100, n_writes=80, n_venue=30)
        # total_edges sums num_edges across relations (may differ from n_* due to dedup in DiGraph)
        assert snap.total_edges >= 0
        assert snap.total_edges <= 100 + 80 + 30 + 10  # small slack for dedup

    def test_relation_keys_sorted(self):
        snap = _make_snap()
        keys = snap.relation_keys
        assert keys == sorted(keys)

    def test_edge_type_counts(self):
        snap = _make_snap()
        counts = snap.edge_type_counts()
        assert set(counts.keys()) == set(snap.relations.keys())
        for k, v in counts.items():
            assert v == snap.relations[k].num_edges

    def test_window_start_before_end(self):
        with pytest.raises(ValueError):
            HeteroGraphSnapshot(
                window_index=0,
                window_start=datetime(2010, 6, 1),
                window_end=datetime(2010, 1, 1),
                relations={},
                node_type_counts={},
            )

    def test_attack_label_default_none(self):
        snap = _make_snap()
        assert snap.attack_label is None

    def test_repr_contains_idx(self):
        snap = _make_snap(window_index=3)
        assert "idx=3" in repr(snap)


# ---------------------------------------------------------------------------
# OgbnMagLoader.generate_synthetic_hetero tests
# ---------------------------------------------------------------------------

class TestOgbnMagLoaderSyntheticHetero:
    def test_returns_hetero_graph_snapshot(self):
        snap = OgbnMagLoader.generate_synthetic_hetero()
        assert isinstance(snap, HeteroGraphSnapshot)

    def test_has_three_relation_types(self):
        snap = OgbnMagLoader.generate_synthetic_hetero()
        assert len(snap.relations) == 3
        assert "paper-cites-paper" in snap.relations
        assert "author-writes-paper" in snap.relations
        assert "paper-published_at-venue" in snap.relations

    def test_node_type_counts_match_params(self):
        snap = OgbnMagLoader.generate_synthetic_hetero(n_papers=50, n_authors=100, n_venues=10)
        assert snap.node_type_counts["paper"] == 50
        assert snap.node_type_counts["author"] == 100
        assert snap.node_type_counts["venue"] == 10

    def test_no_self_loops_in_citations(self):
        snap = OgbnMagLoader.generate_synthetic_hetero(seed=0)
        cite_rel = snap.relations["paper-cites-paper"]
        self_loops = list(nx.selfloop_edges(cite_rel.graph))
        assert self_loops == []

    def test_edge_counts_reasonable(self):
        snap = OgbnMagLoader.generate_synthetic_hetero(n_citations=200, n_writes=150, n_published_at=50)
        # After dedup/self-loop removal edges may be fewer, but should be positive
        assert snap.relations["paper-cites-paper"].num_edges > 0
        assert snap.relations["author-writes-paper"].num_edges > 0
        assert snap.relations["paper-published_at-venue"].num_edges > 0

    def test_dataset_name(self):
        snap = OgbnMagLoader.generate_synthetic_hetero()
        assert "synthetic" in snap.dataset_name

    def test_window_index_zero(self):
        snap = OgbnMagLoader.generate_synthetic_hetero()
        assert snap.window_index == 0

    def test_reproducible_with_seed(self):
        s1 = OgbnMagLoader.generate_synthetic_hetero(seed=7)
        s2 = OgbnMagLoader.generate_synthetic_hetero(seed=7)
        for key in s1.relations:
            assert s1.relations[key].num_edges == s2.relations[key].num_edges


# ---------------------------------------------------------------------------
# Entropy / CV helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_entropy_uniform(self):
        # Uniform over 4 categories → entropy = log2(4) = 2.0
        e = _entropy([1, 1, 1, 1])
        assert abs(e - 2.0) < 1e-10

    def test_entropy_degenerate(self):
        # All mass in one category → entropy = 0
        assert _entropy([100, 0, 0]) == 0.0

    def test_entropy_empty(self):
        assert _entropy([]) == 0.0

    def test_entropy_zero_total(self):
        assert _entropy([0, 0, 0]) == 0.0

    def test_cv_equal_values(self):
        # Zero variance → CV = 0
        assert _coefficient_of_variation([5.0, 5.0, 5.0]) == 0.0

    def test_cv_single_value(self):
        assert _coefficient_of_variation([3.0]) == 0.0

    def test_cv_known(self):
        # [1, 3]: mean=2, std=1 → CV=0.5
        import numpy as np
        vals = [1.0, 3.0]
        expected = float(np.std(vals) / np.mean(vals))
        assert abs(_coefficient_of_variation(vals) - expected) < 1e-10

    def test_cv_zero_mean(self):
        assert _coefficient_of_variation([0.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# HeteroFeatureExtractor tests
# ---------------------------------------------------------------------------

class TestHeteroFeatureExtractor:
    def setup_method(self):
        self.extractor = HeteroFeatureExtractor()

    def test_returns_static_features(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert isinstance(feats, HeteroStaticFeatures)

    def test_n_node_types(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert feats.n_node_types == 3

    def test_total_nodes(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert feats.total_nodes == 480

    def test_n_relation_types(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert feats.n_relation_types == 3

    def test_total_edges_positive(self):
        snap = _make_snap(n_cites=50, n_writes=30, n_venue=10)
        feats = self.extractor.extract(snap)
        assert feats.total_edges > 0

    def test_node_type_entropy_positive(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        # Three different node types with different counts → entropy > 0
        assert feats.node_type_entropy > 0.0

    def test_edge_type_entropy_range(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert 0.0 <= feats.edge_type_entropy <= math.log2(3) + 0.01

    def test_dominant_relation_fraction_range(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert 0.0 <= feats.dominant_relation_fraction <= 1.0

    def test_type_asymmetry_score_nonneg(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert feats.type_asymmetry_score >= 0.0

    def test_per_relation_densities_keys(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert set(feats.per_relation_densities.keys()) == set(snap.relations.keys())

    def test_per_relation_edge_counts_keys(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert set(feats.per_relation_edge_counts.keys()) == set(snap.relations.keys())

    def test_per_relation_densities_range(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        for d in feats.per_relation_densities.values():
            assert 0.0 <= d <= 1.0 + 1e-9  # may hit 1 for small graphs

    def test_window_index_propagated(self):
        snap = _make_snap(window_index=5)
        feats = self.extractor.extract(snap)
        assert feats.window_index == 5

    def test_dataset_name_propagated(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        assert feats.dataset_name == "test"

    def test_extract_all(self):
        snaps = [_make_snap(i) for i in range(4)]
        all_feats = self.extractor.extract_all(snaps)
        assert len(all_feats) == 4
        for i, f in enumerate(all_feats):
            assert f.window_index == i

    def test_single_relation_asymmetry_zero(self):
        """With only one relation type, CV = 0 (no variation possible)."""
        rel = _make_relation("paper", "paper", "cites", 50)
        snap = HeteroGraphSnapshot(
            window_index=0,
            window_start=datetime(2010, 1, 1),
            window_end=datetime(2010, 6, 1),
            relations={"paper-cites-paper": rel},
            node_type_counts={"paper": 100},
            dataset_name="single_rel",
        )
        feats = self.extractor.extract(snap)
        assert feats.type_asymmetry_score == 0.0

    def test_dominant_fraction_single_relation(self):
        rel = _make_relation("paper", "paper", "cites", 50)
        snap = HeteroGraphSnapshot(
            window_index=0,
            window_start=datetime(2010, 1, 1),
            window_end=datetime(2010, 6, 1),
            relations={"paper-cites-paper": rel},
            node_type_counts={"paper": 100},
            dataset_name="single_rel",
        )
        feats = self.extractor.extract(snap)
        assert feats.dominant_relation_fraction == 1.0

    def test_to_flat_dict_has_density_keys(self):
        snap = _make_snap()
        feats = self.extractor.extract(snap)
        d = feats.to_flat_dict()
        for key in snap.relations:
            assert f"density_{key}" in d
            assert f"edges_{key}" in d


# ---------------------------------------------------------------------------
# HeteroTemporalExtractor tests
# ---------------------------------------------------------------------------

class TestHeteroTemporalExtractor:
    def setup_method(self):
        self.static_extractor = HeteroFeatureExtractor()
        self.temporal_extractor = HeteroTemporalExtractor()

    def _static_seq(self, n: int):
        snaps = [_make_snap(i, n_cites=50 + i * 10, n_writes=40, n_venue=20) for i in range(n)]
        return self.static_extractor.extract_all(snaps)

    def test_output_length_matches_input(self):
        seq = self._static_seq(5)
        temporal = self.temporal_extractor.extract_all(seq)
        assert len(temporal) == 5

    def test_first_temporal_has_zero_deltas(self):
        seq = self._static_seq(3)
        temporal = self.temporal_extractor.extract_all(seq)
        t0 = temporal[0]
        assert t0.delta_total_edges == 0.0
        assert t0.delta_edge_type_entropy == 0.0
        assert t0.delta_type_asymmetry_score == 0.0
        assert t0.delta_dominant_relation_fraction == 0.0
        assert t0.per_relation_delta_edges == {}

    def test_delta_total_edges_correct(self):
        seq = self._static_seq(3)
        temporal = self.temporal_extractor.extract_all(seq)
        expected = float(seq[1].total_edges - seq[0].total_edges)
        assert abs(temporal[1].delta_total_edges - expected) < 1e-9

    def test_per_relation_delta_edges_keys_union(self):
        seq = self._static_seq(3)
        temporal = self.temporal_extractor.extract_all(seq)
        t1 = temporal[1]
        expected_keys = set(seq[0].per_relation_edge_counts) | set(seq[1].per_relation_edge_counts)
        assert set(t1.per_relation_delta_edges.keys()) == expected_keys

    def test_window_index_propagated(self):
        seq = self._static_seq(4)
        temporal = self.temporal_extractor.extract_all(seq)
        for i, t in enumerate(temporal):
            assert t.window_index == i

    def test_dataset_name_propagated(self):
        seq = self._static_seq(3)
        temporal = self.temporal_extractor.extract_all(seq)
        for t in temporal:
            assert t.dataset_name == "test"

    def test_to_flat_dict_has_delta_edge_keys(self):
        seq = self._static_seq(3)
        temporal = self.temporal_extractor.extract_all(seq)
        d = temporal[1].to_flat_dict()
        for key in seq[1].per_relation_edge_counts:
            assert f"delta_edges_{key}" in d

    def test_empty_input(self):
        temporal = self.temporal_extractor.extract_all([])
        assert temporal == []

    def test_single_element(self):
        seq = self._static_seq(1)
        temporal = self.temporal_extractor.extract_all(seq)
        assert len(temporal) == 1
        assert temporal[0].delta_total_edges == 0.0


# ---------------------------------------------------------------------------
# HeteroFeaturePipeline tests
# ---------------------------------------------------------------------------

class TestHeteroFeaturePipeline:
    def setup_method(self):
        self.pipeline = HeteroFeaturePipeline()

    def test_empty_input(self):
        assert self.pipeline.run([]) == []

    def test_output_length(self):
        snaps = [_make_snap(i) for i in range(5)]
        bundles = self.pipeline.run(snaps)
        assert len(bundles) == 5

    def test_returns_hetero_feature_bundles(self):
        snaps = [_make_snap(i) for i in range(3)]
        bundles = self.pipeline.run(snaps)
        for b in bundles:
            assert isinstance(b, HeteroFeatureBundle)

    def test_bundle_has_static_and_temporal(self):
        snaps = [_make_snap(i) for i in range(3)]
        bundles = self.pipeline.run(snaps)
        for b in bundles:
            assert isinstance(b.static, HeteroStaticFeatures)
            assert isinstance(b.temporal, HeteroTemporalFeatures)

    def test_window_index_property(self):
        snaps = [_make_snap(i) for i in range(4)]
        bundles = self.pipeline.run(snaps)
        for i, b in enumerate(bundles):
            assert b.window_index == i

    def test_to_flat_dict_merged(self):
        snaps = [_make_snap(i) for i in range(3)]
        bundles = self.pipeline.run(snaps)
        d = bundles[1].to_flat_dict()
        # Should have both static and temporal keys
        assert "n_node_types" in d
        assert "delta_total_edges" in d

    def test_single_snapshot_temporal_is_zero(self):
        snaps = [_make_snap(0)]
        bundles = self.pipeline.run(snaps)
        assert bundles[0].temporal.delta_total_edges == 0.0

    def test_synthetic_hetero_end_to_end(self):
        """Full pipeline from OgbnMagLoader.generate_synthetic_hetero."""
        snap = OgbnMagLoader.generate_synthetic_hetero(seed=42)
        snap2_relations = {}
        for key, rel in snap.relations.items():
            rel2 = _make_relation(rel.src_type, rel.dst_type, rel.relation, rel.num_edges + 10, seed=99)
            snap2_relations[key] = rel2
        snap2 = HeteroGraphSnapshot(
            window_index=1,
            window_start=datetime(2011, 1, 1),
            window_end=datetime(2011, 6, 1),
            relations=snap2_relations,
            node_type_counts=snap.node_type_counts,
            dataset_name=snap.dataset_name,
        )
        bundles = self.pipeline.run([snap, snap2])
        assert len(bundles) == 2
        # Second window should have a non-trivial delta
        assert "delta_total_edges" in bundles[1].to_flat_dict()
