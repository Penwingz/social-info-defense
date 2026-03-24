"""Heterogeneous feature extractor (RQ2).

Extracts type-aware structural features from HeteroGraphSnapshot objects.
These features expose the asymmetries and cross-type connectivity patterns
that heterogeneous hiding attacks (GUARDIAN on multi-type graphs) manipulate.

Key metrics
-----------
- Per-relation edge density and count.
- Node type entropy: high entropy = balanced types; low = one type dominates.
- Edge type entropy: captures diversity of relation usage.
- Type asymmetry score: how unevenly edges are distributed across types.
  A sudden asymmetry spike is a key signal for RQ2 attacks.
- Cross-type bridge density: fraction of nodes that participate in
  cross-type relations (e.g. papers cited AND authored in same window).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from sin_defense.data.hetero_schema import HeteroGraphSnapshot

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

@dataclass
class HeteroStaticFeatures:
    """Type-aware graph-level features for one HeteroGraphSnapshot."""

    window_index: int
    window_start: datetime
    dataset_name: str

    # Node type structure
    n_node_types: int = 0
    total_nodes: int = 0
    node_type_entropy: float = 0.0   # Shannon entropy of node type distribution

    # Edge type structure
    n_relation_types: int = 0
    total_edges: int = 0
    edge_type_entropy: float = 0.0   # Shannon entropy over relation edge counts

    # Asymmetry (RQ2 key signal)
    type_asymmetry_score: float = 0.0  # std / mean of per-relation edge counts (CV)
    dominant_relation_fraction: float = 0.0  # fraction of edges in top relation type

    # Per-relation densities (serialised as flat keys: density_<rel_key>)
    per_relation_densities: dict[str, float] = field(default_factory=dict, compare=False)
    per_relation_edge_counts: dict[str, int] = field(default_factory=dict, compare=False)

    def to_flat_dict(self) -> dict:
        d: dict = {
            "window_index": self.window_index,
            "dataset_name": self.dataset_name,
            "n_node_types": self.n_node_types,
            "total_nodes": self.total_nodes,
            "node_type_entropy": self.node_type_entropy,
            "n_relation_types": self.n_relation_types,
            "total_edges": self.total_edges,
            "edge_type_entropy": self.edge_type_entropy,
            "type_asymmetry_score": self.type_asymmetry_score,
            "dominant_relation_fraction": self.dominant_relation_fraction,
        }
        for key, val in self.per_relation_densities.items():
            d[f"density_{key}"] = val
        for key, val in self.per_relation_edge_counts.items():
            d[f"edges_{key}"] = val
        return d


@dataclass
class HeteroTemporalFeatures:
    """Delta features derived from two consecutive HeteroStaticFeatures."""

    window_index: int
    window_start: datetime
    dataset_name: str

    delta_total_edges: float = 0.0
    delta_edge_type_entropy: float = 0.0
    delta_type_asymmetry_score: float = 0.0
    delta_dominant_relation_fraction: float = 0.0

    # Per-relation edge count deltas
    per_relation_delta_edges: dict[str, float] = field(default_factory=dict, compare=False)

    def to_flat_dict(self) -> dict:
        d: dict = {
            "window_index": self.window_index,
            "delta_total_edges": self.delta_total_edges,
            "delta_edge_type_entropy": self.delta_edge_type_entropy,
            "delta_type_asymmetry_score": self.delta_type_asymmetry_score,
            "delta_dominant_relation_fraction": self.delta_dominant_relation_fraction,
        }
        for key, val in self.per_relation_delta_edges.items():
            d[f"delta_edges_{key}"] = val
        return d


@dataclass
class HeteroFeatureBundle:
    """Complete heterogeneous feature set for one temporal window."""

    static: HeteroStaticFeatures
    temporal: HeteroTemporalFeatures | None = None

    @property
    def window_index(self) -> int:
        return self.static.window_index

    def to_flat_dict(self) -> dict:
        d = self.static.to_flat_dict()
        if self.temporal is not None:
            d.update(self.temporal.to_flat_dict())
        return d


# ---------------------------------------------------------------------------
# Entropy helpers
# ---------------------------------------------------------------------------

def _entropy(counts: list[int | float]) -> float:
    """Shannon entropy (bits) of a count distribution. Returns 0 if counts sum to 0."""
    total = sum(counts)
    if total == 0:
        return 0.0
    probs = [c / total for c in counts if c > 0]
    return float(-sum(p * math.log2(p) for p in probs))


def _coefficient_of_variation(values: list[float]) -> float:
    """CV = std/mean; returns 0.0 for empty or zero-mean sequences."""
    if len(values) < 2:
        return 0.0
    arr = np.asarray(values, dtype=float)
    mu = float(np.mean(arr))
    if mu == 0.0:
        return 0.0
    return float(np.std(arr) / mu)


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------

class HeteroFeatureExtractor:
    """Extract static heterogeneous features from a HeteroGraphSnapshot."""

    def extract(self, snap: HeteroGraphSnapshot) -> HeteroStaticFeatures:
        node_counts = list(snap.node_type_counts.values())
        edge_counts_per_rel = {k: r.num_edges for k, r in snap.relations.items()}
        edge_counts_list = list(edge_counts_per_rel.values())
        total_edges = sum(edge_counts_list)

        # Relation densities: edges / (n_src_nodes * n_dst_nodes) per relation.
        per_rel_densities: dict[str, float] = {}
        for key, rel in snap.relations.items():
            n_src = snap.node_type_counts.get(rel.src_type, 1)
            n_dst = snap.node_type_counts.get(rel.dst_type, 1)
            denom = max(n_src * n_dst, 1)
            per_rel_densities[key] = rel.num_edges / denom

        # Asymmetry: coefficient of variation of edge counts.
        asymmetry = _coefficient_of_variation([float(c) for c in edge_counts_list])

        # Dominant relation fraction.
        dominant_frac = max(edge_counts_list, default=0) / max(total_edges, 1)

        return HeteroStaticFeatures(
            window_index=snap.window_index,
            window_start=snap.window_start,
            dataset_name=snap.dataset_name,
            n_node_types=len(snap.node_type_counts),
            total_nodes=snap.total_nodes,
            node_type_entropy=_entropy(node_counts),
            n_relation_types=len(snap.relations),
            total_edges=total_edges,
            edge_type_entropy=_entropy(edge_counts_list),
            type_asymmetry_score=asymmetry,
            dominant_relation_fraction=dominant_frac,
            per_relation_densities=per_rel_densities,
            per_relation_edge_counts=edge_counts_per_rel,
        )

    def extract_all(self, snaps: list[HeteroGraphSnapshot]) -> list[HeteroStaticFeatures]:
        return [self.extract(s) for s in snaps]


class HeteroTemporalExtractor:
    """Compute temporal deltas between consecutive HeteroStaticFeatures."""

    def extract_all(
        self, static_seq: list[HeteroStaticFeatures]
    ) -> list[HeteroTemporalFeatures]:
        results: list[HeteroTemporalFeatures] = []
        for i, sf in enumerate(static_seq):
            if i == 0:
                results.append(HeteroTemporalFeatures(
                    window_index=sf.window_index,
                    window_start=sf.window_start,
                    dataset_name=sf.dataset_name,
                ))
                continue
            prev = static_seq[i - 1]
            rel_deltas = {
                k: float(sf.per_relation_edge_counts.get(k, 0)
                         - prev.per_relation_edge_counts.get(k, 0))
                for k in set(sf.per_relation_edge_counts) | set(prev.per_relation_edge_counts)
            }
            results.append(HeteroTemporalFeatures(
                window_index=sf.window_index,
                window_start=sf.window_start,
                dataset_name=sf.dataset_name,
                delta_total_edges=float(sf.total_edges - prev.total_edges),
                delta_edge_type_entropy=float(sf.edge_type_entropy - prev.edge_type_entropy),
                delta_type_asymmetry_score=float(
                    sf.type_asymmetry_score - prev.type_asymmetry_score
                ),
                delta_dominant_relation_fraction=float(
                    sf.dominant_relation_fraction - prev.dominant_relation_fraction
                ),
                per_relation_delta_edges=rel_deltas,
            ))
        return results


class HeteroFeaturePipeline:
    """End-to-end: list[HeteroGraphSnapshot] → list[HeteroFeatureBundle]."""

    def __init__(self) -> None:
        self.static_extractor = HeteroFeatureExtractor()
        self.temporal_extractor = HeteroTemporalExtractor()

    def run(self, snaps: list[HeteroGraphSnapshot]) -> list[HeteroFeatureBundle]:
        if not snaps:
            return []
        static_feats = self.static_extractor.extract_all(snaps)
        temporal_feats = self.temporal_extractor.extract_all(static_feats)
        return [
            HeteroFeatureBundle(static=sf, temporal=tf)
            for sf, tf in zip(static_feats, temporal_feats)
        ]
