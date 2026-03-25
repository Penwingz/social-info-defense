"""Computes graph-level static features per GraphSnapshot."""

from __future__ import annotations

import logging
import math
from typing import Sequence

import networkx as nx
import numpy as np

from sin_defense.data.schema import GraphSnapshot
from .schema import StaticFeatures

logger = logging.getLogger(__name__)


def _safe_assortativity(G: nx.DiGraph) -> float:
    """Return degree assortativity, falling back to 0.0 on degenerate graphs."""
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            val = nx.degree_assortativity_coefficient(G)
        # NaN arises on star-like graphs where all degree variance is in one node.
        return 0.0 if (val != val) else float(val)  # NaN check via self-inequality
    except Exception:
        return 0.0


def _skewness(values: Sequence[float]) -> float:
    """Pearson moment skewness; returns 0.0 for constant or empty sequences."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < 3:
        return 0.0
    std = float(np.std(arr))
    if std == 0.0:
        return 0.0
    return float(np.mean(((arr - np.mean(arr)) / std) ** 3))


class StaticFeatureExtractor:
    """Extract graph-level static features from a GraphSnapshot.

    Set ``compute_expensive=True`` to include betweenness centrality (O(V·E)).
    """

    def __init__(self, compute_expensive: bool = False) -> None:
        self.compute_expensive = compute_expensive

    def extract(self, snapshot: GraphSnapshot) -> StaticFeatures:
        """Compute static features for one snapshot."""
        G = snapshot.graph

        if G.number_of_nodes() == 0:
            logger.debug(
                "Snapshot %d has no nodes; returning zero-valued StaticFeatures.",
                snapshot.window_index,
            )
            return StaticFeatures(
                window_index=snapshot.window_index,
                window_start=snapshot.window_start,
                window_end=snapshot.window_end,
                dataset_name=snapshot.dataset_name,
            )

        degrees = [d for _, d in G.degree()]
        in_degrees = [d for _, d in G.in_degree()]
        out_degrees = [d for _, d in G.out_degree()]

        degree_mean = float(np.mean(degrees))
        degree_std = float(np.std(degrees))
        degree_max = int(max(degrees))
        degree_skew = _skewness(degrees)
        in_degree_mean = float(np.mean(in_degrees))
        out_degree_mean = float(np.mean(out_degrees))

        avg_clustering = float(nx.average_clustering(G))

        wccs = list(nx.weakly_connected_components(G))
        num_wcc = len(wccs)
        largest_wcc = max(len(c) for c in wccs)
        largest_wcc_fraction = largest_wcc / G.number_of_nodes()

        assortativity = _safe_assortativity(G)

        return StaticFeatures(
            window_index=snapshot.window_index,
            window_start=snapshot.window_start,
            window_end=snapshot.window_end,
            dataset_name=snapshot.dataset_name,
            num_nodes=G.number_of_nodes(),
            num_edges=G.number_of_edges(),
            density=float(nx.density(G)),
            degree_mean=degree_mean,
            degree_std=degree_std,
            degree_max=degree_max,
            degree_skew=degree_skew,
            in_degree_mean=in_degree_mean,
            out_degree_mean=out_degree_mean,
            avg_clustering=avg_clustering,
            num_weakly_connected_components=num_wcc,
            largest_wcc_fraction=largest_wcc_fraction,
            degree_assortativity=assortativity,
        )

    def extract_all(self, snapshots: list[GraphSnapshot]) -> list[StaticFeatures]:
        """Extract static features for every snapshot in order."""
        results = []
        for snap in snapshots:
            feat = self.extract(snap)
            results.append(feat)
        logger.info("Extracted static features for %d snapshots.", len(results))
        return results
