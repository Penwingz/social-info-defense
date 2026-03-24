"""Typed output containers for the features module.

All detectors consume FeatureBundle objects — never raw dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class StaticFeatures:
    """Graph-level statistics for a single snapshot (no temporal context needed).

    These are cheap to compute and form the baseline input for the rule-based detector.
    """

    window_index: int
    window_start: datetime
    window_end: datetime
    dataset_name: str

    # Basic topology
    num_nodes: int = 0
    num_edges: int = 0
    density: float = 0.0

    # Degree statistics (over all nodes, in+out combined)
    degree_mean: float = 0.0
    degree_std: float = 0.0
    degree_max: int = 0
    degree_skew: float = 0.0

    # In-degree / out-degree separation (directed networks)
    in_degree_mean: float = 0.0
    out_degree_mean: float = 0.0

    # Clustering (undirected approximation)
    avg_clustering: float = 0.0

    # Connectivity
    num_weakly_connected_components: int = 0
    largest_wcc_fraction: float = 0.0  # nodes in largest WCC / total nodes

    # Assortativity
    degree_assortativity: float = 0.0

    def to_dict(self) -> dict[str, float | int | str]:
        """Return a flat dict suitable for DataFrame construction or logging."""
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class TemporalFeatures:
    """Features derived from the history of StaticFeatures across windows.

    Requires at least 2 prior snapshots; populated by TemporalFeatureExtractor.
    """

    window_index: int
    window_start: datetime
    dataset_name: str

    # First-order differences (absolute, delta from previous window)
    delta_num_edges: float = 0.0
    delta_density: float = 0.0
    delta_avg_clustering: float = 0.0
    delta_largest_wcc_fraction: float = 0.0
    delta_degree_mean: float = 0.0
    delta_degree_std: float = 0.0
    delta_degree_assortativity: float = 0.0

    # Relative edge change: (current - prev) / max(prev, 1) — used by rule signatures
    rel_delta_num_edges: float = 0.0

    # Rolling statistics over a configurable lookback window
    rolling_edge_mean: float = 0.0
    rolling_edge_std: float = 0.0
    rolling_density_mean: float = 0.0
    rolling_density_std: float = 0.0

    # Z-score of current value relative to rolling baseline
    edge_zscore: float = 0.0
    density_zscore: float = 0.0
    clustering_zscore: float = 0.0
    degree_std_zscore: float = 0.0

    def to_dict(self) -> dict[str, float | int | str]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class FeatureBundle:
    """Complete feature set for one temporal window.

    Carries both the static snapshot features and (optionally) temporal
    context features.  Downstream detectors should accept FeatureBundle
    and access whichever fields they need.
    """

    static: StaticFeatures
    temporal: TemporalFeatures | None = None

    @property
    def window_index(self) -> int:
        return self.static.window_index

    @property
    def window_start(self) -> datetime:
        return self.static.window_start

    def to_flat_dict(self) -> dict[str, float | int | str]:
        """Merge static + temporal fields into one flat dict (temporal overrides on clash)."""
        result = self.static.to_dict()
        if self.temporal is not None:
            result.update(self.temporal.to_dict())
        return result
