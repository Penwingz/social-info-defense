"""Temporal feature extractor: derives change and anomaly signals from static feature history.

Consumes a sequence of StaticFeatures (one per window) and for each window
produces a TemporalFeatures object capturing deltas, rolling statistics, and
z-scores.  The first (lookback - 1) windows receive zero-valued TemporalFeatures
because there is insufficient history.
"""

from __future__ import annotations

import logging
from collections import deque

import numpy as np

from .schema import StaticFeatures, TemporalFeatures

logger = logging.getLogger(__name__)

# Feature names extracted from StaticFeatures that feed into temporal analysis.
_TRACKABLE = (
    "num_edges",
    "density",
    "avg_clustering",
    "largest_wcc_fraction",
    "degree_mean",
    "degree_std",
    "degree_assortativity",
)


def _zscore(value: float, history: list[float]) -> float:
    """Z-score of ``value`` relative to a list of historical values.

    Returns 0.0 when history has fewer than 2 points or zero std.
    """
    if len(history) < 2:
        return 0.0
    mu = float(np.mean(history))
    sigma = float(np.std(history))
    if sigma == 0.0:
        return 0.0
    return (value - mu) / sigma


class TemporalFeatureExtractor:
    """Compute temporal features from a sequence of StaticFeatures.

    Args:
        lookback: Number of prior windows to use for rolling statistics and
                  z-score baselines (default 6 ≈ 6 months for monthly windows).
    """

    def __init__(self, lookback: int = 6) -> None:
        if lookback < 2:
            raise ValueError("lookback must be >= 2 to compute meaningful statistics.")
        self.lookback = lookback

    def extract_all(self, static_seq: list[StaticFeatures]) -> list[TemporalFeatures]:
        """Compute TemporalFeatures for every entry in a static feature sequence.

        Windows with insufficient history (< 2 predecessors) receive zero-valued
        TemporalFeatures, clearly documented in the log.

        Args:
            static_seq: Ordered list of StaticFeatures, one per window.

        Returns:
            Parallel list of TemporalFeatures in the same order.
        """
        if not static_seq:
            return []

        # Rolling buffers keyed by feature name.
        history: dict[str, deque[float]] = {
            name: deque(maxlen=self.lookback) for name in _TRACKABLE
        }

        results: list[TemporalFeatures] = []
        prev: StaticFeatures | None = None

        for i, sf in enumerate(static_seq):
            tf = self._compute(sf, prev, history, window_pos=i)
            results.append(tf)

            # Update history after computing (so current window is not in its own baseline).
            for name in _TRACKABLE:
                history[name].append(float(getattr(sf, name)))

            prev = sf

        logger.info(
            "Extracted temporal features for %d windows (lookback=%d).",
            len(results),
            self.lookback,
        )
        return results

    def _compute(
        self,
        sf: StaticFeatures,
        prev: StaticFeatures | None,
        history: dict[str, deque[float]],
        window_pos: int,
    ) -> TemporalFeatures:
        """Compute one TemporalFeatures from current snapshot and accumulated history."""
        hist_edges = list(history["num_edges"])
        hist_density = list(history["density"])
        hist_clustering = list(history["avg_clustering"])
        hist_degree_std = list(history["degree_std"])

        if prev is None or window_pos == 0:
            return TemporalFeatures(
                window_index=sf.window_index,
                window_start=sf.window_start,
                dataset_name=sf.dataset_name,
            )

        delta_num_edges = float(sf.num_edges - prev.num_edges)
        delta_density = float(sf.density - prev.density)
        delta_avg_clustering = float(sf.avg_clustering - prev.avg_clustering)
        delta_largest_wcc_fraction = float(sf.largest_wcc_fraction - prev.largest_wcc_fraction)
        delta_degree_mean = float(sf.degree_mean - prev.degree_mean)
        delta_degree_std = float(sf.degree_std - prev.degree_std)
        delta_degree_assortativity = float(sf.degree_assortativity - prev.degree_assortativity)
        rel_delta_num_edges = delta_num_edges / max(float(prev.num_edges), 1.0)

        rolling_edge_mean = float(np.mean(hist_edges)) if hist_edges else 0.0
        rolling_edge_std = float(np.std(hist_edges)) if hist_edges else 0.0
        rolling_density_mean = float(np.mean(hist_density)) if hist_density else 0.0
        rolling_density_std = float(np.std(hist_density)) if hist_density else 0.0

        edge_zscore = _zscore(float(sf.num_edges), hist_edges)
        density_zscore = _zscore(sf.density, hist_density)
        clustering_zscore = _zscore(sf.avg_clustering, hist_clustering)
        degree_std_zscore = _zscore(sf.degree_std, hist_degree_std)

        return TemporalFeatures(
            window_index=sf.window_index,
            window_start=sf.window_start,
            dataset_name=sf.dataset_name,
            delta_num_edges=delta_num_edges,
            delta_density=delta_density,
            delta_avg_clustering=delta_avg_clustering,
            delta_largest_wcc_fraction=delta_largest_wcc_fraction,
            delta_degree_mean=delta_degree_mean,
            delta_degree_std=delta_degree_std,
            delta_degree_assortativity=delta_degree_assortativity,
            rel_delta_num_edges=rel_delta_num_edges,
            rolling_edge_mean=rolling_edge_mean,
            rolling_edge_std=rolling_edge_std,
            rolling_density_mean=rolling_density_mean,
            rolling_density_std=rolling_density_std,
            edge_zscore=edge_zscore,
            density_zscore=density_zscore,
            clustering_zscore=clustering_zscore,
            degree_std_zscore=degree_std_zscore,
        )
