"""Feature pipeline: runs static → temporal extraction over a full WindowedGraphState.

Entry point for all downstream feature consumption.  Returns a list of FeatureBundle,
one per window, in chronological order.
"""

from __future__ import annotations

import logging

from sin_defense.data.schema import WindowedGraphState
from .schema import FeatureBundle
from .static import StaticFeatureExtractor
from .temporal import TemporalFeatureExtractor

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """Orchestrates static and temporal feature extraction over a WindowedGraphState.

    Args:
        compute_expensive: Passed to StaticFeatureExtractor (betweenness centrality).
        lookback: Rolling window size for temporal z-scores (passed to TemporalFeatureExtractor).
    """

    def __init__(self, compute_expensive: bool = False, lookback: int = 6) -> None:
        self.static_extractor = StaticFeatureExtractor(compute_expensive=compute_expensive)
        self.temporal_extractor = TemporalFeatureExtractor(lookback=lookback)

    def run(self, state: WindowedGraphState) -> list[FeatureBundle]:
        """Extract features for all windows in a WindowedGraphState.

        Args:
            state: A WindowedGraphState produced by TemporalWindowBuilder.

        Returns:
            List of FeatureBundle objects in chronological window order.
        """
        if state.total_windows == 0:
            logger.warning("FeaturePipeline.run() called on empty WindowedGraphState.")
            return []

        static_feats = self.static_extractor.extract_all(state.snapshots)
        temporal_feats = self.temporal_extractor.extract_all(static_feats)

        bundles = [
            FeatureBundle(static=sf, temporal=tf)
            for sf, tf in zip(static_feats, temporal_feats)
        ]

        logger.info(
            "FeaturePipeline produced %d FeatureBundle objects for dataset %r.",
            len(bundles),
            state.dataset_name,
        )
        return bundles
