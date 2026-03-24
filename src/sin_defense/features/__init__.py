"""Features module: static, temporal, and bundle extraction from windowed graph states.

Public API
----------
FeatureBundle          -- Complete per-window feature container (static + temporal).
StaticFeatures         -- Graph-level topology metrics for one snapshot.
TemporalFeatures       -- Delta / rolling / z-score features across snapshots.
StaticFeatureExtractor -- Computes StaticFeatures from a GraphSnapshot.
TemporalFeatureExtractor -- Computes TemporalFeatures from a StaticFeatures sequence.
FeaturePipeline        -- End-to-end orchestrator: WindowedGraphState → list[FeatureBundle].
HeteroStaticFeatures   -- Type-aware graph-level features for one HeteroGraphSnapshot.
HeteroTemporalFeatures -- Delta features across consecutive HeteroStaticFeatures.
HeteroFeatureBundle    -- Complete heterogeneous feature set for one temporal window.
HeteroFeatureExtractor -- Extracts HeteroStaticFeatures from a HeteroGraphSnapshot.
HeteroTemporalExtractor -- Computes temporal deltas between HeteroStaticFeatures.
HeteroFeaturePipeline  -- End-to-end: list[HeteroGraphSnapshot] → list[HeteroFeatureBundle].
"""

from .hetero import (
    HeteroFeatureBundle,
    HeteroFeatureExtractor,
    HeteroFeaturePipeline,
    HeteroStaticFeatures,
    HeteroTemporalExtractor,
    HeteroTemporalFeatures,
)
from .pipeline import FeaturePipeline
from .schema import FeatureBundle, StaticFeatures, TemporalFeatures
from .static import StaticFeatureExtractor
from .temporal import TemporalFeatureExtractor

__all__ = [
    "FeatureBundle",
    "StaticFeatures",
    "TemporalFeatures",
    "StaticFeatureExtractor",
    "TemporalFeatureExtractor",
    "FeaturePipeline",
    "HeteroStaticFeatures",
    "HeteroTemporalFeatures",
    "HeteroFeatureBundle",
    "HeteroFeatureExtractor",
    "HeteroTemporalExtractor",
    "HeteroFeaturePipeline",
]
