"""Data module: loaders, schema, and temporal window builders.

Public API
----------
GraphSnapshot      -- Typed container for one temporal window's graph state.
WindowedGraphState -- Ordered sequence of snapshots for a full dataset.
TemporalWindowBuilder -- Converts edge DataFrames into WindowedGraphState.
WikiTalkLoader     -- Loads wiki-talk-temporal TSV data (+ synthetic generator).
OgbnMagLoader      -- Loads ogbn-mag heterogeneous data (+ synthetic generator).
HeteroRelation     -- One typed relation in a heterogeneous graph.
HeteroGraphSnapshot -- Multi-relation heterogeneous temporal window.
"""

from .hetero_schema import HeteroGraphSnapshot, HeteroRelation
from .loaders import OgbnMagLoader, WikiTalkLoader
from .schema import GraphSnapshot, WindowedGraphState
from .windows import TemporalWindowBuilder

__all__ = [
    "GraphSnapshot",
    "WindowedGraphState",
    "TemporalWindowBuilder",
    "WikiTalkLoader",
    "OgbnMagLoader",
    "HeteroRelation",
    "HeteroGraphSnapshot",
]
