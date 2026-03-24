"""Typed schema for heterogeneous graph snapshots (ogbn-mag, RQ2).

A heterogeneous graph contains multiple node types and multiple relation types.
Each relation is stored as a directed nx.DiGraph whose nodes are (type, id) pairs
or plain integer IDs depending on the source.

Interface contract: HeteroGraphSnapshot is consumed by HeteroFeatureExtractor,
which produces HeteroFeatureBundle objects.  Detectors see these alongside or
instead of the homogeneous FeatureBundle.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class HeteroRelation:
    """One typed relation in a heterogeneous graph.

    Args:
        src_type : Source node type label (e.g. "paper").
        dst_type : Destination node type label (e.g. "author").
        relation : Relation name (e.g. "written_by").
        graph    : DiGraph whose nodes are integer IDs within the src/dst type.
    """

    src_type: str
    dst_type: str
    relation: str
    graph: nx.DiGraph = field(repr=False, compare=False)

    @property
    def key(self) -> str:
        return f"{self.src_type}-{self.relation}-{self.dst_type}"

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    @property
    def num_src_nodes(self) -> int:
        return self.graph.number_of_nodes()


@dataclass
class HeteroGraphSnapshot:
    """Container for one temporal window of a heterogeneous graph.

    All relation types present in that window are stored in ``relations``,
    keyed by their canonical ``HeteroRelation.key`` string.

    Args:
        window_index     : Monotonically increasing window counter.
        window_start     : Window start datetime.
        window_end       : Window end datetime.
        relations        : Dict mapping relation key → HeteroRelation.
        node_type_counts : Dict mapping node type → count of distinct nodes.
        dataset_name     : Source dataset label.
        attack_label     : Ground-truth label for benchmarking.
        meta             : Arbitrary metadata dict.
    """

    window_index: int
    window_start: datetime
    window_end: datetime
    relations: dict[str, HeteroRelation] = field(default_factory=dict, compare=False)
    node_type_counts: dict[str, int] = field(default_factory=dict, compare=False)
    dataset_name: str = ""
    attack_label: bool | None = field(default=None, compare=False)
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if self.window_start >= self.window_end:
            raise ValueError(
                f"window_start ({self.window_start}) must be before window_end ({self.window_end})"
            )

    @property
    def total_nodes(self) -> int:
        return sum(self.node_type_counts.values())

    @property
    def total_edges(self) -> int:
        return sum(r.num_edges for r in self.relations.values())

    @property
    def relation_keys(self) -> list[str]:
        return sorted(self.relations.keys())

    def edge_type_counts(self) -> dict[str, int]:
        return {key: rel.num_edges for key, rel in self.relations.items()}

    def __repr__(self) -> str:
        return (
            f"HeteroGraphSnapshot(idx={self.window_index}, "
            f"start={self.window_start.date()}, "
            f"node_types={list(self.node_type_counts)}, "
            f"total_edges={self.total_edges})"
        )
