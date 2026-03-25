"""Schema for heterogeneous graph snapshots (ogbn-mag / RQ2)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class HeteroRelation:
    """One typed relation (src_type, relation, dst_type) with its DiGraph."""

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
    """One temporal window of a heterogeneous graph."""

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
