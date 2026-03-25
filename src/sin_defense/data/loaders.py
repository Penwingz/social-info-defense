"""Dataset loaders for wiki-talk-temporal and ogbn-mag."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Column names expected / produced for temporal edge DataFrames.
EDGE_COLUMNS = ("source", "target", "timestamp")


class WikiTalkLoader:
    """Loader for the SNAP wiki-talk-temporal dataset.

    File format: space-separated, no header, columns are source target timestamp.
    """

    def __init__(self, raw_path: Path | str, skip_rows: int = 0) -> None:
        self.raw_path = Path(raw_path)
        self.skip_rows = skip_rows

    def load_edges(self) -> pd.DataFrame:
        """Load all edges from the raw wiki-talk file."""
        if not self.raw_path.exists():
            raise FileNotFoundError(
                f"wiki-talk-temporal raw file not found at: {self.raw_path}\n"
                "Download it from http://snap.stanford.edu/data/wiki-talk-temporal.html "
                "and place it at the configured raw_path."
            )

        logger.info("Loading wiki-talk edges from %s", self.raw_path)
        # Read as strings first to avoid dtype errors on malformed/comment rows.
        # SNAP files may use \r\n line endings so strip() each value before coercing.
        df = pd.read_csv(
            self.raw_path,
            sep=" ",
            header=None,
            names=list(EDGE_COLUMNS),
            skiprows=self.skip_rows,
            dtype=str,
            engine="c",
        )
        before = len(df)
        # Strip whitespace (handles \r\n endings), then coerce to numeric.
        # pd.to_numeric with errors='coerce' turns anything non-numeric into NaN.
        for col in EDGE_COLUMNS:
            df[col] = pd.to_numeric(df[col].str.strip(), errors="coerce")
        df = df.dropna().astype("int64").reset_index(drop=True)
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d malformed rows from wiki-talk file.", dropped)

        logger.info("Loaded %d edges from wiki-talk.", len(df))
        return df

    @staticmethod
    def generate_synthetic(
        n_nodes: int = 100,
        n_edges: int = 500,
        seed: int = 42,
        time_start: int = 978_307_200,   # 2001-01-01 UTC
        time_end: int = 1_569_888_000,   # 2019-10-01 UTC
    ) -> pd.DataFrame:
        """Generate a synthetic temporal edge DataFrame for testing."""
        rng = np.random.default_rng(seed)
        sources = rng.integers(0, n_nodes, size=n_edges).astype("int64")
        targets = rng.integers(0, n_nodes, size=n_edges).astype("int64")
        same = sources == targets
        targets[same] = (targets[same] + 1) % n_nodes
        timestamps = rng.integers(time_start, time_end, size=n_edges).astype("int64")
        return pd.DataFrame({"source": sources, "target": targets, "timestamp": timestamps})


class OgbnMagLoader:
    """Loader for the OGB ogbn-mag heterogeneous dataset.

    Requires ``ogb`` and ``torch_geometric`` for real data; use ``generate_synthetic`` for testing.
    """

    def __init__(self, data_root: Path | str) -> None:
        self.data_root = Path(data_root)

    def load_citation_graph(self):  # -> nx.DiGraph
        """Load the paper→paper citation subgraph from ogbn-mag."""
        try:
            from ogb.nodeproppred import PygNodePropPredDataset  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "ogb and torch_geometric are required: pip install ogb torch torch-geometric"
            ) from exc

        if not self.data_root.exists():
            raise FileNotFoundError(
                f"ogbn-mag data root not found at: {self.data_root}\n"
                "Run: python -c \"from ogb.nodeproppred import PygNodePropPredDataset; "
                "PygNodePropPredDataset('ogbn-mag', root=str(data_root))\""
            )

        import networkx as nx

        logger.info("Loading ogbn-mag from %s", self.data_root)
        dataset = PygNodePropPredDataset("ogbn-mag", root=str(self.data_root))
        hetero_data = dataset[0]

        edge_index = hetero_data["paper", "cites", "paper"].edge_index
        G = nx.DiGraph()
        src_list = edge_index[0].tolist()
        dst_list = edge_index[1].tolist()
        G.add_edges_from(zip(src_list, dst_list))

        logger.info(
            "Loaded ogbn-mag citation graph: %d nodes, %d edges.",
            G.number_of_nodes(),
            G.number_of_edges(),
        )
        return G

    @staticmethod
    def generate_synthetic(
        n_papers: int = 200,
        n_citations: int = 500,
        seed: int = 42,
    ):  # -> nx.DiGraph
        """Generate a synthetic directed citation graph for testing."""
        import networkx as nx

        rng = np.random.default_rng(seed)
        sources = rng.integers(0, n_papers, size=n_citations)
        targets = rng.integers(0, n_papers, size=n_citations)
        same = sources == targets
        targets[same] = (targets[same] + 1) % n_papers
        G = nx.DiGraph()
        G.add_edges_from(zip(sources.tolist(), targets.tolist()))
        logger.debug("Generated synthetic citation graph: %d nodes, %d edges.", G.number_of_nodes(), G.number_of_edges())
        return G

    @staticmethod
    def generate_synthetic_hetero(
        n_papers: int = 150,
        n_authors: int = 300,
        n_venues: int = 30,
        n_citations: int = 400,
        n_writes: int = 350,
        n_published_at: int = 120,
        seed: int = 42,
    ):  # -> HeteroGraphSnapshot
        """Generate a synthetic HeteroGraphSnapshot mimicking ogbn-mag structure."""
        import networkx as nx
        from datetime import datetime
        from .hetero_schema import HeteroGraphSnapshot, HeteroRelation

        rng = np.random.default_rng(seed)

        def _random_digraph(n_src: int, n_dst: int, n_edges: int) -> nx.DiGraph:
            G = nx.DiGraph()
            src = rng.integers(0, n_src, size=n_edges)
            dst = rng.integers(0, n_dst, size=n_edges)
            G.add_edges_from(zip(src.tolist(), dst.tolist()))
            return G

        cite_G = _random_digraph(n_papers, n_papers, n_citations)
        cite_G.remove_edges_from(list(nx.selfloop_edges(cite_G)))

        write_G = _random_digraph(n_authors, n_papers, n_writes)
        venue_G = _random_digraph(n_papers, n_venues, n_published_at)

        relations = {
            "paper-cites-paper": HeteroRelation(
                src_type="paper", dst_type="paper",
                relation="cites", graph=cite_G,
            ),
            "author-writes-paper": HeteroRelation(
                src_type="author", dst_type="paper",
                relation="writes", graph=write_G,
            ),
            "paper-published_at-venue": HeteroRelation(
                src_type="paper", dst_type="venue",
                relation="published_at", graph=venue_G,
            ),
        }

        snap = HeteroGraphSnapshot(
            window_index=0,
            window_start=datetime(2010, 1, 1),
            window_end=datetime(2011, 1, 1),
            relations=relations,
            node_type_counts={"paper": n_papers, "author": n_authors, "venue": n_venues},
            dataset_name="ogbn_mag_synthetic",
        )
        logger.debug(
            "Generated synthetic hetero snapshot: %d node types, %d total edges.",
            len(snap.node_type_counts),
            snap.total_edges,
        )
        return snap
