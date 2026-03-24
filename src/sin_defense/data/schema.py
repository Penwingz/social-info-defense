"""Typed schema dataclasses for the data module.

All downstream modules (features, detectors) consume these types.
Interface contract: data module outputs WindowedGraphState objects.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class GraphSnapshot:
    """Immutable-intent container for a single temporal window graph.

    The ``graph`` field is a mutable nx.DiGraph, so equality and hashing
    are based on (window_index, dataset_name) rather than graph content.
    """

    window_index: int
    window_start: datetime
    window_end: datetime
    graph: nx.DiGraph = field(repr=False, compare=False)
    dataset_name: str = ""
    # Optional ground-truth label for benchmark evaluation:
    #   None = unlabelled, False = clean window, True = attacked window.
    attack_label: bool | None = field(default=None, compare=False)
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if self.window_start >= self.window_end:
            raise ValueError(
                f"window_start ({self.window_start}) must be before window_end ({self.window_end})"
            )

    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    def __repr__(self) -> str:
        return (
            f"GraphSnapshot(idx={self.window_index}, "
            f"start={self.window_start.date()}, end={self.window_end.date()}, "
            f"nodes={self.num_nodes}, edges={self.num_edges})"
        )


@dataclass
class WindowedGraphState:
    """Ordered sequence of GraphSnapshot objects representing a dataset's temporal evolution.

    Produced by TemporalWindowBuilder and consumed by feature extractors and detectors.
    """

    snapshots: list[GraphSnapshot]
    dataset_name: str
    window_freq: str  # pandas Period frequency string, e.g. "1M", "1W"

    # Internal O(1) index built in __post_init__; excluded from repr/compare.
    _index: dict[int, GraphSnapshot] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.snapshots:
            logger.warning("WindowedGraphState created with zero snapshots.")
            self._index = {}
            return
        # Enforce chronological order and build lookup index.
        self._index = {}
        for i in range(1, len(self.snapshots)):
            if self.snapshots[i].window_start < self.snapshots[i - 1].window_start:
                raise ValueError(
                    f"Snapshots are not in chronological order at index {i}."
                )
        for snap in self.snapshots:
            self._index[snap.window_index] = snap

    @property
    def total_windows(self) -> int:
        return len(self.snapshots)

    @property
    def time_range(self) -> tuple[datetime, datetime]:
        if not self.snapshots:
            raise ValueError("No snapshots available to determine time range.")
        return self.snapshots[0].window_start, self.snapshots[-1].window_end

    def get_snapshot(self, window_index: int) -> GraphSnapshot:
        """Retrieve snapshot by window_index in O(1)."""
        try:
            return self._index[window_index]
        except KeyError:
            raise KeyError(f"No snapshot with window_index={window_index}")

    def chronological_split(
        self, train_frac: float = 0.7, val_frac: float = 0.15
    ) -> tuple[WindowedGraphState, WindowedGraphState, WindowedGraphState]:
        """Split snapshots chronologically into train / val / test subsets.

        Fractions must sum to ≤ 1.0.  The test set receives the remainder.
        This enforces the guideline: no future data leaks into training.

        Args:
            train_frac: Fraction of windows for training (default 0.70).
            val_frac:   Fraction of windows for validation (default 0.15).

        Returns:
            Tuple of (train, val, test) WindowedGraphState objects.
        """
        if train_frac + val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must be < 1.0 to leave a test set.")
        n = len(self.snapshots)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)

        def _sub(snaps: list[GraphSnapshot], suffix: str) -> WindowedGraphState:
            return WindowedGraphState(
                snapshots=snaps,
                dataset_name=f"{self.dataset_name}_{suffix}",
                window_freq=self.window_freq,
            )

        return (
            _sub(self.snapshots[:n_train], "train"),
            _sub(self.snapshots[n_train : n_train + n_val], "val"),
            _sub(self.snapshots[n_train + n_val :], "test"),
        )

    def save(self, path: Path | str) -> None:
        """Persist this WindowedGraphState to disk via pickle.

        Args:
            path: Destination file path (e.g. ``data/processed/wiki_talk.pkl``).
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved WindowedGraphState (%d windows) to %s", self.total_windows, dest)

    @staticmethod
    def load(path: Path | str) -> WindowedGraphState:
        """Load a WindowedGraphState from a pickle file produced by :meth:`save`.

        Args:
            path: Path to the pickle file.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"WindowedGraphState file not found: {src}")
        with src.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, WindowedGraphState):
            raise TypeError(f"Expected WindowedGraphState, got {type(obj).__name__}")
        logger.info("Loaded WindowedGraphState (%d windows) from %s", obj.total_windows, src)
        return obj

    def __len__(self) -> int:
        return len(self.snapshots)

    def __iter__(self):
        return iter(self.snapshots)

    def __repr__(self) -> str:
        tr = self.time_range if self.snapshots else ("N/A", "N/A")
        return (
            f"WindowedGraphState(dataset={self.dataset_name!r}, "
            f"freq={self.window_freq!r}, windows={self.total_windows}, "
            f"range={tr[0]} → {tr[1]})"
        )
