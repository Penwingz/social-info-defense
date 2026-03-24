"""Temporal window builder: converts edge DataFrames into WindowedGraphState.

The builder groups timestamped edges by a pandas Period frequency (e.g. monthly),
builds a nx.DiGraph per window, and assembles a WindowedGraphState for downstream
feature extraction and detection.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import networkx as nx
import pandas as pd

from .schema import GraphSnapshot, WindowedGraphState

logger = logging.getLogger(__name__)


# Mapping from modern pandas offset aliases (used in resample/groupby) to Period
# frequency aliases (used in to_period / Period constructor).  Pandas 2.2+ uses
# "ME" for month-end offsets but Period still requires the legacy "M" alias.
_OFFSET_TO_PERIOD_FREQ: dict[str, str] = {
    "ME": "M",
    "QE": "Q",
    "YE": "Y",
    "YS": "Y",
    "QS": "Q",
    "MS": "M",
    "BMS": "M",
    "BME": "M",
}


def _normalize_period_freq(freq: str) -> str:
    """Convert an offset-style freq string to a Period-compatible alias."""
    # Strip leading numeric multiplier (e.g. "1ME" → "ME", "2W" → "W").
    stripped = freq.lstrip("0123456789")
    return _OFFSET_TO_PERIOD_FREQ.get(stripped, stripped)


class TemporalWindowBuilder:
    """Build ordered temporal snapshots from a flat edge DataFrame.

    Args:
        freq: Pandas frequency string controlling window granularity.
              Common values: ``"M"`` (monthly), ``"W"`` (weekly), ``"Y"`` (yearly).
              Both offset aliases (``"ME"``) and Period aliases (``"M"``) are accepted.
        min_edges: Minimum number of edges a window must contain to be included.
                   Windows below this threshold are silently dropped with a log entry.
    """

    def __init__(self, freq: str = "M", min_edges: int = 10) -> None:
        self.freq = freq
        self._period_freq = _normalize_period_freq(freq)
        self.min_edges = min_edges

    def build(self, edges: pd.DataFrame, dataset_name: str = "unknown") -> WindowedGraphState:
        """Build a WindowedGraphState from a temporal edge DataFrame.

        Args:
            edges: DataFrame with columns [source, target, timestamp].
                   ``timestamp`` must be UNIX seconds (int64).
            dataset_name: Label attached to the returned WindowedGraphState.

        Returns:
            WindowedGraphState with chronologically ordered GraphSnapshot list.

        Raises:
            ValueError: If required columns are missing from ``edges``.
        """
        required = {"source", "target", "timestamp"}
        missing = required - set(edges.columns)
        if missing:
            raise ValueError(f"Edge DataFrame missing columns: {missing}")

        if edges.empty:
            logger.warning("Empty edge DataFrame passed to TemporalWindowBuilder.build().")
            return WindowedGraphState(snapshots=[], dataset_name=dataset_name, window_freq=self.freq)

        df = edges.copy()
        df["_dt"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        # Drop UTC timezone before Period conversion (UNIX timestamps have no
        # meaningful timezone context for windowing purposes).
        df["_dt_naive"] = df["_dt"].dt.tz_localize(None)
        df["_period"] = df["_dt_naive"].dt.to_period(self._period_freq)

        snapshots: list[GraphSnapshot] = []
        window_index = 0

        for period, group in df.groupby("_period", sort=True):
            if len(group) < self.min_edges:
                logger.debug(
                    "Skipping window %s: only %d edges (min_edges=%d).",
                    period,
                    len(group),
                    self.min_edges,
                )
                continue

            snap = self._make_snapshot(window_index, period, group, dataset_name)
            snapshots.append(snap)
            window_index += 1

        logger.info(
            "Built %d windows (freq=%s, min_edges=%d) for dataset %r.",
            len(snapshots),
            self.freq,
            self.min_edges,
            dataset_name,
        )
        return WindowedGraphState(
            snapshots=snapshots,
            dataset_name=dataset_name,
            window_freq=self.freq,
        )

    def _make_snapshot(
        self,
        window_index: int,
        period: pd.Period,
        group: pd.DataFrame,
        dataset_name: str,
    ) -> GraphSnapshot:
        """Build one GraphSnapshot from a group of edges within a single period."""
        start_dt = period.start_time.to_pydatetime()
        end_dt = period.end_time.to_pydatetime()

        # Ensure timezone-naive datetimes for consistent comparisons.
        if start_dt.tzinfo is not None:
            start_dt = start_dt.replace(tzinfo=None)
        if end_dt.tzinfo is not None:
            end_dt = end_dt.replace(tzinfo=None)

        G = nx.DiGraph()
        G.add_edges_from(zip(group["source"].tolist(), group["target"].tolist()))

        return GraphSnapshot(
            window_index=window_index,
            window_start=start_dt,
            window_end=end_dt,
            graph=G,
            dataset_name=dataset_name,
            meta={"period_label": str(period), "raw_edge_count": len(group)},
        )
