"""Preprocess the SNAP wiki-Talk-temporal dataset into a WindowedGraphState.

Usage
-----
    # From project root with the venv active:
    python scripts/data/preprocess_wiki_talk.py

    # Custom paths:
    python scripts/data/preprocess_wiki_talk.py \\
        --raw  data/raw/wiki-Talk.txt \\
        --out  data/processed/wiki_talk_monthly.pkl \\
        --freq M --min-edges 10

    # Download the raw file first (if not already present):
    python scripts/data/preprocess_wiki_talk.py --download

Download link (SNAP):
    http://snap.stanford.edu/data/wiki-talk-temporal.txt.gz

The output pickle can be loaded with:
    from sin_defense.data.schema import WindowedGraphState
    state = WindowedGraphState.load("data/processed/wiki_talk_monthly.pkl")
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make project importable when run from root.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sin_defense.common.logging import setup_logging
from sin_defense.data.loaders import WikiTalkLoader
from sin_defense.data.windows import TemporalWindowBuilder

import logging

logger = logging.getLogger(__name__)


def download_wiki_talk(dest: Path) -> None:
    """Download wiki-Talk.txt.gz from SNAP and decompress to dest."""
    import gzip
    import urllib.request

    gz_url = "http://snap.stanford.edu/data/wiki-talk-temporal.txt.gz"
    gz_path = dest.with_suffix(".txt.gz")

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s → %s", gz_url, gz_path)

    def _progress(count, block_size, total_size):
        pct = int(count * block_size * 100 / max(total_size, 1))
        print(f"\r  {pct:3d}%", end="", flush=True)

    urllib.request.urlretrieve(gz_url, gz_path, reporthook=_progress)
    print()  # newline after progress

    logger.info("Decompressing %s → %s", gz_path, dest)
    with gzip.open(gz_path, "rb") as f_in, dest.open("wb") as f_out:
        while chunk := f_in.read(1 << 20):  # 1 MB chunks
            f_out.write(chunk)

    gz_path.unlink()
    logger.info("Download complete: %s (%.1f MB)", dest, dest.stat().st_size / 1e6)


def preprocess(
    raw_path: Path,
    out_path: Path,
    freq: str,
    min_edges: int,
) -> None:
    loader = WikiTalkLoader(raw_path=raw_path)
    logger.info("Loading edges from %s …", raw_path)
    t0 = time.perf_counter()
    edges = loader.load_edges()
    t1 = time.perf_counter()
    logger.info("  Loaded %d edges in %.1fs", len(edges), t1 - t0)

    builder = TemporalWindowBuilder(freq=freq, min_edges=min_edges)
    logger.info("Building temporal windows (freq=%s, min_edges=%d) …", freq, min_edges)
    t2 = time.perf_counter()
    state = builder.build(edges, dataset_name="wiki_talk")
    t3 = time.perf_counter()
    logger.info(
        "  Built %d windows in %.1fs  [%s → %s]",
        state.total_windows,
        t3 - t2,
        state.time_range[0].date(),
        state.time_range[1].date(),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    state.save(out_path)
    logger.info("Saved → %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)

    # Quick sanity report.
    print("\n=== Preprocessing Summary ===")
    print(f"  Raw edges      : {len(edges):,}")
    print(f"  Temporal windows: {state.total_windows}")
    if state.total_windows:
        start, end = state.time_range
        print(f"  Time range     : {start.date()} → {end.date()}")
        avg_nodes = sum(s.num_nodes for s in state) / state.total_windows
        avg_edges = sum(s.num_edges for s in state) / state.total_windows
        print(f"  Avg nodes/win  : {avg_nodes:.0f}")
        print(f"  Avg edges/win  : {avg_edges:.0f}")
    print(f"  Output         : {out_path}")


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Preprocess wiki-Talk temporal data.")
    parser.add_argument("--raw", default="data/raw/wiki-Talk.txt",
                        help="Path to raw wiki-Talk.txt file.")
    parser.add_argument("--out", default="data/processed/wiki_talk_monthly.pkl",
                        help="Output path for the pickled WindowedGraphState.")
    parser.add_argument("--freq", default="M",
                        help="Pandas Period frequency for windowing (default: M = monthly).")
    parser.add_argument("--min-edges", type=int, default=10,
                        help="Minimum edges per window (default: 10).")
    parser.add_argument("--download", action="store_true",
                        help="Download the raw file from SNAP before preprocessing.")
    args = parser.parse_args()

    raw_path = ROOT / args.raw
    out_path = ROOT / args.out

    if args.download:
        download_wiki_talk(raw_path)

    if not raw_path.exists():
        print(f"ERROR: Raw file not found: {raw_path}")
        print("Run with --download to fetch it, or place it manually.")
        sys.exit(1)

    preprocess(raw_path, out_path, freq=args.freq, min_edges=args.min_edges)


if __name__ == "__main__":
    main()
