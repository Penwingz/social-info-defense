"""Logging setup helper.

Call ``setup_logging()`` once at the entry point of any script or notebook cell
to get consistent, levelled output across the whole package.
"""

from __future__ import annotations

import logging
import sys


def setup_logging(level: int | str = logging.INFO, log_file: str | None = None) -> None:
    """Configure root logger; optionally tee to a log file."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers, force=True)

    # Suppress noisy third-party loggers.
    for noisy in ("matplotlib", "PIL", "urllib3", "networkx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
