"""Common utilities and shared data structures for the project."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    """Simple dataset configuration descriptor used by scripts."""

    name: str
    root_path: str
    is_temporal: bool = True
    is_heterogeneous: bool = False
