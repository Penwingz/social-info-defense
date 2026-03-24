"""Common utilities: typed configs and logging setup.

Public API
----------
DatasetConfig     -- Locates a dataset on disk and describes its structure.
ExperimentConfig  -- Full experiment configuration (dataset + benchmark params).
load_config       -- Load ExperimentConfig from a YAML file.
setup_logging     -- Configure root logger for the package.
"""

from .config import DatasetConfig, ExperimentConfig, load_config
from .logging import setup_logging

__all__ = [
    "DatasetConfig",
    "ExperimentConfig",
    "load_config",
    "setup_logging",
]
