"""Typed configuration objects for datasets, experiments, and logging.

All configs are plain dataclasses (no pydantic dependency) so they can be
instantiated directly in code or loaded from YAML via ``from_dict()``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Dataset config
# ---------------------------------------------------------------------------

@dataclass
class DatasetConfig:
    """Locates one dataset on disk and describes its structure."""

    name: str                        # human label, e.g. "wiki_talk"
    raw_path: str                    # path to raw downloaded file/directory
    processed_path: str              # path to save/load the processed WindowedGraphState
    window_freq: str = "M"           # pandas Period frequency for windowing
    min_edges_per_window: int = 10   # filter sparse windows below this threshold
    is_temporal: bool = True
    is_heterogeneous: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DatasetConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Experiment config
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Full experiment configuration, combining dataset + benchmark settings."""

    experiment_name: str
    dataset: DatasetConfig

    # Attack parameters
    technique: str = "ROAM"
    attack_fraction: float = 0.30
    budget_fraction: float = 0.15
    coordinated: bool = False

    # Feature extraction
    feature_lookback: int = 6

    # Train/val/test split (chronological)
    train_frac: float = 0.70
    val_frac: float = 0.15

    # Detector
    detector: str = "ensemble"       # "rule", "temporal", "ensemble"
    detection_threshold: float = 0.45
    ensemble_rule_weight: float = 0.60
    ensemble_temporal_weight: float = 0.40

    # Reproducibility
    seed: int = 42

    # Output
    output_dir: str = "results"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExperimentConfig:
        dataset_d = d.pop("dataset", {})
        dataset = DatasetConfig.from_dict(dataset_d)
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(dataset=dataset, **valid)

    def output_path(self) -> Path:
        return Path(self.output_dir) / self.experiment_name


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file.

    Requires PyYAML (``pip install pyyaml``).  Falls back with ImportError
    if not available — configs can always be built programmatically.
    """
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load YAML configs: pip install pyyaml"
        ) from exc

    with open(path) as fh:
        raw = yaml.safe_load(fh)

    return ExperimentConfig.from_dict(raw)
