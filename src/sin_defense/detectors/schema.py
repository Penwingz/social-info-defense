"""Output schema for all detector modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class DetectionResult:
    """Per-window output from any detector."""

    window_index: int
    window_start: datetime
    dataset_name: str
    attack_score: float
    label: bool
    confidence: float
    rationale: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 <= self.attack_score <= 1.0):
            raise ValueError(f"attack_score must be in [0, 1], got {self.attack_score}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
