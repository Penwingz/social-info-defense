"""Typed output schema for all detector modules.

Interface contract (from PROJECT_STRUCTURE.md):
    Detector module returns attack_score, label, confidence, and rationale keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class DetectionResult:
    """Per-window output from any detector.

    All detector implementations must return this type so that the ensemble
    and benchmark harness can consume them uniformly.

    Fields
    ------
    window_index   : Matches GraphSnapshot.window_index.
    window_start   : Start timestamp of the window.
    dataset_name   : Source dataset label.
    attack_score   : Aggregate suspicion score in [0.0, 1.0].
                     Higher = more suspicious.
    label          : True if the detector flags this window as attacked.
                     Derived from attack_score >= detection_threshold.
    confidence     : Detector's self-reported confidence in the label [0.0, 1.0].
                     For rule-based detectors this equals attack_score; for
                     learned detectors this may be calibrated separately.
    rationale      : Free-form dict carrying per-technique scores, fired rule
                     names, and any detector-specific diagnostics.
                     Required keys: "detector_type", "top_technique".
    """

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
