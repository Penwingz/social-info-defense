"""Typed containers for benchmark attack specs and evaluation results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AttackSpec:
    """Describes one synthetic attack campaign injected into a WindowedGraphState.

    Fields
    ------
    technique        : Name of the technique injected (e.g. "ROAM", "TAME").
    target_windows   : List of window_index values that were modified.
    budget_per_window: Number of edge operations applied per attacked window.
    seed             : RNG seed used during injection (for reproducibility).
    coordinated      : True if the attack spans multiple windows intentionally.
    """

    technique: str
    target_windows: tuple[int, ...]
    budget_per_window: int
    seed: int
    coordinated: bool = False


@dataclass
class BenchmarkResult:
    """Aggregated evaluation metrics from one benchmark run.

    All float metrics are in [0, 1] unless otherwise noted.
    """

    # Core classification metrics
    precision: float
    recall: float
    f1: float
    fpr: float         # false positive rate = FP / (FP + TN)
    auc_roc: float

    # Temporal quality
    detection_lag_mean: float   # mean windows between attack start and first detection
    detection_lag_median: float

    # Dataset statistics
    n_windows: int
    n_attacked: int
    n_clean: int
    n_tp: int
    n_fp: int
    n_fn: int
    n_tn: int

    # Per-technique breakdown (may be empty if not computed)
    per_technique_f1: dict[str, float] = field(default_factory=dict)

    # Metadata for reproducibility
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def true_positive_rate(self) -> float:
        return self.recall

    def summary(self) -> str:
        return (
            f"F1={self.f1:.3f}  Precision={self.precision:.3f}  "
            f"Recall={self.recall:.3f}  FPR={self.fpr:.3f}  "
            f"AUC={self.auc_roc:.3f}  DetLag={self.detection_lag_mean:.1f}w  "
            f"Attacked={self.n_attacked}/{self.n_windows}"
        )
