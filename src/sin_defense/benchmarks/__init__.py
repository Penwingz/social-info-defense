"""Benchmarks module: attack synthesis, evaluation metrics, and protocol runner.

Public API
----------
AttackSpec        -- Immutable descriptor for one synthetic attack campaign.
BenchmarkResult   -- Aggregated evaluation metrics (F1, AUC, detection lag, etc.).
BenchmarkConfig   -- Configuration dataclass for BenchmarkProtocol.
BenchmarkReport   -- Full per-split report from one protocol run.
BenchmarkProtocol -- End-to-end: inject → features → detect → evaluate.
AttackGenerator   -- Injects ROAM/GUARDIAN/SELADON/SHRINK/TAME/COORDINATED attacks.
BenchmarkEvaluator -- Computes metrics from DetectionResult + labelled state.
"""

from .attacks import AttackGenerator
from .metrics import BenchmarkEvaluator
from .protocol import BenchmarkConfig, BenchmarkProtocol, BenchmarkReport
from .schema import AttackSpec, BenchmarkResult

__all__ = [
    "AttackSpec",
    "BenchmarkResult",
    "BenchmarkConfig",
    "BenchmarkReport",
    "BenchmarkProtocol",
    "AttackGenerator",
    "BenchmarkEvaluator",
]
