"""Benchmark protocol: end-to-end attack injection → feature extraction → detection → metrics.

Usage
-----
    protocol = BenchmarkProtocol(config)
    report   = protocol.run(state, detector)
    print(report.summary())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sin_defense.data.schema import WindowedGraphState
from sin_defense.features.pipeline import FeaturePipeline
from .attacks import AttackGenerator
from .metrics import BenchmarkEvaluator
from .schema import AttackSpec, BenchmarkResult

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for one benchmark run.

    Fields
    ------
    technique         : Attack technique to inject (see attacks.py for valid names).
    attack_fraction   : Fraction of windows to attack (default 0.30 = 30%).
    budget_fraction   : Fraction of a window's edges to modify (default 0.15).
    coordinated       : Whether to attack consecutive windows (tests temporal coordination).
    feature_lookback  : lookback passed to TemporalFeatureExtractor.
    train_frac        : Fraction of windows used for training split (informational).
    val_frac          : Fraction of windows used for validation split (informational).
    seed              : Global random seed for reproducibility.
    """

    technique: str = "ROAM"
    attack_fraction: float = 0.30
    budget_fraction: float = 0.15
    coordinated: bool = False
    feature_lookback: int = 6
    train_frac: float = 0.70
    val_frac: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 < self.attack_fraction < 1.0):
            raise ValueError("attack_fraction must be in (0, 1).")
        if self.train_frac + self.val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must be < 1.0.")


@dataclass
class BenchmarkReport:
    """Full output of one protocol run.

    Contains split-level results (train / val / test) plus the overall result.
    """

    config: BenchmarkConfig
    attack_spec: AttackSpec
    overall: BenchmarkResult
    test: BenchmarkResult
    train: BenchmarkResult | None = None
    val: BenchmarkResult | None = None

    def summary(self) -> str:
        lines = [
            f"Technique : {self.attack_spec.technique}",
            f"Budget/win: {self.attack_spec.budget_per_window} edges",
            f"Coordinated: {self.attack_spec.coordinated}",
            f"  Overall  → {self.overall.summary()}",
            f"  Test     → {self.test.summary()}",
        ]
        if self.train:
            lines.append(f"  Train    → {self.train.summary()}")
        if self.val:
            lines.append(f"  Val      → {self.val.summary()}")
        return "\n".join(lines)


class BenchmarkProtocol:
    """Orchestrates attack injection → features → detection → evaluation.

    Args:
        config   : BenchmarkConfig controlling the run parameters.
    """

    def __init__(self, config: BenchmarkConfig | None = None) -> None:
        self.config = config or BenchmarkConfig()

    def run(self, state: WindowedGraphState, detector) -> BenchmarkReport:
        """Execute the full benchmark loop.

        Args:
            state   : Clean WindowedGraphState (no attack labels set).
            detector: Any object with a ``detect(list[FeatureBundle])`` method
                      returning ``list[DetectionResult]``.

        Returns:
            BenchmarkReport with overall + split-level metrics.
        """
        cfg = self.config
        n_attack_windows = max(1, int(cfg.attack_fraction * state.total_windows))

        # 1. Inject attacks.
        generator = AttackGenerator(budget_fraction=cfg.budget_fraction, seed=cfg.seed)
        attacked_state, spec = generator.inject_single(
            state,
            technique=cfg.technique,
            n_windows=n_attack_windows,
            coordinated=cfg.coordinated,
        )

        # 2. Chronological split.
        train_state, val_state, test_state = attacked_state.chronological_split(
            train_frac=cfg.train_frac, val_frac=cfg.val_frac
        )

        # 3. Extract features.
        pipeline = FeaturePipeline(lookback=cfg.feature_lookback)
        overall_bundles = pipeline.run(attacked_state)
        test_bundles = pipeline.run(test_state)
        train_bundles = pipeline.run(train_state)
        val_bundles = pipeline.run(val_state)

        # 4. Detect.
        overall_results = detector.detect(overall_bundles)
        test_results = detector.detect(test_bundles)
        train_results = detector.detect(train_bundles)
        val_results = detector.detect(val_bundles)

        # 5. Evaluate.
        evaluator = BenchmarkEvaluator()
        overall_metrics = evaluator.evaluate(overall_results, attacked_state, spec)
        test_metrics = evaluator.evaluate(test_results, test_state, spec)
        train_metrics = evaluator.evaluate(train_results, train_state, spec)
        val_metrics = evaluator.evaluate(val_results, val_state, spec)

        report = BenchmarkReport(
            config=cfg,
            attack_spec=spec,
            overall=overall_metrics,
            test=test_metrics,
            train=train_metrics,
            val=val_metrics,
        )
        logger.info("BenchmarkProtocol complete.\n%s", report.summary())
        return report
