"""CLI benchmark runner: load config → load/generate data → detect → report.

Usage
-----
    # With a real preprocessed dataset:
    python scripts/eval/run_benchmark.py --config configs/default.yaml

    # With synthetic data (no real dataset required — for CI / smoke tests):
    python scripts/eval/run_benchmark.py --config configs/default.yaml --synthetic

    # Override individual params:
    python scripts/eval/run_benchmark.py --config configs/default.yaml \\
        --technique COORDINATED --seed 7 --threshold 0.40

Output
------
Prints a BenchmarkReport summary to stdout and saves a JSON results file
to <output_dir>/<experiment_name>/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sin_defense.common.config import ExperimentConfig, load_config
from sin_defense.common.logging import setup_logging
from sin_defense.benchmarks import BenchmarkConfig, BenchmarkProtocol
from sin_defense.data import TemporalWindowBuilder, WikiTalkLoader
from sin_defense.data.schema import WindowedGraphState
from sin_defense.detectors import EnsembleDetector, RuleBasedDetector, TemporalCoordinationDetector

import logging

logger = logging.getLogger(__name__)


def build_detector(cfg: ExperimentConfig):
    """Instantiate the detector specified in cfg.detector."""
    dt = cfg.detector.lower()
    if dt == "rule":
        return RuleBasedDetector(detection_threshold=cfg.detection_threshold)
    if dt == "temporal":
        return TemporalCoordinationDetector(detection_threshold=cfg.detection_threshold)
    if dt == "ensemble":
        return EnsembleDetector.default(
            rule_weight=cfg.ensemble_rule_weight,
            temporal_weight=cfg.ensemble_temporal_weight,
            detection_threshold=cfg.detection_threshold,
        )
    raise ValueError(f"Unknown detector type: {cfg.detector!r}. Choose rule/temporal/ensemble.")


def load_or_generate_state(cfg: ExperimentConfig, synthetic: bool) -> WindowedGraphState:
    """Return a WindowedGraphState: load from disk, or generate synthetic if requested."""
    processed = ROOT / cfg.dataset.processed_path

    if synthetic:
        logger.info("Generating synthetic wiki-talk state (no real data required).")
        df = WikiTalkLoader.generate_synthetic(n_nodes=200, n_edges=5000, seed=cfg.seed)
        builder = TemporalWindowBuilder(
            freq=cfg.dataset.window_freq,
            min_edges=cfg.dataset.min_edges_per_window,
        )
        return builder.build(df, dataset_name=cfg.dataset.name)

    if processed.exists():
        logger.info("Loading preprocessed state from %s", processed)
        return WindowedGraphState.load(processed)

    raw = ROOT / cfg.dataset.raw_path
    if raw.exists():
        logger.info("Preprocessing from raw file %s", raw)
        loader = WikiTalkLoader(raw_path=raw)
        edges = loader.load_edges()
        builder = TemporalWindowBuilder(
            freq=cfg.dataset.window_freq,
            min_edges=cfg.dataset.min_edges_per_window,
        )
        state = builder.build(edges, dataset_name=cfg.dataset.name)
        state.save(processed)
        return state

    raise FileNotFoundError(
        f"Neither processed ({processed}) nor raw ({raw}) data found. "
        "Run scripts/data/preprocess_wiki_talk.py first, or pass --synthetic."
    )


def save_results(report, out_dir: Path, experiment_name: str) -> Path:
    """Serialise the benchmark report to JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "experiment": experiment_name,
        "technique": report.attack_spec.technique,
        "coordinated": report.attack_spec.coordinated,
        "budget_per_window": report.attack_spec.budget_per_window,
        "overall": {
            "f1": report.overall.f1,
            "precision": report.overall.precision,
            "recall": report.overall.recall,
            "fpr": report.overall.fpr,
            "auc_roc": report.overall.auc_roc,
            "detection_lag_mean": report.overall.detection_lag_mean,
            "n_windows": report.overall.n_windows,
            "n_attacked": report.overall.n_attacked,
            "n_tp": report.overall.n_tp,
            "n_fp": report.overall.n_fp,
            "n_fn": report.overall.n_fn,
            "n_tn": report.overall.n_tn,
        },
        "test": {
            "f1": report.test.f1,
            "precision": report.test.precision,
            "recall": report.test.recall,
            "fpr": report.test.fpr,
            "auc_roc": report.test.auc_roc,
        },
    }
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    logger.info("Results saved → %s", out_path)
    return out_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run a detection benchmark.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data instead of the real dataset.")
    parser.add_argument("--technique", help="Override config technique.")
    parser.add_argument("--seed", type=int, help="Override config seed.")
    parser.add_argument("--threshold", type=float, help="Override detection threshold.")
    args = parser.parse_args()

    # Load config.
    cfg = load_config(ROOT / args.config)
    if args.technique:
        cfg.technique = args.technique
    if args.seed is not None:
        cfg.seed = args.seed
    if args.threshold is not None:
        cfg.detection_threshold = args.threshold

    logger.info("Experiment: %s | Technique: %s | Detector: %s",
                cfg.experiment_name, cfg.technique, cfg.detector)

    # Data.
    state = load_or_generate_state(cfg, synthetic=args.synthetic)
    logger.info("State loaded: %d windows", state.total_windows)

    # Detector.
    detector = build_detector(cfg)

    # Benchmark.
    bench_cfg = BenchmarkConfig(
        technique=cfg.technique,
        attack_fraction=cfg.attack_fraction,
        budget_fraction=cfg.budget_fraction,
        coordinated=cfg.coordinated,
        feature_lookback=cfg.feature_lookback,
        train_frac=cfg.train_frac,
        val_frac=cfg.val_frac,
        seed=cfg.seed,
    )
    t0 = time.perf_counter()
    report = BenchmarkProtocol(bench_cfg).run(state, detector)
    elapsed = time.perf_counter() - t0

    # Print report.
    print("\n" + "=" * 60)
    print(report.summary())
    print(f"\nCompleted in {elapsed:.2f}s")
    print("=" * 60)

    # Save results.
    out_dir = ROOT / cfg.output_dir / cfg.experiment_name
    results_path = save_results(report, out_dir, cfg.experiment_name)
    print(f"Results → {results_path}")


if __name__ == "__main__":
    main()
