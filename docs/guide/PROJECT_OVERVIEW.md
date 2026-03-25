# Project Overview

## Mission
Build a robust framework to detect stealthy graph manipulation in temporal and heterogeneous social information networks.

## Problem framing
Given a sequence of graph windows (and optional node/edge types), identify campaigns that:
1. Coordinate changes across multiple windows.
2. Preserve plausible behavior while altering network structure.
3. Adapt to avoid fixed rule signatures.

## End-to-end workflow
1. Data ingestion and temporal windowing.
2. Feature extraction per window.
3. Detector inference (rule, temporal, ensemble).
4. Benchmark protocol with injected attack scenarios.
5. Artifact generation (JSON results, CSV metrics, markdown summary, plots).

## Package architecture
- `src/sin_defense/data/`
  - loaders and temporal window construction.
  - typed graph state schemas.
- `src/sin_defense/features/`
  - static/temporal/heterogeneous feature pipelines.
- `src/sin_defense/detectors/`
  - rule-based detector.
  - temporal coordination detector.
  - ensemble detector.
- `src/sin_defense/benchmarks/`
  - attack simulation utilities.
  - protocol execution and metric aggregation.
- `src/sin_defense/common/`
  - config loading and logging.

## Scripts and expected usage
- `scripts/data/preprocess_wiki_talk.py`
  - preprocesses wiki-talk into monthly windowed state.
- `scripts/eval/run_benchmark.py`
  - runs configured benchmark; supports synthetic mode for quick validation.
- `scripts/eval/generate_result_artifacts.py`
  - generates human-readable report assets from benchmark JSON output.
- `scripts/eval/run_smoke_checks.py`
  - verifies required repository files and basic setup.

## Reproducibility contract
- Config-driven execution through `configs/*.yaml`.
- Deterministic controls via seed in config.
- Standardized output layout in `results/`.
- Test suite in `tests/` for regression coverage.

## Current scope
In scope:
- Temporal graph feature/state modeling.
- Hybrid detection components.
- Budget-aware benchmark protocol.
- Repeatable evaluation artifacts.

Out of scope (current phase):
- Real-time distributed serving.
- Incident response orchestration.
- Full end-user platform UI.
