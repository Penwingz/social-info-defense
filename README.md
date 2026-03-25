# Social Information Network Defense

Detect coordinated and stealthy manipulation in temporal and heterogeneous social graphs.

## Project at a glance
- Goal: detect graph manipulation campaigns that spread across time windows and evade simple static signatures.
- Focus: temporal coordination, heterogeneous graph features, and benchmark-driven evaluation.
- Output: attack scores, labels, confidence, and reproducible experiment artifacts.

## Why this project matters
Most static or rule-threshold-only approaches are brittle under distribution shift and adaptive attacks. This project builds a stronger baseline by combining:
- structured temporal windowing,
- feature extraction and detector composition,
- benchmark protocols with reproducible metrics/report generation.

## Core documentation
- `PROJECT_GOAL.md` - scope, success criteria, and constraints.
- `docs/guide/PROJECT_OVERVIEW.md` - architecture, end-to-end workflow, and module responsibilities.
- `docs/architecture/PROJECT_STRUCTURE.md` - repository layout and interface contracts.
- `docs/guide/QUICK_REFERENCE.md` - concise planning summary.
- `docs/guide/DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md` - full planning/benchmark blueprint.
- `docs/decisions/PROJECT_DECISIONS.md` - key decisions and rationale.

## Repository structure
- `src/sin_defense/` - core package (data, features, detectors, benchmarks, common utils).
- `scripts/data/` - preprocessing and bootstrap scripts.
- `scripts/eval/` - smoke checks, benchmark runner, report generation.
- `scripts/train/` - reserved location for training/calibration entry scripts.
- `configs/` - experiment configuration files.
- `tests/` - unit/integration tests.
- `results/` - benchmark outputs and report artifacts.
- `data/` - local data staging (`raw`, `interim`, `processed`; mostly ignored in git).

## Quick start

### 1. Environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

### 2. Validate setup
```bash
python scripts/eval/run_smoke_checks.py
pytest -q
```

### 3. Run a benchmark (synthetic mode)
```bash
python scripts/eval/run_benchmark.py --config configs/default.yaml --synthetic
```

### 4. Generate report artifacts
```bash
python scripts/eval/generate_result_artifacts.py \
	--input results/default_roam_wiki/results.json \
	--out-dir results/reports/default_roam_wiki
```

### 5. Optional: preprocess real wiki-talk data
```bash
python scripts/data/preprocess_wiki_talk.py --download
python scripts/eval/run_benchmark.py --config configs/default.yaml
```

## Dataset path
- Primary temporal dataset: wiki-talk-temporal (SNAP)
- Secondary heterogeneous validation: ogbn-mag (OGB)

## Notes for observers
- The folder `example_SocialInfoNetwork` is local reference material and is always excluded from version control.
- `results/experiments/` is intentionally ignored; curated summaries are kept under `results/reports/`.
