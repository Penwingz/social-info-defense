# Project Structure

## Directory Map

- `src/sin_defense/`
  - `common/`: Shared utilities and config objects
  - `data/`: Dataset adapters, schema validation, temporal windows
  - `features/`: Static, temporal, and heterogeneous feature extraction
  - `detectors/`: Rule-based, temporal coordination, heterogeneous and ensemble detectors
  - `benchmarks/`: Attack simulation, protocol runners, metrics, reports
- `configs/`: YAML/TOML experiment configs
- `scripts/data/`: CLI scripts for downloading and preprocessing data
- `scripts/train/`: Training and calibration runs
- `scripts/eval/`: Evaluation and benchmark execution
- `tests/`: Unit and integration tests
- `docs/`: Guide, architecture, benchmark, decisions, and ops docs
- `data/`: Local storage (ignored except placeholders)
- `.claude/`: Private AI guidance (ignored)

## First Build Order
1. `src/sin_defense/data/`
2. `src/sin_defense/features/`
3. `src/sin_defense/detectors/rule_detector.py`
4. `src/sin_defense/benchmarks/protocol.py`
5. `src/sin_defense/detectors/temporal_detector.py`
6. `src/sin_defense/detectors/ensemble.py`

## Interface Contract (Initial)
- Data module outputs windowed graph state objects.
- Feature module outputs typed feature bundles per window.
- Detector module returns attack score, label, confidence, and rationale keys.
- Benchmark module aggregates metrics by attack family and budget.
