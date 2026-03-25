# Social Information Network Defense

This repository contains the new project implementation for robust temporal and heterogeneous graph manipulation detection.

## What This Repository Is
- Active project workspace for the redefined SIN defense project.
- Structured implementation area for data pipelines, modeling, evaluation, and operations.
- Source of truth for project goal, architecture, and benchmark plans.

## What This Repository Is Not
- The folder `example_SocialInfoNetwork` is local reference material only.
- It is excluded from version control via `.gitignore`.

## Project Goal
Build a detection system that identifies stealthy and coordinated manipulation campaigns in temporal and heterogeneous information networks, with calibrated confidence and robustness testing.

See:
- `PROJECT_GOAL.md`
- `docs/guide/QUICK_REFERENCE.md`
- `docs/guide/DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md`
- `docs/decisions/PROJECT_DECISIONS.md`

## Recommended Baseline Datasets
- Primary: wiki-talk-temporal (SNAP)
- Secondary: ogbn-mag (OGB)

## Repository Structure
- `src/sin_defense/`: Core Python package
- `configs/`: Experiment and runtime configs
- `scripts/`: Data prep, training, and evaluation entry scripts
- `tests/`: Unit/integration tests
- `docs/`: Project docs and design records
- `data/`: Local data staging (ignored except placeholders)
- `.claude/`: Private Claude guidance (ignored)

## Next Implementation Milestones
1. Implement temporal data ingestion and monthly window builder.
2. Implement baseline feature extraction and detector compatibility layer.
3. Add temporal coordination detector and benchmark harness.
4. Add heterogeneous extension path for ogbn-mag.
