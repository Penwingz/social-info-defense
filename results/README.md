# Results Directory

This directory stores benchmark outputs and post-processed artifacts.

## Layout
- `experiments/`: Raw outputs from benchmark runs.
- `reports/`: Human-readable summaries and visualizations.

## Version Control Policy
- `results/experiments/` is ignored in git because it contains reproducible run artifacts.
- `results/reports/` is tracked for curated summaries and plots worth sharing.

## Suggested Workflow
1. Run benchmark via `scripts/eval/run_benchmark.py`.
2. Copy or move the generated `results.json` into `results/experiments/<experiment_name>/`.
3. Generate report artifacts with `scripts/eval/generate_result_artifacts.py`.
4. Keep one report folder per experiment in `results/reports/`.
