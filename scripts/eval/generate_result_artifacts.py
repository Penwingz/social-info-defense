"""Generate report artifacts from a benchmark results.json file.

Usage:
    python scripts/eval/generate_result_artifacts.py \
        --input results/default_roam_wiki/results.json \
        --out-dir results/reports/default_roam_wiki
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_results(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return json.loads(path.read_text())


def write_metrics_csv(results: dict, out_dir: Path) -> Path:
    csv_path = out_dir / "metrics.csv"
    overall = results.get("overall", {})
    test = results.get("test", {})

    rows = [
        ("split", "f1", "precision", "recall", "fpr", "auc_roc", "detection_lag_mean"),
        (
            "overall",
            overall.get("f1", 0.0),
            overall.get("precision", 0.0),
            overall.get("recall", 0.0),
            overall.get("fpr", 0.0),
            overall.get("auc_roc", 0.0),
            overall.get("detection_lag_mean", 0.0),
        ),
        (
            "test",
            test.get("f1", 0.0),
            test.get("precision", 0.0),
            test.get("recall", 0.0),
            test.get("fpr", 0.0),
            test.get("auc_roc", 0.0),
            "",
        ),
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    return csv_path


def write_summary_md(results: dict, out_dir: Path) -> Path:
    md_path = out_dir / "summary.md"
    experiment = results.get("experiment", "unknown")
    technique = results.get("technique", "unknown")
    coordinated = results.get("coordinated", False)
    budget = results.get("budget_per_window", "unknown")

    overall = results.get("overall", {})
    test = results.get("test", {})

    content = f"""# Benchmark Summary: {experiment}

## Configuration
- Technique: {technique}
- Coordinated attack: {coordinated}
- Budget per window: {budget}

## Overall Metrics
- F1: {overall.get('f1', 0.0):.4f}
- Precision: {overall.get('precision', 0.0):.4f}
- Recall: {overall.get('recall', 0.0):.4f}
- FPR: {overall.get('fpr', 0.0):.4f}
- AUC ROC: {overall.get('auc_roc', 0.0):.4f}
- Mean Detection Lag: {overall.get('detection_lag_mean', 0.0):.2f}

## Test Metrics
- F1: {test.get('f1', 0.0):.4f}
- Precision: {test.get('precision', 0.0):.4f}
- Recall: {test.get('recall', 0.0):.4f}
- FPR: {test.get('fpr', 0.0):.4f}
- AUC ROC: {test.get('auc_roc', 0.0):.4f}

## Files
- metrics.csv
- metric_bars.png
"""
    md_path.write_text(content)
    return md_path


def write_metric_plot(results: dict, out_dir: Path) -> Path:
    plot_path = out_dir / "metric_bars.png"
    overall = results.get("overall", {})
    labels = ["F1", "Precision", "Recall", "1-FPR", "AUC"]
    values = [
        overall.get("f1", 0.0),
        overall.get("precision", 0.0),
        overall.get("recall", 0.0),
        1.0 - overall.get("fpr", 0.0),
        overall.get("auc_roc", 0.0),
    ]

    plt.figure(figsize=(8, 4))
    plt.bar(labels, values)
    plt.ylim(0.0, 1.0)
    plt.title("Overall Detection Metrics")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return plot_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to results.json")
    parser.add_argument("--out-dir", required=True, help="Output report directory")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(input_path)
    csv_path = write_metrics_csv(results, out_dir)
    md_path = write_summary_md(results, out_dir)
    plot_path = write_metric_plot(results, out_dir)

    print(f"Wrote: {csv_path}")
    print(f"Wrote: {md_path}")
    print(f"Wrote: {plot_path}")


if __name__ == "__main__":
    main()
