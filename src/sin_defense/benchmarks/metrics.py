"""Evaluation metrics for detection results.

Computes standard binary-classification metrics plus temporal-specific metrics
(detection lag) from a list of DetectionResult objects and ground-truth labels.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from sin_defense.data.schema import WindowedGraphState
from sin_defense.detectors.schema import DetectionResult
from .schema import BenchmarkResult

logger = logging.getLogger(__name__)


def _confusion(preds: list[bool], labels: list[bool]) -> tuple[int, int, int, int]:
    """Return (TP, FP, FN, TN)."""
    tp = sum(p and l for p, l in zip(preds, labels))
    fp = sum(p and not l for p, l in zip(preds, labels))
    fn = sum(not p and l for p, l in zip(preds, labels))
    tn = sum(not p and not l for p, l in zip(preds, labels))
    return tp, fp, fn, tn


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default


def _auc_roc(scores: list[float], labels: list[bool]) -> float:
    """Compute AUC-ROC via the trapezoidal rule (no sklearn dependency)."""
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5  # undefined — return chance

    tp = fp = 0
    prev_tp = prev_fp = 0
    auc = 0.0
    prev_score = None

    for score, label in paired:
        if score != prev_score and prev_score is not None:
            auc += _trapezoid(fp, prev_fp, tp, prev_tp, n_pos, n_neg)
            prev_tp, prev_fp = tp, fp
        if label:
            tp += 1
        else:
            fp += 1
        prev_score = score

    auc += _trapezoid(fp, prev_fp, tp, prev_tp, n_pos, n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _trapezoid(fp: int, prev_fp: int, tp: int, prev_tp: int,
               n_pos: int, n_neg: int) -> float:
    x1, x2 = prev_fp / n_neg, fp / n_neg
    y1, y2 = prev_tp / n_pos, tp / n_pos
    return abs(x2 - x1) * (y1 + y2) / 2.0


def _detection_lag(
    results: list[DetectionResult],
    attacked_indices: set[int],
) -> tuple[float, float]:
    """Compute mean and median windows between attack start and first detection.

    For each contiguous attacked block, find the first window_index where
    label=True.  Lag = (first_detected_index - block_start_index).
    Returns (mean_lag, median_lag); both 0.0 if no attacks were detected.
    """
    # Build a map: window_index → (label, attack_flag)
    idx_map = {r.window_index: r.label for r in results}

    # Find contiguous attack blocks by sorting the attacked indices.
    if not attacked_indices:
        return 0.0, 0.0

    sorted_attacked = sorted(attacked_indices)
    blocks: list[list[int]] = []
    current: list[int] = [sorted_attacked[0]]
    for idx in sorted_attacked[1:]:
        if idx == current[-1] + 1:
            current.append(idx)
        else:
            blocks.append(current)
            current = [idx]
    blocks.append(current)

    lags: list[float] = []
    for block in blocks:
        block_start = block[0]
        for idx in block:
            if idx_map.get(idx, False):
                lags.append(float(idx - block_start))
                break
        # If block never detected, we don't count a lag (missed attack).

    if not lags:
        return 0.0, 0.0
    return float(np.mean(lags)), float(np.median(lags))


class BenchmarkEvaluator:
    """Compute evaluation metrics from detection results and ground-truth state.

    Args:
        min_score_for_auc: Scores are taken from DetectionResult.attack_score.
                           This parameter is reserved for future calibration.
    """

    def __init__(self) -> None:
        pass

    def evaluate(
        self,
        results: list[DetectionResult],
        state: WindowedGraphState,
        attack_spec: AttackSpec | None = None,  # type: ignore[name-defined]
    ) -> BenchmarkResult:
        """Compute all metrics.

        Args:
            results    : Ordered list of DetectionResult (one per window).
            state      : WindowedGraphState with attack_label set on each snapshot.
            attack_spec: Optional AttackSpec for per-technique breakdown.

        Returns:
            BenchmarkResult with all metrics populated.
        """
        if len(results) != len(state.snapshots):
            raise ValueError(
                f"results length ({len(results)}) != state snapshots ({len(state.snapshots)})."
            )

        labels = [bool(s.attack_label) for s in state.snapshots]
        preds = [r.label for r in results]
        scores = [r.attack_score for r in results]

        tp, fp, fn, tn = _confusion(preds, labels)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        fpr = _safe_div(fp, fp + tn)
        auc = _auc_roc(scores, labels)

        attacked_indices = {
            s.window_index for s in state.snapshots if s.attack_label
        }
        lag_mean, lag_median = _detection_lag(results, attacked_indices)

        n_attacked = sum(labels)
        n_clean = len(labels) - n_attacked

        logger.info(
            "Evaluation: F1=%.3f Prec=%.3f Rec=%.3f FPR=%.3f AUC=%.3f DetLag=%.1f",
            f1, precision, recall, fpr, auc, lag_mean,
        )

        meta: dict = {}
        if attack_spec is not None:
            meta["technique"] = attack_spec.technique
            meta["budget_per_window"] = attack_spec.budget_per_window

        return BenchmarkResult(
            precision=precision,
            recall=recall,
            f1=f1,
            fpr=fpr,
            auc_roc=auc,
            detection_lag_mean=lag_mean,
            detection_lag_median=lag_median,
            n_windows=len(labels),
            n_attacked=n_attacked,
            n_clean=n_clean,
            n_tp=tp,
            n_fp=fp,
            n_fn=fn,
            n_tn=tn,
            meta=meta,
        )


# Avoid circular import — AttackSpec imported at use site only.
from .schema import AttackSpec  # noqa: E402
