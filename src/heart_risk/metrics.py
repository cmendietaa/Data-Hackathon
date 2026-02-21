"""Metric helpers for consistent model evaluation."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Compute core metrics used for datathon scoring and reporting."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def find_best_threshold(y_true, y_prob, min_recall: float = 0.7) -> float:
    """
    Pick threshold maximizing F1 while respecting a minimum recall target.
    Falls back to best F1 if recall target cannot be met.
    """
    thresholds = np.linspace(0.1, 0.9, 81)
    best_t = 0.5
    best_f1 = -1.0

    viable = []
    for t in thresholds:
        y_pred = (np.asarray(y_prob) >= t).astype(int)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if recall >= min_recall:
            viable.append((f1, t))
        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    if viable:
        viable.sort(reverse=True)
        return float(viable[0][1])
    return float(best_t)
