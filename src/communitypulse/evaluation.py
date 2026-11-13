"""Shared evaluation for the churn models. The positive class is is_inactive = True.

Use the same functions for every model so Parts 2 and 3 report comparable numbers:
choose the threshold on validation with best_f1_threshold, then pass it to evaluate.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, scores) -> float:
    """The score threshold with the highest F1 on these rows."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # The last precision and recall pair has no threshold.
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, scores, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=bool)
    predicted = np.asarray(scores) >= threshold
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "f1": float(f1_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted)),
        "threshold": float(threshold),
        "rows": int(len(y_true)),
        "inactive_rate": float(y_true.mean()),
    }


def bootstrap_pr_auc_difference(y_true, scores_a, scores_b, groups, repeats=200, seed=0):
    """95% interval for PR-AUC(a) - PR-AUC(b), resampling whole groups such as contributors.

    The same person appears at several snapshots, so resampling rows would understate the spread.
    """
    y_true, scores_a, scores_b = map(np.asarray, (y_true, scores_a, scores_b))
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    order = np.argsort(codes, kind="stable")
    boundaries = np.flatnonzero(np.diff(codes[order])) + 1
    members = np.split(order, boundaries)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(members), len(members))
        rows = np.concatenate([members[i] for i in chosen])
        differences.append(
            average_precision_score(y_true[rows], scores_a[rows])
            - average_precision_score(y_true[rows], scores_b[rows])
        )
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)
