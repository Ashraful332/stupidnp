"""Small, dependency-free classification metrics.

All functions take the true labels plus either hard 0/1 predictions or
probabilities.  Labels may have shape ``(n,)`` or ``(n, 1)``; both are accepted
and flattened internally.
"""

from __future__ import annotations

import numpy as np


def _flatten_binary(values: np.ndarray) -> np.ndarray:
    """Convert labels/predictions to a clean 1-D integer array."""
    return np.asarray(values).reshape(-1).astype(np.int32)


def accuracy_score(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Return the fraction of rows classified correctly.

    Accuracy is intuitive but can be misleading when classes are imbalanced:
    always predicting the majority class can look good while missing every
    positive case.  That is why we also report precision and recall.
    """
    y_true = _flatten_binary(y_true)
    predictions = (_flatten_binary(y_probabilities >= threshold)).astype(np.int32)
    return float(np.mean(predictions == y_true))


def binary_classification_report(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int | dict[str, int]]:
    """Compute accuracy, precision, recall, F1, and the confusion matrix.

    Definitions with class 1 = "default":

    * True positive (TP): predicted default, actually defaulted.
    * False positive (FP): predicted default, actually repaid.
    * False negative (FN): predicted repaid, actually defaulted.
    * True negative (TN): predicted repaid, actually repaid.

    ``precision = TP / (TP + FP)`` -- of the flagged applicants, how many were
    truly risky?

    ``recall = TP / (TP + FN)`` -- of all risky applicants, how many did we
    catch?

    ``F1 = 2 * precision * recall / (precision + recall)`` -- harmonic mean,
    useful when we want a single balanced number.

    Args:
        y_true: True 0/1 labels.
        y_probabilities: Predicted probabilities for class 1.
        threshold: Probability cutoff for predicting class 1.

    Returns:
        A dictionary with ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``threshold``, and a nested ``confusion_matrix`` dictionary.
    """
    y_true = _flatten_binary(y_true)
    y_pred = (_flatten_binary(y_probabilities >= threshold)).astype(np.int32)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    # Guard against zero denominators.  A model that never predicts class 1
    # has precision 0 by convention.
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
