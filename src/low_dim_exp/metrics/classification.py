"""Classification metrics for one set of predictions."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    recall_score,
    roc_auc_score,
)


def auc_score(probs, labels):
    # for 2 class classification
    if probs.shape[1] == 2:
        return roc_auc_score(labels, probs[:, 1])     # P(malignant)
    # for 4, 9 classification
    return roc_auc_score(labels, probs, multi_class="ovr")


def mean_loss(probs, labels) -> float:
    """Mean cross-entropy from class probabilities (same as CrossEntropyLoss)."""
    probs = probs / probs.sum(axis=1, keepdims=True)  #ensure each row sums up to 1
    return float(log_loss(labels, probs, labels=list(range(probs.shape[1]))))


def safe_auc(probs, labels):
    """AUC, or None when it isn't defined (e.g. only one class in the split)."""
    try:
        value = float(auc_score(probs, labels))
    except ValueError:                  # some versions raise ...
        return None
    return None if np.isnan(value) else value   # ... others warn and return nan


def compute_metrics(probs, labels, num_classes: int) -> dict:
    """All headline metrics as plain Python values, ready for metrics.json."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    classes = list(range(num_classes))
    preds = probs.argmax(axis=1)

    cm = confusion_matrix(labels, preds, labels=classes)
    recall = recall_score(labels, preds, labels=classes, average=None, zero_division=np.nan)
    recall = [None if np.isnan(r) else float(r) for r in recall]

    metrics = {
        "n_slides": int(len(labels)),
        "auc": safe_auc(probs, labels),
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "per_class_recall": recall,
        "confusion_matrix": cm.tolist(),
    }
    if num_classes == 2:
        metrics["specificity"], metrics["sensitivity"] = recall
        both_classes = len(set(labels.tolist())) == 2
        metrics["average_precision"] = (
            float(average_precision_score(labels, probs[:, 1])) if both_classes else None
        )
    return metrics
