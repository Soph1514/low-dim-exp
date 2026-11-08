import json

import numpy as np
import pytest

from low_dim_exp.metrics.classification import compute_metrics, mean_loss

# 100 slides: 80 not malignant (72 cleared), 20 malignant (15 found)
LABELS = np.array([0] * 80 + [1] * 20)
PREDS = np.array([0] * 72 + [1] * 8 + [0] * 5 + [1] * 15)


def test_binary_hand_computed():
    probs = np.eye(2)[PREDS]            # hard 0/1 probabilities that match PREDS
    m = compute_metrics(probs, LABELS, num_classes=2)
    assert m["n_slides"] == 100
    assert m["confusion_matrix"] == [[72, 8], [5, 15]]
    assert m["per_class_recall"] == pytest.approx([0.9, 0.75])
    assert m["specificity"] == pytest.approx(0.9)
    assert m["sensitivity"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(0.87)
    assert m["balanced_accuracy"] == pytest.approx(0.825)


def test_binary_perfect_ranking():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    labels = np.array([0, 0, 1, 1])
    m = compute_metrics(probs, labels, num_classes=2)
    assert m["auc"] == pytest.approx(1.0)
    assert m["average_precision"] == pytest.approx(1.0)
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]

@pytest.mark.filterwarnings("ignore::UserWarning")
def test_one_class_gives_no_auc():
    probs = np.array([[0.2, 0.8], [0.3, 0.7]])
    labels = np.array([1, 1])
    m = compute_metrics(probs, labels, num_classes=2)
    assert m["auc"] is None
    assert m["average_precision"] is None


def test_missing_class_in_multiclass():
    # class 2 never occurs: the matrix is still 3x3 and its recall is None
    probs = np.eye(3)[[0, 1]]
    labels = np.array([0, 1])
    m = compute_metrics(probs, labels, num_classes=3)
    assert np.array(m["confusion_matrix"]).shape == (3, 3)
    assert m["per_class_recall"][2] is None
    assert m["balanced_accuracy"] == pytest.approx(1.0)
    assert "sensitivity" not in m          # binary-only keys


def test_metrics_are_json_serialisable():
    probs = np.eye(2)[PREDS]
    json.dumps(compute_metrics(probs, LABELS, num_classes=2))


def test_mean_loss_matches_hand_value():
    probs = np.array([[0.9, 0.1], [0.3, 0.7], [0.6, 0.4]])
    labels = np.array([0, 1, 1])
    expected = -(np.log(0.9) + np.log(0.7) + np.log(0.4)) / 3
    assert mean_loss(probs, labels) == pytest.approx(expected)
