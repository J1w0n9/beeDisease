import numpy as np

from src.config import CLASSES
from src.evaluate import compute_metrics
from src.final_check import labels_from_cm, recheck


def test_recheck_matches_sklearn_metrics():
    rng = np.random.default_rng(0)
    y_true = np.repeat(np.arange(len(CLASSES)), 10)
    y_pred = np.where(rng.random(len(y_true)) < 0.7, y_true, rng.integers(0, len(CLASSES), len(y_true)))
    m = compute_metrics(y_true.tolist(), y_pred.tolist())
    cm = np.array(m["confusion_matrix"])
    df = recheck(cm, m, len(y_true))
    assert df["일치"].all()


def test_labels_from_cm_roundtrip():
    cm = np.array([[2, 1], [0, 3]])
    t, p = labels_from_cm(cm)
    assert len(t) == 6 and ((t == 0) & (p == 1)).sum() == 1 and ((t == 1) & (p == 1)).sum() == 3
