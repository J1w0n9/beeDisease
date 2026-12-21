import numpy as np
import pandas as pd

from src.config import CLASSES
from src.figures import (_style, plot_class_counts, plot_confusion, plot_overfitting, plot_rule_features,
                         plot_scoreboard, scoreboard_table)


def test_scoreboard_table_sorts_by_disease_recall_and_keeps_val_only():
    board = pd.DataFrame([
        {"stage": "val", "model": "hist_logreg", "input_size": "hist96", "accuracy": 0.7, "macro_f1": 0.6, "disease_recall": 0.5},
        {"stage": "val", "model": "mobilenet_v3_small", "input_size": "224", "accuracy": 0.9, "macro_f1": 0.8, "disease_recall": 0.9},
        {"stage": "test", "model": "mobilenet_v3_small", "input_size": "224", "accuracy": 0.1, "macro_f1": 0.1, "disease_recall": 0.1},
    ])
    t = scoreboard_table(board)
    assert t["label"].tolist() == ["CNN (MobileNetV3) 224px", "색 히스토그램 + 로지스틱 회귀"]


def test_all_plots_write_png(tmp_path):
    _style()
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(len(CLASSES)), 5)
    records = pd.DataFrame({"class_name": [CLASSES[i] for i in y]})
    sweep = pd.DataFrame({"depth": ["2", "제한 없음"], "train_disease_recall": [0.5, 1.0], "val_disease_recall": [0.5, 0.7],
                          "train_accuracy": [0.6, 1.0], "val_accuracy": [0.6, 0.8]})
    table = pd.DataFrame({"label": ["a", "b"], "disease_recall": [0.9, 0.2], "accuracy": [0.8, 0.4]})
    outs = [
        plot_class_counts(records, tmp_path / "1.png"),
        plot_rule_features(rng.random((len(y), 4)), y, tmp_path / "2.png"),
        plot_scoreboard(table, tmp_path / "3.png"),
        plot_overfitting(sweep, tmp_path / "4.png"),
        plot_confusion(y, y, tmp_path / "5.png", "t"),
    ]
    for p in outs:
        assert p.exists() and p.stat().st_size > 1000
