import numpy as np
import torch

from src.config import CLASSES
from src.figures import _style
from src.interpret import GradCAM, feature_label, plot_rf_importance, plot_threshold, threshold_table
from src.train import build_model


def test_threshold_table_trades_recall_for_precision():
    is_pos = np.array([True, True, False, False])
    score = np.array([0.9, 0.4, 0.6, 0.1])
    t = threshold_table(is_pos, score, [0.3, 0.7])
    low, high = t.iloc[0], t.iloc[1]
    assert low["recall"] == 1.0 and abs(low["precision"] - 2 / 3) < 1e-9   # 낮은 임계값: 다 찾지만 헛경보 1개
    assert high["recall"] == 0.5 and high["precision"] == 1.0              # 높은 임계값: 헛경보 없지만 1개 놓침


def test_gradcam_map_is_normalized():
    model = build_model(pretrained=False)
    cam, c = GradCAM(model, model.features[-1])(torch.rand(1, 3, 64, 64))
    assert cam.ndim == 2 and cam.max() <= 1.0 + 1e-6 and cam.min() >= 0
    assert 0 <= c < len(CLASSES)


def test_feature_label_and_plots(tmp_path):
    assert feature_label("V_0") == "밝기 0~15"
    assert feature_label("H_15") == "색상 240~255"
    _style()
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(len(CLASSES)), 4)
    probs = rng.dirichlet(np.ones(len(CLASSES)), size=len(y))
    p, _, _ = plot_threshold(y, probs, tmp_path / "t.png")
    assert p.exists()
    names = [f"V_{i}" for i in range(16)]
    assert plot_rf_importance(rng.random(16), names, tmp_path / "i.png", top=5).exists()
