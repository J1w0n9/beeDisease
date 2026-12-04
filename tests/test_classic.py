import numpy as np
import pandas as pd
from PIL import Image

from src.classic import FEATURE_NAMES, build_features, color_histogram, main, make_model, score


def test_color_histogram_shape_and_sums():
    # 히스토그램은 96개이고, 기준(R,G,B,H,S,V)마다 칸 비율의 합이 1이어야 한다
    h = color_histogram(Image.new("RGB", (10, 10), (255, 0, 0)))
    assert h.shape == (len(FEATURE_NAMES),) == (96,)
    assert np.allclose(h.reshape(6, 16).sum(axis=1), 1.0)
    assert h[15] == 1.0  # 빨강(R=255)은 R의 마지막 칸에 모두 들어간다


def test_build_features_uses_cache(fake_crops):
    cache = fake_crops / "features" / "hist_train.npz"
    X1, y1 = build_features(fake_crops / "splits" / "train.csv", fake_crops, cache)
    assert cache.exists() and X1.shape == (28, 96) and len(y1) == 28
    X2, _ = build_features(fake_crops / "splits" / "train.csv", fake_crops, cache)
    assert np.array_equal(X1, X2)


def test_most_frequent_baseline_has_zero_disease_recall():
    # 정상 클래스(0)만 찍는 기준선은 질병을 하나도 못 찾는다
    X = np.zeros((6, 96))
    y = np.array([0, 0, 0, 1, 2, 5])
    pred = make_model("baseline_most_frequent").fit(X, y).predict(X)
    assert set(pred) == {0}
    assert score(y, pred)["disease_recall"] == 0.0


def test_main_writes_scoreboard_without_test_csv(fake_crops):
    (fake_crops / "splits" / "test.csv").unlink()  # test.csv가 없어도 돌아가야 한다(열지 않는다는 뜻)
    assert main(["--models", "baseline_most_frequent", "hist_logreg"]) == 0
    board = pd.read_csv(fake_crops / "scoreboard.csv", encoding="utf-8-sig")
    assert board["model"].tolist() == ["baseline_most_frequent", "hist_logreg"]
    assert (fake_crops / "reports" / "classic_val_report.txt").exists()
