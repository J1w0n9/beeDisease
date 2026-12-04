import numpy as np
from PIL import Image, ImageOps

from src.config import CLASS_TO_IDX as C
from src.human_rule import FEATURES, HumanRuleClassifier, rule_features


def test_rule_features_ignores_black_padding():
    # 가로 40 × 세로 10 짜리 회색 사진을 정사각형으로 검게 채우면, 길쭉함은 4여야 한다
    img = ImageOps.pad(Image.new("RGB", (40, 10), (128, 128, 128)), (40, 40), color=(0, 0, 0))
    f = rule_features(img)
    assert abs(f[FEATURES.index("elongation")] - 4.0) < 1e-6
    assert f[FEATURES.index("dark")] == 0.0  # 여백은 '어두운 부분'으로 세지 않는다


def test_rule_features_detects_red_brown():
    f = rule_features(Image.new("RGB", (20, 20), (150, 30, 20)))  # 붉은 갈색
    assert f[FEATURES.index("red_brown")] == 1.0


def test_thresholds_are_midpoints_and_rules_apply():
    # 특징: [길쭉함, 붉은갈색, 갈색, 어두움]
    X = np.array([
        [1.0, 0.0, 0.0, 0.0],   # 유충_정상
        [1.0, 0.4, 0.0, 0.0],   # 유충_응애
        [1.0, 0.0, 0.0, 0.6],   # 유충_석고병
        [1.0, 0.0, 0.5, 0.0],   # 유충_부저병
        [3.0, 0.0, 0.0, 0.0],   # 성충_정상
        [3.0, 0.4, 0.0, 0.0],   # 성충_응애
        [3.0, 0.0, 0.0, 0.0],   # 성충_날개불구
    ])
    y = np.array([C["유충_정상"], C["유충_응애"], C["유충_석고병"], C["유충_부저병"],
                  C["성충_정상"], C["성충_응애"], C["성충_날개불구바이러스감염증"]])
    clf = HumanRuleClassifier().fit(X, y)
    feat, cut, above = clf.thresholds_["성충/유충"]
    assert feat == "elongation" and above and abs(cut - 2.0) < 1e-9  # 성충 평균 3, 유충 평균 1의 중간
    pred = clf.predict(X)
    assert pred[:6].tolist() == y[:6].tolist()
    assert pred[6] == C["성충_정상"]  # 날개불구는 규칙에 없으므로 정상으로 나온다
