"""사람 규칙 기준선: 사람이 눈으로 정한 if-then 규칙을 그대로 코드로 옮긴 것.

규칙 (위에서부터 차례로 확인한다)
  1) 길쭉함(긴 변 ÷ 짧은 변)이 기준보다 크면 성충, 아니면 유충
  2) 유충이면
     - 붉은 갈색 비율이 기준을 넘으면 → 유충_응애
     - 갈색 비율이 기준을 넘으면     → 유충_부저병
     - 어두운 비율이 기준을 넘으면   → 유충_석고병
     - 아니면                       → 유충_정상
  3) 성충이면
     - 붉은 갈색 비율이 기준을 넘으면 → 성충_응애
     - 아니면                       → 성충_정상
  (성충_날개불구바이러스감염증은 색으로 잡기 어려워 규칙에 넣지 않았다)

기준값 정하는 법: 규칙 단계마다 "그 클래스의 train 평균"과 "그 단계에 남은 다른 클래스들의
train 평균"의 한가운데(중간값)로 정한다. 그래서 fit()은 train에서만 부른다.
목표 클래스의 평균이 더 작으면 '넘으면' 대신 '밑돌면'으로 방향을 뒤집는다.

실행: .venv\\Scripts\\python -m src.human_rule
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from src.config import CLASS_TO_IDX, CLASSES, get_paths
from src.train import append_scoreboard

FEATURES = ["elongation", "red_brown", "brown", "dark"]
PAD_LEVEL = 16  # 이 값보다 어두운 줄이 가장자리에 이어지면 crop 때 붙인 검은 여백으로 본다

C = CLASS_TO_IDX
LARVA = [C["유충_정상"], C["유충_응애"], C["유충_석고병"], C["유충_부저병"]]
ADULT = [C["성충_정상"], C["성충_응애"], C["성충_날개불구바이러스감염증"]]


def _edge_run(dark_lines: np.ndarray) -> int:
    """앞에서부터 어두운 줄이 몇 개 이어지는지 센다."""
    n = 0
    for d in dark_lines:
        if not d:
            break
        n += 1
    return n


def rule_features(img: Image.Image) -> np.ndarray:
    """사진 한 장에서 규칙에 쓰는 숫자 4개를 잰다. 검은 여백 부분은 빼고 잰다."""
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    row_dark = rgb.max(axis=(1, 2)) < PAD_LEVEL
    col_dark = rgb.max(axis=(0, 2)) < PAD_LEVEL
    top, bottom = _edge_run(row_dark), _edge_run(row_dark[::-1])
    left, right = _edge_run(col_dark), _edge_run(col_dark[::-1])
    if top + bottom >= h or left + right >= w:  # 전부 까만 사진
        return np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    content = slice(top, h - bottom), slice(left, w - right)
    ch, cw = h - top - bottom, w - left - right
    elongation = max(ch, cw) / min(ch, cw)

    hsv = np.asarray(img.convert("RGB").convert("HSV"))[content].astype(int)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]  # PIL의 H는 0~255 (빨강≈0·255, 주황≈20, 노랑≈42)
    red_brown = ((H <= 12) | (H >= 240)) & (S >= 90) & (V >= 40) & (V <= 200)  # 붉은 갈색
    brown = (H > 12) & (H <= 32) & (S >= 70) & (V >= 50) & (V <= 210)        # 갈색·주황 갈색
    dark = V < 70                                                            # 어두운 부분
    n = H.size
    return np.array([elongation, red_brown.sum() / n, brown.sum() / n, dark.sum() / n], dtype=np.float32)


def build_rule_features(csv_path: Path, data_root: Path, cache_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """CSV에 적힌 crop마다 rule_features를 잰다. 결과는 cache_path에 저장해 다시 쓴다."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    paths = df["crop_path"].astype(str).tolist()
    y = df["class_name"].map(CLASS_TO_IDX).to_numpy()
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["paths"].tolist() == paths:
            return cached["X"], y
    X = np.empty((len(paths), len(FEATURES)), dtype=np.float32)
    for i, rel in enumerate(paths):
        with Image.open(data_root / rel) as im:
            X[i] = rule_features(im)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, X=X, paths=np.array(paths))
    return X, y


def _midpoint(values: np.ndarray, is_target: np.ndarray) -> tuple[float, bool]:
    """목표 클래스 평균과 나머지 평균의 중간값, 그리고 '넘으면'(True)/'밑돌면'(False) 방향."""
    t, rest = float(values[is_target].mean()), float(values[~is_target].mean())
    return (t + rest) / 2, t >= rest


class HumanRuleClassifier(BaseEstimator, ClassifierMixin):
    """위 규칙을 sklearn 모델처럼 쓸 수 있게 만든 것. fit()에서 train으로 기준값만 정한다."""

    # (단계 이름, 쓰는 특징, 목표 클래스, 그 단계에서 비교하는 클래스들)
    STEPS = [
        ("성충/유충", "elongation", ADULT, LARVA + ADULT),
        ("유충_응애", "red_brown", [C["유충_응애"]], LARVA),
        ("유충_부저병", "brown", [C["유충_부저병"]], [C["유충_정상"], C["유충_석고병"], C["유충_부저병"]]),
        ("유충_석고병", "dark", [C["유충_석고병"]], [C["유충_정상"], C["유충_석고병"]]),
        ("성충_응애", "red_brown", [C["성충_응애"]], [C["성충_정상"], C["성충_응애"]]),
    ]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.arange(len(CLASSES))
        self.thresholds_ = {}
        for name, feat, target, pool in self.STEPS:
            in_pool = np.isin(y, pool)
            col = X[in_pool, FEATURES.index(feat)]
            self.thresholds_[name] = (feat, *_midpoint(col, np.isin(y[in_pool], target)))
        return self

    def _hit(self, row, name) -> bool:
        feat, cut, above = self.thresholds_[name]
        v = row[FEATURES.index(feat)]
        return v > cut if above else v < cut

    def predict(self, X):
        out = []
        for row in np.asarray(X):
            if self._hit(row, "성충/유충"):
                out.append(C["성충_응애"] if self._hit(row, "성충_응애") else C["성충_정상"])
            elif self._hit(row, "유충_응애"):
                out.append(C["유충_응애"])
            elif self._hit(row, "유충_부저병"):
                out.append(C["유충_부저병"])
            elif self._hit(row, "유충_석고병"):
                out.append(C["유충_석고병"])
            else:
                out.append(C["유충_정상"])
        return np.array(out)

    def describe(self) -> str:
        lines = []
        for name, (feat, cut, above) in self.thresholds_.items():
            lines.append(f"{name}: {feat} {'>' if above else '<'} {cut:.4f}")
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from src.classic import score  # 같은 채점 함수를 쓴다

    ap = argparse.ArgumentParser(description="사람 규칙 기준선: train에서 기준값을 정하고 val로 채점한다")
    ap.add_argument("--thresholds-only", action="store_true", help="기준값만 보여 주고 val 채점은 하지 않는다")
    args = ap.parse_args(argv)
    paths = get_paths()
    feat_dir = paths.root / "features"
    print("규칙 특징 재는 중 (처음 한 번만 오래 걸림)...", flush=True)
    X_tr, y_tr = build_rule_features(paths.splits / "train.csv", paths.root, feat_dir / "rule_train.npz")
    model = Pipeline([("rule", HumanRuleClassifier())]).fit(X_tr, y_tr)  # 기준값은 train에서만
    rule = model.named_steps["rule"]
    print("[train에서 정한 기준값]\n" + rule.describe(), flush=True)
    if args.thresholds_only:
        return 0

    X_va, y_va = build_rule_features(paths.splits / "val.csv", paths.root, feat_dir / "rule_val.npz")
    tr, va = score(y_tr, model.predict(X_tr)), score(y_va, pred := model.predict(X_va))
    print(f"human_rule: val 질병 재현율 평균 {va['disease_recall']:.4f} 정확도 {va['accuracy']:.4f} "
          f"macro F1 {va['macro_f1']:.4f} | train 정확도 {tr['accuracy']:.4f}")
    append_scoreboard(paths.root / "scoreboard.csv", {
        "stage": "val", "model": "human_rule", "input_size": "rule4",
        "accuracy": f"{va['accuracy']:.4f}", "macro_f1": f"{va['macro_f1']:.4f}",
        "disease_recall": f"{va['disease_recall']:.4f}",
        "note": "사람 규칙(길쭉함·붉은갈색·갈색·어두움), 기준값=train 클래스 평균의 중간값",
    })
    paths.reports.mkdir(parents=True, exist_ok=True)
    (paths.reports / "human_rule_val_report.txt").write_text(
        "[기준값]\n" + rule.describe() + "\n\n" + classification_report(
            y_va, pred, labels=list(range(len(CLASSES))), target_names=CLASSES, digits=3, zero_division=0),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
