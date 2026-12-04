"""딥러닝이 아닌 '고전' 모델로 같은 문제를 풀어 보고 CNN과 비교한다.

사진을 숫자 96개(색 히스토그램)로 바꾼 뒤 아래 모델로 분류한다.
- baseline_most_frequent: 기준선. train에서 가장 많은 클래스 하나만 계속 찍는다.
- hist_logreg: 로지스틱 회귀. 색 분포에 가중치를 곱해 더하는 단순한 모델.
- hist_random_forest: 랜덤 포레스트. 질문(예: "빨간색 비율이 0.2보다 큰가?")을 이어 붙인 나무 여러 그루가 투표한다.

색 히스토그램이란? 사진의 픽셀 색을 R·G·B와 H(색상)·S(채도)·V(밝기) 6가지 기준으로
각각 16칸에 나눠 담고, 칸마다 픽셀 비율을 센 것이다(6 × 16 = 96개).
모양이나 위치 정보는 없고 "어떤 색이 얼마나 있는지"만 담긴다.

전처리(표준화 등)는 sklearn Pipeline으로 묶어 train에서만 기준값을 구한다.
이 파일은 train.csv, val.csv만 연다. test.csv는 최종 판정 전까지 열지 않는다.

실행: .venv\\Scripts\\python -m src.classic
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLASS_TO_IDX, CLASSES, get_paths
from src.train import SEED, append_scoreboard, disease_recall_mean

BINS = 16  # 기준 하나당 칸 수
FEATURE_NAMES = [f"{ch}_{b}" for ch in ("R", "G", "B", "H", "S", "V") for b in range(BINS)]
MODEL_NAMES = ("baseline_most_frequent", "hist_logreg", "hist_random_forest")


def color_histogram(img: Image.Image, bins: int = BINS) -> np.ndarray:
    """사진 한 장을 색 히스토그램(6 × bins 개의 비율)으로 바꾼다. 각 기준의 칸 합은 1이다."""
    rgb = np.asarray(img.convert("RGB"))
    hsv = np.asarray(img.convert("RGB").convert("HSV"))
    feats = []
    for arr in (rgb, hsv):
        for c in range(3):
            counts, _ = np.histogram(arr[..., c], bins=bins, range=(0, 256))
            feats.append(counts / max(counts.sum(), 1))
    return np.concatenate(feats).astype(np.float32)


def build_features(csv_path: Path, data_root: Path, cache_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """CSV에 적힌 crop들을 모두 히스토그램으로 바꾼다. 한 번 만든 결과는 cache_path에 저장해 다시 쓴다."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    paths = df["crop_path"].astype(str).tolist()
    y = df["class_name"].map(CLASS_TO_IDX).to_numpy()
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["paths"].tolist() == paths:  # 목록이 그대로일 때만 저장본을 쓴다
            return cached["X"], y
    X = np.empty((len(paths), len(FEATURE_NAMES)), dtype=np.float32)
    for i, rel in enumerate(paths):
        with Image.open(data_root / rel) as im:
            X[i] = color_histogram(im)
        if (i + 1) % 10000 == 0:
            print(f"  {csv_path.stem}: {i + 1}/{len(paths)}장", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, X=X, paths=np.array(paths))
    return X, y


def make_model(name: str) -> Pipeline:
    """이름에 맞는 모델을 Pipeline으로 만든다. 표준화 기준값은 fit(train) 때만 정해진다."""
    if name == "baseline_most_frequent":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
    if name == "hist_logreg":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))])
    if name == "hist_random_forest":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                                        n_jobs=-1, random_state=SEED))])
    raise ValueError(f"모르는 모델 이름: {name}")


def score(y_true, y_pred) -> dict:
    """질병 재현율 평균, 정확도, macro F1을 한 번에 구한다."""
    y_true, y_pred = list(map(int, y_true)), list(map(int, y_pred))
    return {
        "disease_recall": disease_recall_mean(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": float(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)),
    }


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="색 히스토그램 + 고전 모델로 분류해 scoreboard에 기록한다")
    ap.add_argument("--models", nargs="*", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    args = ap.parse_args(argv)

    for s in ("train", "val"):
        if not (paths.splits / f"{s}.csv").exists():
            print(f"[오류] {paths.splits / f'{s}.csv'} 이(가) 없습니다. 먼저 src.split을 실행하세요.", file=sys.stderr)
            return 1
    paths.reports.mkdir(parents=True, exist_ok=True)
    feat_dir = paths.root / "features"
    print("색 히스토그램 만드는 중 (처음 한 번만 오래 걸림)...", flush=True)
    X_tr, y_tr = build_features(paths.splits / "train.csv", paths.root, feat_dir / "hist_train.npz")
    X_va, y_va = build_features(paths.splits / "val.csv", paths.root, feat_dir / "hist_val.npz")
    print(f"train {len(y_tr)}개, val {len(y_va)}개, 특징 {X_tr.shape[1]}개")

    report_lines = []
    for name in args.models:
        t0 = time.time()
        model = make_model(name).fit(X_tr, y_tr)  # 기준값·규칙은 train에서만 배운다
        tr, va = score(y_tr, model.predict(X_tr)), score(y_va, pred := model.predict(X_va))
        sec = time.time() - t0
        print(f"{name}: val 질병 재현율 평균 {va['disease_recall']:.4f} 정확도 {va['accuracy']:.4f} "
              f"macro F1 {va['macro_f1']:.4f} | train 정확도 {tr['accuracy']:.4f} | {sec:.0f}초", flush=True)
        append_scoreboard(paths.root / "scoreboard.csv", {
            "stage": "val", "model": name, "input_size": "hist96",
            "accuracy": f"{va['accuracy']:.4f}", "macro_f1": f"{va['macro_f1']:.4f}",
            "disease_recall": f"{va['disease_recall']:.4f}",
            "note": f"색 히스토그램 96개, train 정확도 {tr['accuracy']:.4f}, train 질병 재현율 {tr['disease_recall']:.4f}",
        })
        report_lines.append(f"== {name} (val) ==\n" + classification_report(
            y_va, pred, labels=list(range(len(CLASSES))), target_names=CLASSES, digits=3, zero_division=0))
    out = paths.reports / "classic_val_report.txt"
    out.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"[완료] 클래스별 결과: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
