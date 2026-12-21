"""보고서에 넣을 필수 그림 5개를 만든다. 결과는 figures/ 폴더에 PNG로 저장된다.

1) fig1_class_counts.png      탐색 그래프 ①: 클래스별 crop 개수 (데이터가 얼마나 치우쳐 있나)
2) fig2_rule_features.png     탐색 그래프 ②: 클래스별 길쭉함·색 비율 분포 (train만)
3) fig3_scoreboard.png        순위표 막대그래프: scoreboard.csv의 val 결과
4) fig4_overfitting.png       과적합 그래프: 랜덤 포레스트 나무 깊이를 바꿀 때 train·val 점수
5) fig5_confusion_val.png     혼동 행렬: 최고 모델(CNN 224px)의 val 결과

이 파일은 crop_records.csv, train.csv, val.csv, scoreboard.csv만 연다. test.csv는 열지 않는다.
(최종 판정 뒤 test 혼동 행렬은 src.evaluate가 따로 만든다.)

실행: .venv\\Scripts\\python -m src.figures
먼저 src.classic, src.human_rule, 그리고 224px 학습(data\\size224)이 끝나 있어야 한다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from src.config import CLASSES, PROJECT_ROOT, get_paths

# 그림 색 (색약인 사람도 구별하기 쉬운 파랑·주황 조합)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"  # 크기(비율)는 한 가지 색의 진하기로만 나타낸다

MODEL_LABELS = {
    "mobilenet_v3_small": "CNN (MobileNetV3)",
    "hist_logreg": "색 히스토그램 + 로지스틱 회귀",
    "hist_random_forest": "색 히스토그램 + 랜덤 포레스트",
    "human_rule": "기준선: 사람 규칙",
    "baseline_most_frequent": "기준선: 가장 많은 클래스만",
}


def _style() -> None:
    """모든 그림에 같은 글꼴과 얇은 축·격자를 쓴다."""
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    })


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def is_disease(name: str) -> bool:
    return not name.endswith("_정상")


# ---------- 1) 탐색 그래프 ①: 클래스별 개수 ----------
def plot_class_counts(records: pd.DataFrame, path: Path) -> Path:
    counts = records["class_name"].value_counts().reindex(CLASSES, fill_value=0)
    order = counts.sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [ORANGE if is_disease(c) else BLUE for c in order]
    bars = ax.barh(order, counts[order], color=colors, height=0.6)
    for b, v in zip(bars, counts[order]):
        ax.text(b.get_width() + counts.max() * 0.01, b.get_y() + b.get_height() / 2, f"{v:,}",
                va="center", color=INK, fontsize=10)
    ax.set_xlabel("crop 개수 (벌·유충 한 마리 = 1개)")
    ax.set_title(f"클래스별 crop 개수 (전체 {counts.sum():,}개)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.15)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["질병", "정상"], loc="lower right", frameon=False)
    return _save(fig, path)


# ---------- 2) 탐색 그래프 ②: 규칙 특징 분포 ----------
def plot_rule_features(X: np.ndarray, y: np.ndarray, path: Path) -> Path:
    titles = ["길쭉함 (긴 변 ÷ 짧은 변)", "붉은 갈색 픽셀 비율", "갈색 픽셀 비율", "어두운 픽셀 비율"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for k, ax in enumerate(axes.flat):
        data = [X[y == i, k] for i in range(len(CLASSES))]
        bp = ax.boxplot(data, orientation="horizontal", showfliers=False, widths=0.55, patch_artist=True,
                        medianprops={"color": INK, "linewidth": 1.5})
        for patch, name in zip(bp["boxes"], CLASSES):
            patch.set_facecolor(ORANGE if is_disease(name) else BLUE)
            patch.set_alpha(0.85)
            patch.set_edgecolor("white")
        ax.set_yticks(range(1, len(CLASSES) + 1), CLASSES if k % 2 == 0 else [""] * len(CLASSES))
        ax.invert_yaxis()
        ax.set_title(titles[k], fontsize=11)
        ax.grid(axis="y", visible=False)
    fig.suptitle("클래스별 모양·색 특징 분포 (train, 상자 = 가운데 50%, 선 = 중앙값)", fontsize=13,
                 fontweight="bold", color=INK)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
               labels=["질병", "정상"], loc="upper right", frameon=False)
    return _save(fig, path)


# ---------- 3) 순위표 막대그래프 ----------
def scoreboard_table(board: pd.DataFrame) -> pd.DataFrame:
    """val 결과만 골라 모델 이름을 읽기 쉽게 바꾸고, 질병 재현율 평균 순으로 정렬한다."""
    val = board[board["stage"] == "val"].copy()

    def label(r):
        base = MODEL_LABELS.get(r["model"], r["model"])
        return f"{base} {r['input_size']}px" if r["model"] == "mobilenet_v3_small" else base

    val["label"] = val.apply(label, axis=1)
    val = val.drop_duplicates("label", keep="last")
    return val.sort_values("disease_recall", ascending=False).reset_index(drop=True)


def plot_scoreboard(table: pd.DataFrame, path: Path) -> Path:
    t = table.iloc[::-1]  # 1등이 맨 위에 오도록
    y = np.arange(len(t))
    h = 0.38
    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.barh(y + h / 2, t["disease_recall"], height=h - 0.03, color=BLUE, label="질병 재현율 평균 (1순위)")
    b2 = ax.barh(y - h / 2, t["accuracy"], height=h - 0.03, color=ORANGE, label="정확도")
    for b in list(b1) + list(b2):
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y, t["label"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("val 점수 (1에 가까울수록 좋음)")
    ax.set_title("모델 순위표 (val 세트, 질병 재현율 평균 순)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False)
    return _save(fig, path)


# ---------- 4) 과적합 그래프 ----------
def depth_sweep(X_tr, y_tr, X_va, y_va, depths, seed: int = 42) -> pd.DataFrame:
    """랜덤 포레스트의 나무 최대 깊이만 바꿔 가며 train·val 점수를 잰다."""
    from src.classic import score

    rows = []
    for d in depths:
        rf = RandomForestClassifier(n_estimators=100, max_depth=d, class_weight="balanced",
                                    n_jobs=-1, random_state=seed).fit(X_tr, y_tr)
        tr, va = score(y_tr, rf.predict(X_tr)), score(y_va, rf.predict(X_va))
        rows.append({"depth": "제한 없음" if d is None else str(d),
                     "train_disease_recall": tr["disease_recall"], "val_disease_recall": va["disease_recall"],
                     "train_accuracy": tr["accuracy"], "val_accuracy": va["accuracy"]})
        print(f"  깊이 {rows[-1]['depth']}: train {tr['disease_recall']:.3f} / val {va['disease_recall']:.3f}", flush=True)
    return pd.DataFrame(rows)


def plot_overfitting(sweep: pd.DataFrame, path: Path) -> Path:
    x = np.arange(len(sweep))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, metric, title in ((axes[0], "disease_recall", "질병 재현율 평균"), (axes[1], "accuracy", "정확도")):
        tr, va = sweep[f"train_{metric}"], sweep[f"val_{metric}"]
        ax.plot(x, tr, color=BLUE, linewidth=2, marker="o", markersize=7, label="train")
        ax.plot(x, va, color=ORANGE, linewidth=2, marker="o", markersize=7, label="val")
        best = int(va.idxmax())
        ax.annotate(f"val 최고 {va[best]:.3f}\n(깊이 {sweep['depth'][best]})", (best, va[best]),
                    xytext=(0, -38), textcoords="offset points", ha="center", fontsize=9, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2})
        ax.text(x[-1] + 0.15, tr.iloc[-1], "train", color=INK, va="center", fontsize=10)
        ax.text(x[-1] + 0.15, va.iloc[-1], "val", color=INK, va="center", fontsize=10)
        ax.set_xticks(x, sweep["depth"])
        ax.set_xlim(-0.4, len(x) - 0.2)
        ax.set_xlabel("나무 최대 깊이 (클수록 복잡한 모델)")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("점수")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle("과적합 확인: 색 히스토그램 + 랜덤 포레스트, 나무 깊이만 바꿈", fontsize=13,
                 fontweight="bold", color=INK)
    return _save(fig, path)


# ---------- 5) 혼동 행렬 ----------
def plot_confusion(y_true, y_pred, path: Path, title: str) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(row_pct, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if row_pct[i, j] > 0.55 else INK
            ax.text(j, i, f"{row_pct[i, j]:.0%}\n({cm[i, j]:,})", ha="center", va="center", fontsize=8.5, color=color)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("모델의 예측")
    ax.set_ylabel("실제 정답")
    ax.grid(False)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("정답 클래스 중 비율 (대각선 = 재현율)")
    return _save(fig, path)


def predict_val_cnn(data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """224px CNN으로 val 세트를 예측한다. 한 번 예측한 결과는 저장해 두고 다시 쓴다."""
    import torch
    from torch.utils.data import DataLoader

    from src.dataset import BeeCropDataset, build_transforms
    from src.train import load_trained_model

    paths = get_paths(data_root)
    cache = paths.reports / "val_predictions.npz"
    if cache.exists():
        c = np.load(cache)
        return c["y_true"], c["y_pred"]
    model, size = load_trained_model(paths.models / "best.pt")
    ds = BeeCropDataset(paths.splits / "val.csv", paths.root, transform=build_transforms(False, size))
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=128, num_workers=0):
            y_pred += model(x).argmax(1).tolist()
            y_true += y.tolist()
    np.savez(cache, y_true=np.array(y_true), y_pred=np.array(y_pred))
    return np.array(y_true), np.array(y_pred)


def main(argv: list[str] | None = None) -> int:
    from src.classic import build_features
    from src.human_rule import build_rule_features

    ap = argparse.ArgumentParser(description="보고서 필수 그림 5개를 만든다")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "figures")
    ap.add_argument("--cnn-root", type=Path, default=None, help="혼동 행렬에 쓸 CNN 데이터 폴더 (기본: data\\size224)")
    args = ap.parse_args(argv)
    _style()
    paths = get_paths()
    cnn_root = args.cnn_root or paths.root / "size224"
    args.out.mkdir(parents=True, exist_ok=True)
    feat = paths.root / "features"

    print("1) 클래스별 개수")
    plot_class_counts(pd.read_csv(paths.splits / "crop_records.csv", encoding="utf-8"), args.out / "fig1_class_counts.png")

    print("2) 규칙 특징 분포 (train)")
    Xr, yr = build_rule_features(paths.splits / "train.csv", paths.root, feat / "rule_train.npz")
    plot_rule_features(Xr, yr, args.out / "fig2_rule_features.png")

    print("3) 순위표")
    table = scoreboard_table(pd.read_csv(paths.root / "scoreboard.csv", encoding="utf-8-sig"))
    table[["label", "disease_recall", "accuracy", "macro_f1"]].to_csv(args.out / "scoreboard_val.csv", index=False,
                                                                     encoding="utf-8-sig")
    plot_scoreboard(table, args.out / "fig3_scoreboard.png")

    print("4) 과적합 (랜덤 포레스트 깊이 바꾸기)")
    X_tr, y_tr = build_features(paths.splits / "train.csv", paths.root, feat / "hist_train.npz")
    X_va, y_va = build_features(paths.splits / "val.csv", paths.root, feat / "hist_val.npz")
    sweep = depth_sweep(X_tr, y_tr, X_va, y_va, [2, 4, 6, 8, 10, 14, 18, None])
    sweep.to_csv(args.out / "overfitting_rf_depth.csv", index=False, encoding="utf-8-sig")
    plot_overfitting(sweep, args.out / "fig4_overfitting.png")

    print("5) 혼동 행렬 (CNN 224px, val)")
    y_true, y_pred = predict_val_cnn(cnn_root)
    plot_confusion(y_true, y_pred, args.out / "fig5_confusion_val.png",
                   "혼동 행렬: CNN 224px (val 세트)")
    print(f"[완료] 그림 5개: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
