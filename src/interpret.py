"""4차시: 지표·임계값·해석 그림을 만든다. 결과는 figures/ 폴더에 저장된다.

6) fig6_threshold.png       임계값을 옮기면 정밀도·재현율이 어떻게 바뀌나 (CNN 224px, val)
7) fig7_gradcam.png         Grad-CAM: CNN이 사진의 어디를 보고 판단했나 (val 사진)
8) fig8_rf_importance.png   랜덤 포레스트 특성 중요도: 색 히스토그램 중 어느 칸을 많이 썼나

임계값이란? 모델은 클래스마다 확률을 낸다. "질병 확률이 t 이상이면 질병"이라고 정할 때 t가 임계값이다.
t를 낮추면 질병을 덜 놓치지만(재현율↑) 정상도 질병이라고 더 자주 말한다(정밀도↓).

Grad-CAM이란? CNN의 마지막 특징 지도에서, 예측한 클래스 점수를 가장 많이 올린 위치를
빨갛게 칠해 "여기를 보고 판단했다"를 보여 주는 방법이다(새 라이브러리 없이 PyTorch로 직접 구현).

이 파일은 train.csv, val.csv만 연다. test.csv는 열지 않는다.
실행: .venv\\Scripts\\python -m src.interpret
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import CLASS_TO_IDX, CLASSES, PROJECT_ROOT, get_paths
from src.figures import BLUE, INK, INK2, ORANGE, _save, _style, plt

DISEASE_IDX = [i for i, n in enumerate(CLASSES) if not n.endswith("_정상")]
MITE = CLASS_TO_IDX["성충_응애"]
CH_KO = {"R": "빨강", "G": "초록", "B": "파랑", "H": "색상", "S": "채도", "V": "밝기"}


# ---------- 확률 구하기 ----------
def predict_val_probs(data_root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """CNN으로 val 세트의 클래스별 확률을 구한다. 한 번 구한 결과는 저장해 두고 다시 쓴다."""
    from torch.utils.data import DataLoader

    from src.dataset import BeeCropDataset, build_transforms
    from src.train import load_trained_model

    paths = get_paths(data_root)
    cache = paths.reports / "val_probs.npz"
    df = pd.read_csv(paths.splits / "val.csv", encoding="utf-8")
    if cache.exists():
        c = np.load(cache)
        return c["y_true"], c["probs"], df["crop_path"].astype(str).tolist()
    model, size = load_trained_model(paths.models / "best.pt")
    ds = BeeCropDataset(paths.splits / "val.csv", paths.root, transform=build_transforms(False, size))
    ys, probs = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=128, num_workers=0):
            probs.append(torch.softmax(model(x), 1).numpy())
            ys += y.tolist()
    y_true, probs = np.array(ys), np.concatenate(probs)
    np.savez(cache, y_true=y_true, probs=probs)
    return y_true, probs, df["crop_path"].astype(str).tolist()


# ---------- 6) 임계값 ----------
def threshold_table(is_pos: np.ndarray, score: np.ndarray, thresholds) -> pd.DataFrame:
    """임계값마다 '양성(질병 등)' 판정의 정밀도·재현율을 구한다."""
    rows = []
    for t in thresholds:
        pred = score >= t
        tp = int((pred & is_pos).sum())
        fp = int((pred & ~is_pos).sum())
        fn = int((~pred & is_pos).sum())
        rows.append({"threshold": round(float(t), 2), "precision": tp / (tp + fp) if tp + fp else 1.0,
                     "recall": tp / (tp + fn) if tp + fn else 0.0, "false_alarms": fp, "missed": fn})
    return pd.DataFrame(rows)


def _argmax_point(is_pos, pred_pos) -> tuple[float, float]:
    tp = int((pred_pos & is_pos).sum())
    p = tp / max(int(pred_pos.sum()), 1)
    r = tp / max(int(is_pos.sum()), 1)
    return p, r


def plot_threshold(y_true: np.ndarray, probs: np.ndarray, path: Path) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    ts = np.round(np.arange(0.05, 0.96, 0.05), 2)
    argmax = probs.argmax(1)
    # (가) 질병 전체: 질병 5개 확률의 합
    is_dis = np.isin(y_true, DISEASE_IDX)
    t_dis = threshold_table(is_dis, probs[:, DISEASE_IDX].sum(1), ts)
    p_dis = _argmax_point(is_dis, np.isin(argmax, DISEASE_IDX))
    # (나) 성충_응애 하나: 성충_응애 확률
    is_mite = y_true == MITE
    t_mite = threshold_table(is_mite, probs[:, MITE], ts)
    p_mite = _argmax_point(is_mite, argmax == MITE)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, t, pt, title in ((axes[0], t_dis, p_dis, "(가) 질병인가? (질병 5개 확률의 합)"),
                             (axes[1], t_mite, p_mite, "(나) 성충_응애인가? (성충_응애 확률)")):
        ax.plot(t["threshold"], t["recall"], color=BLUE, linewidth=2, marker="o", markersize=5, label="재현율 (놓치지 않음)")
        ax.plot(t["threshold"], t["precision"], color=ORANGE, linewidth=2, marker="o", markersize=5, label="정밀도 (헛경보 적음)")
        ax.text(0.96, t["recall"].iloc[-1], " 재현율", color=INK, va="center", fontsize=9)
        ax.text(0.96, t["precision"].iloc[-1], " 정밀도", color=INK, va="center", fontsize=9)
        ax.annotate(f"지금 방식(가장 높은 확률 클래스)\n정밀도 {pt[0]:.3f} / 재현율 {pt[1]:.3f}", xy=(0.4, 0.42),
                    xycoords="axes fraction", ha="center", fontsize=9, color=INK2)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("임계값 t (확률이 t 이상이면 양성으로 판정)")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("val 점수")
    axes[0].legend(loc="lower right", frameon=False)
    fig.suptitle("임계값을 옮기면: 재현율과 정밀도는 서로 맞바꿈 (CNN 224px, val)", fontsize=13,
                 fontweight="bold", color=INK)
    return _save(fig, path), t_dis, t_mite


# ---------- 7) Grad-CAM ----------
class GradCAM:
    """모델의 한 층에 갈고리(hook)를 걸어, 그 층의 출력과 기울기로 '본 곳' 지도를 만든다."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model.eval()
        self.acts = self.grads = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        x = x.clone().requires_grad_(True)
        out = self.model(x)
        c = int(out.argmax(1)) if class_idx is None else class_idx
        self.model.zero_grad()
        out[0, c].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)          # 채널마다 중요도
        cam = torch.relu((weights * self.acts).sum(1))[0].detach()    # 중요도 × 특징 지도
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.numpy(), c


def pick_examples(y_true: np.ndarray, probs: np.ndarray) -> list[tuple[str, int]]:
    """보여 줄 val 사진을 고른다. 경우마다 모델이 가장 확신한 사진(같은 입력이면 항상 같은 사진)."""
    pred = probs.argmax(1)
    C = CLASS_TO_IDX
    cases = [
        ("성충_응애 → 맞힘", (y_true == MITE) & (pred == MITE), MITE),
        ("성충_정상 → 응애로 헛경보", (y_true == C["성충_정상"]) & (pred == MITE), MITE),
        ("성충_응애 → 정상으로 놓침", (y_true == MITE) & (pred == C["성충_정상"]), C["성충_정상"]),
        ("성충_날개불구 → 맞힘", (y_true == C["성충_날개불구바이러스감염증"]) & (pred == C["성충_날개불구바이러스감염증"]),
         C["성충_날개불구바이러스감염증"]),
        ("유충_응애 → 맞힘", (y_true == C["유충_응애"]) & (pred == C["유충_응애"]), C["유충_응애"]),
        ("유충_석고병 → 맞힘", (y_true == C["유충_석고병"]) & (pred == C["유충_석고병"]), C["유충_석고병"]),
        ("유충_부저병 → 석고병으로 혼동", (y_true == C["유충_부저병"]) & (pred == C["유충_석고병"]), C["유충_석고병"]),
        ("유충_정상 → 맞힘", (y_true == C["유충_정상"]) & (pred == C["유충_정상"]), C["유충_정상"]),
    ]
    out = []
    for name, mask, cls in cases:
        idx = np.flatnonzero(mask)
        if len(idx):
            out.append((name, int(idx[np.argmax(probs[idx, cls])])))
    return out


def plot_gradcam(data_root: Path, crop_paths: list[str], examples, path: Path) -> Path:
    from src.dataset import build_transforms
    from src.train import load_trained_model

    paths = get_paths(data_root)
    model, size = load_trained_model(paths.models / "best.pt")
    cam_maker = GradCAM(model, model.features[-1])
    tf = build_transforms(False, size)
    n = len(examples)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows * 2, cols, figsize=(3.2 * cols, 3.3 * rows * 2))
    axes = np.atleast_2d(axes)
    for k, (name, i) in enumerate(examples):
        r, c = (k // cols) * 2, k % cols
        with Image.open(paths.root / crop_paths[i]) as im:
            img = im.convert("RGB")
        cam, pred_c = cam_maker(tf(img).unsqueeze(0))
        shown = np.asarray(img.resize((size, size)))
        cam_up = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) / 255
        axes[r, c].imshow(shown)
        axes[r, c].set_title(name, fontsize=10, color=INK)
        overlay = np.zeros((size, size, 4))
        overlay[..., 0] = 0.9
        overlay[..., 3] = cam_up * 0.65  # 빨갈수록 판단에 많이 쓴 곳
        axes[r + 1, c].imshow(shown)
        axes[r + 1, c].imshow(overlay)
        axes[r + 1, c].set_title(f"예측: {CLASSES[pred_c]}", fontsize=9, color=INK2)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Grad-CAM: CNN 224px가 본 곳 (위: 원본, 아래: 빨갈수록 판단에 많이 쓴 곳, val 사진)",
                 fontsize=13, fontweight="bold", color=INK)
    return _save(fig, path)


# ---------- 8) 랜덤 포레스트 특성 중요도 ----------
def feature_label(name: str) -> str:
    """'V_0' 같은 특성 이름을 '밝기 0~15'처럼 읽기 쉽게 바꾼다."""
    ch, b = name.split("_")
    lo = int(b) * 16
    return f"{CH_KO[ch]} {lo}~{lo + 15}"


def plot_rf_importance(importances: np.ndarray, names: list[str], path: Path, top: int = 15) -> Path:
    order = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([feature_label(names[i]) for i in order], importances[order], color=BLUE, height=0.6)
    for y, i in enumerate(order):
        ax.text(importances[i] + importances.max() * 0.01, y, f"{importances[i]:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlabel("중요도 (나무들이 이 칸으로 나눠서 줄인 불순도의 평균, 합 = 1)")
    ax.set_title(f"랜덤 포레스트 특성 중요도 상위 {top}개 (색 히스토그램 96칸 중)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, importances.max() * 1.15)
    return _save(fig, path)


def main(argv: list[str] | None = None) -> int:
    from src.classic import FEATURE_NAMES, build_features, make_model

    ap = argparse.ArgumentParser(description="4차시 해석 그림(임계값, Grad-CAM, 특성 중요도)을 만든다")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "figures")
    ap.add_argument("--cnn-root", type=Path, default=None, help="CNN 데이터 폴더 (기본: data\\size224)")
    args = ap.parse_args(argv)
    _style()
    torch.manual_seed(42)
    paths = get_paths()
    cnn_root = args.cnn_root or paths.root / "size224"
    args.out.mkdir(parents=True, exist_ok=True)

    print("6) 임계값 (CNN 224px, val)")
    y_true, probs, crop_paths = predict_val_probs(cnn_root)
    _, t_dis, t_mite = plot_threshold(y_true, probs, args.out / "fig6_threshold.png")
    t_dis.to_csv(args.out / "threshold_disease.csv", index=False, encoding="utf-8-sig")
    t_mite.to_csv(args.out / "threshold_adult_mite.csv", index=False, encoding="utf-8-sig")

    print("7) Grad-CAM")
    plot_gradcam(cnn_root, crop_paths, pick_examples(y_true, probs), args.out / "fig7_gradcam.png")

    print("8) 랜덤 포레스트 특성 중요도")
    feat = paths.root / "features"
    X_tr, y_tr = build_features(paths.splits / "train.csv", paths.root, feat / "hist_train.npz")
    rf = make_model("hist_random_forest").fit(X_tr, y_tr).named_steps["clf"]
    imp = rf.feature_importances_
    pd.DataFrame({"feature": FEATURE_NAMES, "label": [feature_label(n) for n in FEATURE_NAMES], "importance": imp}) \
        .sort_values("importance", ascending=False).to_csv(args.out / "rf_importance.csv", index=False, encoding="utf-8-sig")
    plot_rf_importance(imp, FEATURE_NAMES, args.out / "fig8_rf_importance.png")
    print(f"[완료] 그림 3개: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
