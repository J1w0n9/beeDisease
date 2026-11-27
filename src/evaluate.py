"""test 세트로 최종 성능을 한 번 잰다(최종 판정).

사용자가 "최종 판정"이라고 말하기 전에는 실제 데이터로 실행하지 않는다.
결과가 이미 있으면 --force 없이는 다시 돌지 않는다. test 점수를 여러 번 보면서
모델을 고르면, 시험 문제를 미리 보고 공부한 것처럼 점수가 부풀려지기 때문이다.

실행: .venv\\Scripts\\python -m src.evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.config import CLASSES, get_paths
from src.dataset import BeeCropDataset, build_transforms
from src.train import MODEL_NAME, append_scoreboard, disease_classes_present, disease_recall_mean, load_trained_model


def compute_metrics(y_true: list[int], y_pred: list[int], class_names: list[str] = CLASSES) -> dict:
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = sorted(set(y_true))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "disease_recall": disease_recall_mean(y_true, y_pred, class_names),
        "per_class": [
            {"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(class_names)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_confusion_png(cm: list[list[int]], class_names: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    vmax = max((max(row) for row in cm), default=0)
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > vmax / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="test 세트 최종 평가(한 번만)")
    ap.add_argument("--model", type=Path, default=paths.models / "best.pt")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--force", action="store_true", help="이미 있는 평가 결과를 덮어쓴다")
    args = ap.parse_args(argv)

    paths.ensure()
    metrics_path = paths.reports / "test_metrics.json"
    if metrics_path.exists() and not args.force:
        print(f"[중단] {metrics_path} 이(가) 이미 있습니다. test 세트는 한 번만 평가합니다. "
              "정말 다시 하려면 --force 를 붙이세요.", file=sys.stderr)
        return 1
    if not args.model.exists():
        print(f"[오류] 모델 {args.model} 이(가) 없습니다. 먼저 python -m src.train 을 실행하세요.", file=sys.stderr)
        return 1

    model, input_size = load_trained_model(args.model)
    ds = BeeCropDataset(paths.splits / "test.csv", paths.root, build_transforms(False, input_size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    y_pred: list[int] = []
    with torch.no_grad():
        for x, _ in loader:
            y_pred += model(x).argmax(1).tolist()
    metrics = compute_metrics(ds.labels, y_pred)

    # 1) 결과를 먼저 화면에 보여 준다
    n_dis = len(disease_classes_present(ds.labels))
    print(f"test {len(ds)}개 | 질병 재현율 평균 {metrics['disease_recall']:.4f} | "
          f"정확도 {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")
    print(f"  (질병 재현율 평균에 들어간 질병 클래스: {n_dis}개 / 질병 5개)")
    for row in metrics["per_class"]:
        print(f"  {row['class']:<20} 정밀도 {row['precision']:.3f} 재현율 {row['recall']:.3f} "
              f"F1 {row['f1']:.3f} (n={row['support']})")
    # 2) scoreboard, CSV, 그림 순서로 저장한다
    append_scoreboard(paths.root / "scoreboard.csv", {
        "stage": "test", "model": MODEL_NAME, "input_size": input_size,
        "accuracy": f"{metrics['accuracy']:.4f}", "macro_f1": f"{metrics['macro_f1']:.4f}",
        "disease_recall": f"{metrics['disease_recall']:.4f}", "note": f"최종 판정, test {len(ds)}개",
    })
    pd.DataFrame(metrics["per_class"]).to_csv(paths.reports / "test_per_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(
        paths.reports / "confusion_matrix.csv", encoding="utf-8-sig")
    try:
        save_confusion_png(metrics["confusion_matrix"], CLASSES, paths.reports / "confusion_matrix.png")
    except Exception as e:  # noqa: BLE001 - 그림은 덤이라 실패해도 결과는 남긴다
        print(f"[경고] 혼동행렬 그림을 저장하지 못했습니다: {e!r}", file=sys.stderr)
    # 3) '평가 끝' 표시(잠금)는 모든 결과를 저장한 뒤 맨 마지막에 쓴다
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
