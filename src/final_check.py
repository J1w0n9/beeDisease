"""5차시: test 최종 결과를 '다른 방법'으로 다시 계산해 맞는지 확인하고, test 혼동 행렬 그림을 만든다.

src.evaluate는 sklearn 함수(accuracy_score, precision_recall_fscore_support)로 점수를 냈다.
여기서는 같은 숫자를 혼동 행렬 칸의 개수만으로 손으로 셈하듯 다시 구한다.
  1) test 개수   : test.csv 줄 수(pandas)  vs  혼동 행렬 칸의 합
  2) 정확도      : 혼동 행렬 대각선 합 / 전체        vs  evaluate의 accuracy
  3) 질병 재현율 평균: 질병 5개 줄마다 (대각선 ÷ 줄 합)의 평균  vs  evaluate의 disease_recall
모델을 다시 돌리지 않으므로 test 점수를 한 번 더 '보는' 일은 없다(이미 나온 결과만 검산).

실행: .venv\\Scripts\\python -m src.final_check   (BEE_DATA_DIR = data\\size224)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLASSES, PROJECT_ROOT, get_paths
from src.figures import _style, plot_confusion

DISEASE_IDX = [i for i, n in enumerate(CLASSES) if not n.endswith("_정상")]


def recheck(cm: np.ndarray, metrics: dict, n_rows: int) -> pd.DataFrame:
    """세 숫자를 혼동 행렬만으로 다시 계산해 evaluate 결과와 나란히 놓는다."""
    total = int(cm.sum())
    acc = np.trace(cm) / total
    recalls = [cm[i, i] / cm[i].sum() for i in DISEASE_IDX]
    rows = [
        ("test 개수", n_rows, total),
        ("정확도", metrics["accuracy"], acc),
        ("질병 재현율 평균", metrics["disease_recall"], float(np.mean(recalls))),
    ]
    df = pd.DataFrame(rows, columns=["숫자", "evaluate(sklearn)", "다시 계산(혼동 행렬 손셈)"])
    df["일치"] = [abs(float(a) - float(b)) < 1e-9 for _, a, b in rows]
    return df


def labels_from_cm(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """혼동 행렬의 칸 개수만큼 (정답, 예측) 쌍을 다시 만든다(그림 함수에 넣기 위해)."""
    y_true, y_pred = [], []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            y_true += [i] * int(cm[i, j])
            y_pred += [j] * int(cm[i, j])
    return np.array(y_true), np.array(y_pred)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="test 결과 검산과 test 혼동 행렬 그림")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "figures")
    args = ap.parse_args(argv)
    paths = get_paths()
    metrics = json.loads((paths.reports / "test_metrics.json").read_text(encoding="utf-8"))
    cm = np.array(metrics["confusion_matrix"])
    n_rows = len(pd.read_csv(paths.splits / "test.csv", encoding="utf-8"))

    df = recheck(cm, metrics, n_rows)
    print(df.to_string(index=False))
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "test_recheck.csv", index=False, encoding="utf-8-sig")

    _style()
    y_true, y_pred = labels_from_cm(cm)
    plot_confusion(y_true, y_pred, args.out / "fig5_confusion_test.png",
                   f"혼동 행렬: CNN 224px, test 세트 {cm.sum():,}개 (최종 판정)")
    print(f"[완료] {args.out / 'fig5_confusion_test.png'}")
    return 0 if df["일치"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
