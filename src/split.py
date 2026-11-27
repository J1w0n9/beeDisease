"""crop 목록을 train/val/test(60/20/20)로 나눈다.

같은 사진의 crop은 반드시 같은 세트에 들어간다. 먼저 벌통 단위로 나누고,
클래스별 비율이 ±5%p를 벗어나거나 세트에 빠진 클래스가 있으면
사진 단위 층화 분할로 바꾼다. train에만 클래스당 최대 개수를 적용한다.

실행: .venv\\Scripts\\python -m src.split [--max-per-class 8000] [--seed 42]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLASSES, SPLITS, get_paths

RATIOS = (0.6, 0.2, 0.2)
TOLERANCE = 0.05
DEFAULT_MAX_PER_CLASS = 8000


def split_by_group(df: pd.DataFrame, group_col: str, ratios=RATIOS, seed: int = 42) -> pd.Series:
    """그룹을 무작위 순서로 돌며, 목표 대비 가장 모자란 세트에 넣는다(행 수 기준)."""
    sizes = df.groupby(group_col).size()  # 그룹(벌통)마다 crop이 몇 개인지
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sizes))
    targets = np.array(ratios, dtype=float) * len(df)
    current = np.zeros(len(ratios))
    mapping: dict = {}
    for i in order:
        group = sizes.index[i]
        k = int(np.argmax(targets - current))
        mapping[group] = SPLITS[k]
        current[k] += sizes.iloc[i]
    return df[group_col].map(mapping)


def split_by_photo_stratified(df: pd.DataFrame, ratios=RATIOS, seed: int = 42) -> pd.Series:
    """사진마다 '그 사진에 있는 가장 희귀한 클래스'를 대표로 정하고, 대표 클래스별로 60/20/20을 자른다."""
    # 전체에서 crop 수가 적은 클래스일수록 '희귀'하다
    global_counts = df["class_name"].value_counts()
    primary = df.groupby("photo_id")["class_name"].agg(
        lambda s: min(s.unique(), key=lambda c: (global_counts[c], c))
    )
    rng = np.random.default_rng(seed)
    mapping: dict = {}
    for _, photos in primary.groupby(primary):
        ids = photos.index.to_numpy()[rng.permutation(len(photos))]
        n = len(ids)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        for j, pid in enumerate(ids):
            mapping[pid] = "train" if j < n_train else ("val" if j < n_train + n_val else "test")
    return df["photo_id"].map(mapping)


def is_balanced(df: pd.DataFrame, split_col: str = "split", ratios=RATIOS, tol: float = TOLERANCE) -> bool:
    # 표: 클래스(행) x 세트(열)의 crop 개수
    table = pd.crosstab(df["class_name"], df[split_col]).reindex(columns=list(SPLITS), fill_value=0)
    if (table == 0).any().any():  # 어떤 클래스가 어떤 세트에 하나도 없으면 불균형
        return False
    # 각 클래스가 세트별로 차지하는 비율이 목표(60/20/20)와 ±tol 안인지 확인
    frac = table.div(table.sum(axis=1), axis=0)
    return bool((frac.sub(np.array(ratios), axis=1).abs() <= tol).all().all())


def cap_train(df: pd.DataFrame, max_per_class: int, seed: int = 42) -> pd.DataFrame:
    """train에서 클래스당 max_per_class개만 남기고 나머지는 'unused'로 바꾼다(val/test는 그대로)."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    train = df[df["split"] == "train"]
    for cls in sorted(train["class_name"].unique()):
        idx = train.index[train["class_name"] == cls].to_numpy()
        if len(idx) > max_per_class:
            drop = rng.choice(idx, size=len(idx) - max_per_class, replace=False)
            df.loc[drop, "split"] = "unused"
    return df


def make_splits(records: pd.DataFrame, max_per_class: int = DEFAULT_MAX_PER_CLASS,
                seed: int = 42) -> tuple[pd.DataFrame, str]:
    # 이어하기 때문에 같은 crop이 두 번 적혔을 수 있어서 crop_path 기준으로 중복을 지운다
    df = records.drop_duplicates("crop_path").reset_index(drop=True).copy()
    # 빈 칸(NaN)은 groupby가 조용히 버려서 그 행이 어느 세트에도 못 들어간다. 먼저 "unknown"으로 채운다
    df["colony_id"] = df["colony_id"].fillna("unknown").astype(str)
    df["photo_id"] = df["photo_id"].fillna("unknown").astype(str)
    df["split"] = split_by_group(df, "colony_id", seed=seed)
    method = "colony"
    if not is_balanced(df):
        df["split"] = split_by_photo_stratified(df, seed=seed)
        method = "photo_stratified"
    if df["split"].isna().any():  # 분할에서 빠진 행이 있으면 조용히 넘어가지 않고 멈춘다
        raise ValueError(f"분할되지 않은 행이 {int(df['split'].isna().sum())}개 있습니다.")
    df = cap_train(df, max_per_class, seed=seed)
    return df, method


def missing_classes(df: pd.DataFrame) -> list[str]:
    """val 또는 test에 한 개도 없는 클래스 이름들(그 클래스는 평가할 수 없다)."""
    table = pd.crosstab(df["class_name"], df["split"]).reindex(index=CLASSES, columns=list(SPLITS), fill_value=0)
    return [c for c in CLASSES if table.loc[c, "val"] == 0 or table.loc[c, "test"] == 0]


def summarize(df: pd.DataFrame, method: str) -> str:
    """분할 결과를 사람이 읽는 글로 요약한다(클래스 x 세트 표 포함)."""
    table = pd.crosstab(df["class_name"], df["split"]).reindex(
        index=CLASSES, columns=[*SPLITS, "unused"], fill_value=0
    )
    lines = [f"분할 방식: {'벌통 단위' if method == 'colony' else '사진 단위 층화'} ({method})"]
    if method == "photo_stratified":
        lines.append("벌통 단위 분할에서 클래스 비율이 ±5%p를 벗어나거나 빠진 클래스가 있어 사진 단위 층화 분할로 바꿨습니다.")
    lines.append(f"벌통 {df['colony_id'].nunique()}개, 사진 {df['photo_id'].nunique()}장, crop {len(df)}개")
    lines.append("unused = train 클래스당 최대 개수를 넘어 학습에서 뺀 crop")
    missing = missing_classes(df)
    lines.append(f"⚠ 빠진 클래스: {', '.join(missing)} (val/test에 없어서 평가할 수 없음)" if missing
                 else "빠진 클래스 없음")
    lines.append("")
    lines.append(table.to_string())
    return "\n".join(lines)


def write_split_files(df: pd.DataFrame, splits_dir: Path) -> dict[str, Path]:
    """세트마다 CSV 파일을 따로 만든다. 학습 코드가 test.csv를 열 일이 없게 하려는 것이다."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name in (*SPLITS, "unused"):
        path = splits_dir / f"{name}.csv"
        df[df["split"] == name].to_csv(path, index=False, encoding="utf-8")
        out[name] = path
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="crop을 train/val/test로 나눈다")
    ap.add_argument("--max-per-class", type=int, default=DEFAULT_MAX_PER_CLASS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="이미 있는 분할을 지우고 다시 나눈다")
    args = ap.parse_args(argv)

    paths = get_paths().ensure()
    records_csv = paths.splits / "crop_records.csv"
    if not records_csv.exists():
        print(f"[오류] {records_csv} 이(가) 없습니다. 먼저 python -m src.crop 을 실행하세요.", file=sys.stderr)
        return 1
    # 다시 나누면 지금 test에 있는 사진이 train으로 옮겨져 시험 문제를 미리 보고 공부한 셈이 된다
    if (paths.splits / "test.csv").exists() and not args.force:
        print(f"[중단] {paths.splits / 'test.csv'} 이(가) 이미 있습니다. 다시 나누면 test 사진이 "
              "train으로 섞일 수 있습니다. 정말 다시 하려면 --force 를 붙이세요.", file=sys.stderr)
        return 1
    records = pd.read_csv(records_csv, dtype=str)
    df, method = make_splits(records, args.max_per_class, args.seed)
    write_split_files(df, paths.splits)
    summary = summarize(df, method)
    (paths.reports / "split_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
