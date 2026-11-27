"""학습된 모델로 벌·유충 이미지를 분류한다.

실행: .venv\\Scripts\\python -m src.predict <파일|폴더> [--out 결과.csv] [--sort 정리할_폴더]
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from src.config import CLASSES, get_paths
from src.dataset import build_transforms
from src.train import load_trained_model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(inp: Path) -> list[Path]:
    if inp.is_file():
        return [inp]
    return sorted(p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


@torch.no_grad()
def predict_images(model, images: list[Path], input_size: int,
                   batch_size: int = 32) -> list[tuple[Path, int, list[float]]]:
    tf = build_transforms(False, input_size)
    results: list[tuple[Path, int, list[float]]] = []
    for start in range(0, len(images), batch_size):
        batch_paths, tensors = [], []
        for p in images[start:start + batch_size]:
            try:
                with Image.open(p) as im:
                    tensors.append(tf(im.convert("RGB")))
                batch_paths.append(p)
            except (UnidentifiedImageError, OSError) as e:
                print(f"[건너뜀] {p}: {e}", file=sys.stderr)
        if not tensors:
            continue
        probs = torch.softmax(model(torch.stack(tensors)), dim=1)
        for p, pr in zip(batch_paths, probs):
            results.append((p, int(pr.argmax()), [float(v) for v in pr]))
    return results


def write_predictions(results, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "pred_class", *[f"p_{c}" for c in CLASSES]])
        for path, idx, probs in results:
            w.writerow([str(path), CLASSES[idx], *[f"{v:.4f}" for v in probs]])


def sort_into_folders(results, out_dir: Path) -> None:
    for path, idx, _ in results:
        target_dir = out_dir / CLASSES[idx]
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / path.name
        n = 1
        while target.exists():
            target = target_dir / f"{path.stem}_{n}{path.suffix}"
            n += 1
        shutil.copy2(path, target)


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="벌·유충 이미지 질병 분류")
    ap.add_argument("input", type=Path, help="이미지 파일 또는 폴더")
    ap.add_argument("--model", type=Path, default=paths.models / "best.pt")
    ap.add_argument("--out", type=Path, default=paths.reports / "predictions.csv")
    ap.add_argument("--sort", type=Path, default=None, help="예측 클래스별 폴더로 복사할 위치")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    if not args.model.exists():
        print(f"[오류] 모델 {args.model} 이(가) 없습니다.", file=sys.stderr)
        return 1
    if not args.input.exists():
        print(f"[오류] {args.input} 이(가) 없습니다.", file=sys.stderr)
        return 1
    images = collect_images(args.input)
    if not images:
        print("[오류] 이미지가 없습니다.", file=sys.stderr)
        return 1

    model, input_size = load_trained_model(args.model)
    results = predict_images(model, images, input_size, args.batch_size)
    write_predictions(results, args.out)
    if args.sort is not None:
        sort_into_folders(results, args.sort)
    print(f"[완료] {len(results)}장 분류 → {args.out}" + (f", 정리: {args.sort}" if args.sort else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
