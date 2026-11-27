"""라벨 JSON의 바운딩박스대로 벌·유충을 잘라 128x128 이미지로 저장한다.

zip은 풀지 않고 안에서 바로 읽는다. 중간에 멈춰도 다시 실행하면
crop_done.txt에 적힌 사진은 건너뛴다.

실행: .venv\\Scripts\\python -m src.crop [--limit N] [--label-zip ...] [--image-zip ...]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import CLASS_TO_IDX, CLASSES, get_paths

CROP_SIZE = 128
MIN_SIDE = 20
RECORD_FIELDS = ["crop_path", "class_name", "photo_id", "colony_id"]
SKIP_FIELDS = ["label_file", "photo_id", "reason", "detail"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


@dataclass
class Box:
    class_idx: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class LabelRecord:
    filename: str
    colony_id: str
    boxes: list[Box] = field(default_factory=list)
    unknown_categories: list[str] = field(default_factory=list)

    @property
    def photo_id(self) -> str:
        return PurePosixPath(self.filename.replace("\\", "/")).stem


@dataclass
class CropStats:
    photos: int = 0
    crops: int = 0
    skipped: int = 0


def parse_label(data: dict) -> LabelRecord:
    id_to_name = {c["id"]: c["name"] for c in data.get("categories", [])}
    image = data["image"]
    if isinstance(image, list):
        image = image[0]
    colony = data.get("colony") or {}
    rec = LabelRecord(filename=str(image["filename"]), colony_id=str(colony.get("id", "unknown")))
    for ann in data.get("annotations", []):
        name = id_to_name.get(ann["category_id"])
        if name not in CLASS_TO_IDX:
            rec.unknown_categories.append(str(name if name is not None else ann["category_id"]))
            continue
        x1, y1, x2, y2 = (float(v) for v in ann["bbox"])
        rec.boxes.append(Box(CLASS_TO_IDX[name], x1, y1, x2, y2))
    return rec


def crop_box(img: Image.Image, box: Box, size: int = CROP_SIZE, min_side: int = MIN_SIDE) -> Image.Image | None:
    w, h = img.size
    x1 = max(0.0, min(box.x1, box.x2))
    y1 = max(0.0, min(box.y1, box.y2))
    x2 = min(float(w), max(box.x1, box.x2))
    y2 = min(float(h), max(box.y1, box.y2))
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    patch = img.crop((round(x1), round(y1), round(x2), round(y2)))
    return ImageOps.pad(patch, (size, size), color=(0, 0, 0))


def build_image_index(zf: zipfile.ZipFile) -> dict[str, str]:
    index: dict[str, str] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = PurePosixPath(info.filename).name
        if name.lower().endswith(IMAGE_EXTS):
            index[name] = info.filename
    return index


@contextmanager
def _csv_appender(path: Path, header: list[str]):
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(header)
        yield writer, f


def run_crop(label_zip: Path, image_zip: Path, data_root: Path, limit: int | None = None) -> CropStats:
    paths = get_paths(data_root).ensure()
    for cls in CLASSES:
        (paths.crops / cls).mkdir(exist_ok=True)
    done_file = paths.splits / "crop_done.txt"
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()
    stats = CropStats()

    with zipfile.ZipFile(label_zip) as lz, zipfile.ZipFile(image_zip) as iz, \
            _csv_appender(paths.splits / "crop_records.csv", RECORD_FIELDS) as (rec_w, rec_f), \
            _csv_appender(paths.reports / "crop_skipped.csv", SKIP_FIELDS) as (skip_w, skip_f), \
            open(done_file, "a", encoding="utf-8") as done_f:

        def skip(label_name: str, photo_id: str, reason: str, detail: str = "") -> None:
            skip_w.writerow([label_name, photo_id, reason, detail])
            stats.skipped += 1

        def mark_done(photo_id: str) -> None:
            rec_f.flush()
            skip_f.flush()
            done_f.write(photo_id + "\n")
            done_f.flush()
            done.add(photo_id)

        index = build_image_index(iz)
        label_names = sorted(n for n in lz.namelist() if n.lower().endswith(".json"))
        for label_name in label_names:
            if limit is not None and stats.photos >= limit:
                break
            try:
                rec = parse_label(json.loads(lz.read(label_name).decode("utf-8-sig")))
            except (KeyError, ValueError, TypeError, IndexError) as e:
                skip(label_name, "", "bad_json", repr(e)[:200])
                continue
            if rec.photo_id in done:
                continue
            stats.photos += 1
            for cat in rec.unknown_categories:
                skip(label_name, rec.photo_id, "unknown_category", cat)

            member = index.get(PurePosixPath(rec.filename.replace("\\", "/")).name)
            if member is None:
                skip(label_name, rec.photo_id, "no_image", rec.filename)
                mark_done(rec.photo_id)
                continue
            try:
                with Image.open(io.BytesIO(iz.read(member))) as im:
                    img = im.convert("RGB")
            except (UnidentifiedImageError, OSError, zipfile.BadZipFile) as e:
                skip(label_name, rec.photo_id, "bad_image", repr(e)[:200])
                mark_done(rec.photo_id)
                continue

            for i, box in enumerate(rec.boxes):
                patch = crop_box(img, box)
                if patch is None:
                    skip(label_name, rec.photo_id, "small_box", f"{box.x1:.0f},{box.y1:.0f},{box.x2:.0f},{box.y2:.0f}")
                    continue
                cls = CLASSES[box.class_idx]
                rel = PurePosixPath("crops", cls, f"{rec.photo_id}_{i:03d}.jpg")
                patch.save(paths.root / rel, quality=90)
                rec_w.writerow([str(rel), cls, rec.photo_id, rec.colony_id])
                stats.crops += 1
            mark_done(rec.photo_id)

            if stats.photos % 500 == 0:
                print(f"  사진 {stats.photos}장 / crop {stats.crops}개 / 건너뜀 {stats.skipped}건", flush=True)
    return stats


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="라벨 bbox대로 벌·유충을 잘라낸다")
    ap.add_argument("--label-zip", type=Path, default=paths.raw / "VL.zip")
    ap.add_argument("--image-zip", type=Path, default=paths.raw / "VS.zip")
    ap.add_argument("--limit", type=int, default=None, help="처리할 사진 수(연기 테스트용)")
    args = ap.parse_args(argv)
    for z in (args.label_zip, args.image_zip):
        if not z.exists():
            print(f"[오류] {z} 이(가) 없습니다. 먼저 python -m src.download 를 실행하세요.", file=sys.stderr)
            return 1
    stats = run_crop(args.label_zip, args.image_zip, paths.root, args.limit)
    print(f"[완료] 사진 {stats.photos}장 처리, crop {stats.crops}개 저장, 건너뜀 {stats.skipped}건")
    print(f"       목록: {paths.splits / 'crop_records.csv'} / 건너뜀: {paths.reports / 'crop_skipped.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
