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
import shutil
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
MIN_FREE_BYTES = 1024**3  # 디스크 남은 공간이 1GB보다 적으면 멈춘다
CHECK_EVERY = 500  # 사진 500장마다 진행 상황 출력 + 디스크 확인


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
    """라벨 JSON(dict) 하나를 읽어 LabelRecord로 바꾼다.

    클래스는 숫자 id가 아니라 '이름'으로 찾는다. id 번호가 파일마다 달라도 안전하게 하려는 것이다.
    우리 7개 클래스에 없는 이름은 unknown_categories에 모아 두고 박스는 버린다.
    """
    # categories 표: {id: 이름}
    id_to_name = {c["id"]: c["name"] for c in data.get("categories", [])}
    image = data["image"]
    if isinstance(image, list):  # image가 리스트로 들어오는 파일도 있다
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
    """사진에서 박스 부분을 잘라 size x size 정사각형으로 만든다. 너무 작으면 None."""
    w, h = img.size
    # 박스가 사진 밖으로 삐져나가면 사진 안쪽으로 잘라 맞춘다(좌표 순서가 뒤집혀 있어도 처리)
    x1 = max(0.0, min(box.x1, box.x2))
    y1 = max(0.0, min(box.y1, box.y2))
    x2 = min(float(w), max(box.x1, box.x2))
    y2 = min(float(h), max(box.y1, box.y2))
    # 한 변이라도 min_side(20px)보다 작으면 쓸모가 없어서 버린다
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    patch = img.crop((round(x1), round(y1), round(x2), round(y2)))
    # 비율을 유지한 채 줄이고, 남는 부분은 검은색으로 채워 정사각형을 만든다
    return ImageOps.pad(patch, (size, size), color=(0, 0, 0))


def build_image_index(zf: zipfile.ZipFile, duplicates: list[str] | None = None) -> dict[str, str]:
    """zip 안의 이미지를 '소문자 파일 이름 -> zip 안 경로'로 정리한다.

    라벨의 filename은 폴더 경로 없이 이름만 맞으면 되고, 대소문자는 구분하지 않는다.
    다른 폴더에 같은 이름이 있으면 먼저 나온 것을 쓰고, 겹친 경로는 duplicates에 모은 뒤 경고를 출력한다.
    """
    index: dict[str, str] = {}
    dup_list: list[str] = duplicates if duplicates is not None else []
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = PurePosixPath(info.filename).name.lower()
        if name.endswith(IMAGE_EXTS):
            if name in index:
                dup_list.append(info.filename)  # 이름이 겹침: 어느 사진이 맞는지 알 수 없다
            else:
                index[name] = info.filename
    if dup_list:
        print(f"[경고] 이름이 겹치는 이미지가 {len(dup_list)}개 있습니다. 먼저 나온 파일만 쓰고, "
              "겹친 파일은 crop_skipped.csv에 duplicate_name으로 적습니다.", flush=True)
    return index


@contextmanager
def _csv_appender(path: Path, header: list[str]):
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(header)
        yield writer, f


def _disk_is_low(root: Path) -> bool:
    """남은 디스크 공간이 MIN_FREE_BYTES보다 적으면 True(메시지도 출력)."""
    free = shutil.disk_usage(root).free
    if free < MIN_FREE_BYTES:
        print(f"[중단] 디스크 남은 공간이 {free / 1024**3:.2f}GB로 너무 적습니다"
              f"(기준 {MIN_FREE_BYTES / 1024**3:.0f}GB). 공간을 확보한 뒤 다시 실행하면 이어서 합니다.", flush=True)
        return True
    return False


def run_crop(label_zip: Path, image_zip: Path, data_root: Path, limit: int | None = None,
             size: int = CROP_SIZE) -> CropStats:
    """라벨 zip과 이미지 zip을 함께 읽어 crop을 저장한다. 중간에 멈춰도 이어서 할 수 있다.

    size: 저장할 정사각형 crop 한 변의 길이(px). 크게 자를수록 작은 증상이 선명하게 남는다.
    """
    paths = get_paths(data_root).ensure()
    for cls in CLASSES:
        (paths.crops / cls).mkdir(exist_ok=True)
    stats = CropStats()
    if _disk_is_low(paths.root):  # 시작하기 전에 공간부터 확인
        return stats
    # crop_done.txt: 이미 끝낸 사진 목록(이어하기용)
    done_file = paths.splits / "crop_done.txt"
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()
    seen_now: set[str] = set()  # 이번 실행에서 이미 본 photo_id (라벨 파일끼리 겹치는지 확인)
    last_checked = 0

    with zipfile.ZipFile(label_zip) as lz, zipfile.ZipFile(image_zip) as iz, \
            _csv_appender(paths.splits / "crop_records.csv", RECORD_FIELDS) as (rec_w, rec_f), \
            _csv_appender(paths.reports / "crop_skipped.csv", SKIP_FIELDS) as (skip_w, skip_f), \
            open(done_file, "a", encoding="utf-8") as done_f:

        def skip(label_name: str, photo_id: str, reason: str, detail: str = "") -> None:
            """건너뛴 이유를 crop_skipped.csv에 한 줄 남긴다."""
            skip_w.writerow([label_name, photo_id, reason, detail])
            stats.skipped += 1

        def mark_done(photo_id: str) -> None:
            """사진 하나를 끝냈다고 기록한다. 파일에 먼저 쓰고(flush) 나서 done 목록에 넣는다."""
            rec_f.flush()
            skip_f.flush()
            done_f.write(photo_id + "\n")
            done_f.flush()
            done.add(photo_id)

        duplicates: list[str] = []
        index = build_image_index(iz, duplicates)
        for dup in duplicates:
            skip("", "", "duplicate_name", dup)
        label_names = sorted(n for n in lz.namelist() if n.lower().endswith(".json"))
        for label_name in label_names:
            if limit is not None and stats.photos >= limit:
                break
            # 500장마다 진행 상황을 알리고 디스크 공간을 확인한다
            if stats.photos and stats.photos % CHECK_EVERY == 0 and stats.photos != last_checked:
                last_checked = stats.photos
                print(f"  사진 {stats.photos}장 / crop {stats.crops}개 / 건너뜀 {stats.skipped}건", flush=True)
                if _disk_is_low(paths.root):
                    break
            try:
                # zip 읽기 오류(압축 깨짐 등)와 JSON 오류를 모두 bad_json으로 처리한다
                rec = parse_label(json.loads(lz.read(label_name).decode("utf-8-sig")))
            except Exception as e:  # noqa: BLE001 - 파일 하나 때문에 전체가 멈추면 안 된다
                skip(label_name, "", "bad_json", repr(e)[:200])
                continue
            if rec.photo_id in seen_now:
                skip(label_name, rec.photo_id, "duplicate_photo_id", rec.filename)
                continue
            seen_now.add(rec.photo_id)
            if rec.photo_id in done:  # 이전 실행에서 끝낸 사진
                continue
            stats.photos += 1
            for cat in rec.unknown_categories:
                skip(label_name, rec.photo_id, "unknown_category", cat)

            member = index.get(PurePosixPath(rec.filename.replace("\\", "/")).name.lower())
            if member is None:
                # 사진이 나중에 들어올 수 있으므로 done에 적지 않는다(다음 실행 때 다시 찾아 본다)
                skip(label_name, rec.photo_id, "no_image", rec.filename)
                continue
            try:
                with Image.open(io.BytesIO(iz.read(member))) as im:
                    img = im.convert("RGB")
            except Exception as e:  # noqa: BLE001 - 깨진 이미지 하나 때문에 멈추지 않는다
                skip(label_name, rec.photo_id, "bad_image", repr(e)[:200])
                mark_done(rec.photo_id)
                continue

            # 박스마다 잘라서 저장하고 목록에 적는다
            for i, box in enumerate(rec.boxes):
                patch = crop_box(img, box, size=size)
                if patch is None:
                    skip(label_name, rec.photo_id, "small_box", f"{box.x1:.0f},{box.y1:.0f},{box.x2:.0f},{box.y2:.0f}")
                    continue
                cls = CLASSES[box.class_idx]
                rel = PurePosixPath("crops", cls, f"{rec.photo_id}_{i:03d}.jpg")
                patch.save(paths.root / rel, quality=90)
                rec_w.writerow([str(rel), cls, rec.photo_id, rec.colony_id])
                stats.crops += 1
            mark_done(rec.photo_id)
    return stats


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="라벨 bbox대로 벌·유충을 잘라낸다")
    ap.add_argument("--label-zip", type=Path, default=paths.raw / "VL.zip")
    ap.add_argument("--image-zip", type=Path, default=paths.raw / "VS.zip")
    ap.add_argument("--limit", type=int, default=None, help="처리할 사진 수(연기 테스트용)")
    ap.add_argument("--crop-size", type=int, default=CROP_SIZE,
                    help=f"crop 한 변의 길이(px, 기본 {CROP_SIZE}). 다른 크기는 BEE_DATA_DIR로 폴더를 나눠 쓰세요")
    args = ap.parse_args(argv)
    for z in (args.label_zip, args.image_zip):
        if not z.exists():
            print(f"[오류] {z} 이(가) 없습니다. 먼저 python -m src.download 를 실행하세요.", file=sys.stderr)
            return 1
    stats = run_crop(args.label_zip, args.image_zip, paths.root, args.limit, size=args.crop_size)
    print(f"[완료] 사진 {stats.photos}장 처리, crop {stats.crops}개 저장, 건너뜀 {stats.skipped}건")
    print(f"       목록: {paths.splits / 'crop_records.csv'} / 건너뜀: {paths.reports / 'crop_skipped.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
