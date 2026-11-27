import csv
import io
import json
import zipfile

from PIL import Image

from src.crop import Box, build_image_index, crop_box, parse_label, run_crop

CATEGORIES = [
    {"id": 0, "name": "유충_정상", "supercategory": "유충"},
    {"id": 1, "name": "유충_응애", "supercategory": "유충"},
    {"id": 2, "name": "유충_석고병", "supercategory": "유충"},
    {"id": 3, "name": "유충_부저병", "supercategory": "유충"},
    {"id": 4, "name": "성충_정상", "supercategory": "성충"},
    {"id": 5, "name": "성충_응애", "supercategory": "성충"},
    {"id": 6, "name": "성충_날개불구바이러스감염증", "supercategory": "성충"},
]


def _label(filename, boxes, colony="001", categories=CATEGORIES):
    return {
        "categories": categories,
        "image": {"id": 0, "width": 200, "height": 100, "filename": filename, "caption": "", "hive": True},
        "annotations": [
            {"id": i, "image_id": 0, "category_id": cid, "bbox": bbox, "area": 0, "state": "", "symptoms": ""}
            for i, (cid, bbox) in enumerate(boxes)
        ],
        "collection": {},
        "colony": {"id": colony},
    }


def test_parse_label_maps_by_category_name_not_raw_id():
    shuffled = [{"id": 10, "name": "성충_응애"}, {"id": 11, "name": "유충_정상"}]
    rec = parse_label(_label("dir/B_001.jpg", [(10, [1, 2, 30, 40]), (11, [0, 0, 25, 25])], categories=shuffled))
    assert rec.photo_id == "B_001"
    assert rec.colony_id == "001"
    assert [b.class_idx for b in rec.boxes] == [5, 0]
    assert rec.boxes[0] == Box(5, 1.0, 2.0, 30.0, 40.0)


def test_parse_label_collects_unknown_categories():
    cats = CATEGORIES + [{"id": 99, "name": "기타"}]
    rec = parse_label(_label("a.jpg", [(99, [0, 0, 30, 30]), (0, [0, 0, 30, 30])], categories=cats))
    assert rec.unknown_categories == ["기타"]
    assert len(rec.boxes) == 1


def test_parse_label_accepts_image_as_list():
    data = _label("a.jpg", [])
    data["image"] = [data["image"]]
    assert parse_label(data).filename == "a.jpg"


def test_crop_box_pads_to_square_and_clamps():
    img = Image.new("RGB", (200, 100), (255, 0, 0))
    out = crop_box(img, Box(0, 150, 10, 260, 60))  # 오른쪽이 이미지 밖
    assert out is not None
    assert out.size == (128, 128)


def test_crop_box_drops_small_boxes():
    img = Image.new("RGB", (200, 100))
    assert crop_box(img, Box(0, 10, 10, 25, 80)) is None  # 폭 15px
    assert crop_box(img, Box(0, 190, 10, 260, 80)) is None  # 잘라낸 뒤 폭 10px


def _jpg_bytes(color):
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_zips(tmp_path):
    label_zip = tmp_path / "VL.zip"
    image_zip = tmp_path / "VS.zip"
    with zipfile.ZipFile(label_zip, "w") as zf:
        zf.writestr("Validation/라벨/B_001.json",
                    json.dumps(_label("B_001.jpg", [(4, [0, 0, 50, 50]), (6, [60, 10, 120, 90]), (1, [0, 0, 5, 5])])))
        zf.writestr("Validation/라벨/B_002.json",
                    json.dumps(_label("B_002.jpg", [(0, [10, 10, 80, 80])], colony="002")))
        zf.writestr("Validation/라벨/B_003.json",
                    json.dumps(_label("B_003.jpg", [(0, [10, 10, 80, 80])])))  # 사진 없음
        zf.writestr("Validation/라벨/broken.json", "{not json")
    with zipfile.ZipFile(image_zip, "w") as zf:
        zf.writestr("Validation/원천/B_001.jpg", _jpg_bytes((255, 0, 0)))
        zf.writestr("Validation/원천/B_002.jpg", _jpg_bytes((0, 255, 0)))
    return label_zip, image_zip


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_build_image_index_uses_basename(tmp_path):
    _, image_zip = _make_zips(tmp_path)
    with zipfile.ZipFile(image_zip) as zf:
        assert build_image_index(zf) == {
            "B_001.jpg": "Validation/원천/B_001.jpg",
            "B_002.jpg": "Validation/원천/B_002.jpg",
        }


def test_run_crop_writes_crops_records_and_skips(tmp_path):
    label_zip, image_zip = _make_zips(tmp_path)
    root = tmp_path / "data"
    stats = run_crop(label_zip, image_zip, root)

    assert stats.crops == 3
    records = _read_csv(root / "splits" / "crop_records.csv")
    assert {r["crop_path"] for r in records} == {
        "crops/성충_정상/B_001_000.jpg",
        "crops/성충_날개불구바이러스감염증/B_001_001.jpg",
        "crops/유충_정상/B_002_000.jpg",
    }
    assert {r["colony_id"] for r in records if r["photo_id"] == "B_002"} == {"002"}
    for r in records:
        with Image.open(root / r["crop_path"]) as im:
            assert im.size == (128, 128)

    reasons = sorted(r["reason"] for r in _read_csv(root / "reports" / "crop_skipped.csv"))
    assert reasons == ["bad_json", "no_image", "small_box"]


def test_run_crop_resume_does_not_duplicate(tmp_path):
    label_zip, image_zip = _make_zips(tmp_path)
    root = tmp_path / "data"
    run_crop(label_zip, image_zip, root, limit=1)
    assert len(_read_csv(root / "splits" / "crop_records.csv")) == 2  # B_001만
    run_crop(label_zip, image_zip, root)
    records = _read_csv(root / "splits" / "crop_records.csv")
    assert len(records) == 3
    assert len({r["crop_path"] for r in records}) == 3
