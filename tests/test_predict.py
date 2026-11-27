import csv

import torch
from PIL import Image

from src import predict
from src.config import CLASSES
from src.predict import collect_images, predict_images, sort_into_folders
from src.train import build_model


def _images(tmp_path):
    folder = tmp_path / "in"
    (folder / "sub").mkdir(parents=True)
    Image.new("RGB", (60, 40), (200, 10, 10)).save(folder / "a.jpg")
    Image.new("RGB", (30, 90), (10, 200, 10)).save(folder / "sub" / "a.png")
    (folder / "notes.txt").write_text("이미지 아님", encoding="utf-8")
    (folder / "broken.jpg").write_bytes(b"not an image")
    return folder


def test_collect_images(tmp_path):
    folder = _images(tmp_path)
    names = sorted(p.name for p in collect_images(folder))
    assert names == ["a.jpg", "a.png", "broken.jpg"]
    assert collect_images(folder / "a.jpg") == [folder / "a.jpg"]


def test_predict_images_skips_broken_and_probs_sum_to_one(tmp_path):
    folder = _images(tmp_path)
    model = build_model(pretrained=False).eval()
    results = predict_images(model, collect_images(folder), 112, batch_size=2)
    assert sorted(p.name for p, _, _ in results) == ["a.jpg", "a.png"]
    for _, idx, probs in results:
        assert 0 <= idx < 7
        assert abs(sum(probs) - 1) < 1e-4


def test_sort_into_folders_handles_name_collisions(tmp_path):
    folder = _images(tmp_path)
    results = [(folder / "a.jpg", 2, [0.0] * 7), (folder / "sub" / "a.png", 2, [0.0] * 7),
               (folder / "a.jpg", 2, [0.0] * 7)]
    sort_into_folders(results, tmp_path / "sorted")
    names = sorted(p.name for p in (tmp_path / "sorted" / CLASSES[2]).iterdir())
    assert names == ["a.jpg", "a.png", "a_1.jpg"]


def test_main_writes_csv_and_sorts(tmp_path, monkeypatch):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path / "data"))
    folder = _images(tmp_path)
    model_path = tmp_path / "m.pt"
    torch.save({"model": build_model(pretrained=False).state_dict(), "classes": CLASSES, "input_size": 112},
               model_path)
    out_csv = tmp_path / "pred.csv"
    rc = predict.main([str(folder), "--model", str(model_path), "--out", str(out_csv),
                       "--sort", str(tmp_path / "sorted")])
    assert rc == 0
    with open(out_csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert set(rows[0]) == {"file", "pred_class", *[f"p_{c}" for c in CLASSES]}
    assert sum(1 for _ in (tmp_path / "sorted").rglob("*.*")) == 2
