import pandas as pd
import pytest
from PIL import Image

from src.config import CLASSES


@pytest.fixture
def fake_crops(tmp_path, monkeypatch):
    root = tmp_path / "data"
    rows = []
    per_split = {"train": 4, "val": 2, "test": 2}
    for ci, cls in enumerate(CLASSES):
        (root / "crops" / cls).mkdir(parents=True, exist_ok=True)
        for split, n in per_split.items():
            for k in range(n):
                rel = f"crops/{cls}/{split}_{k}.jpg"
                Image.new("RGB", (32, 24), (ci * 35, 255 - ci * 30, k * 40)).save(root / rel)
                rows.append({"crop_path": rel, "class_name": cls, "photo_id": f"{cls}_{split}_{k}",
                             "colony_id": "001", "split": split})
    (root / "splits").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for split in per_split:
        df[df["split"] == split].to_csv(root / "splits" / f"{split}.csv", index=False, encoding="utf-8")
    monkeypatch.setenv("BEE_DATA_DIR", str(root))
    return root
