import pandas as pd

from src.config import CLASSES
from src import split
from src.split import cap_train, is_balanced, make_splits, split_by_group, summarize, write_split_files


def _balanced_records(n_colonies=20, photos_per_colony=5):
    rows = []
    for c in range(n_colonies):
        for p in range(photos_per_colony):
            pid = f"C{c:02d}_P{p}"
            for cls in CLASSES:
                rows.append({"crop_path": f"crops/{cls}/{pid}.jpg", "class_name": cls,
                             "photo_id": pid, "colony_id": f"{c:03d}"})
    return pd.DataFrame(rows)


def _skewed_records():
    # 성충_응애가 벌통 000에만 있음 → 벌통 단위로는 세트 하나에만 들어감
    rows = []
    for c in range(3):
        for p in range(30):
            pid = f"C{c}_P{p}"
            classes = [cls for cls in CLASSES if cls != "성충_응애"]
            if c == 0:
                classes.append("성충_응애")
            for cls in classes:
                rows.append({"crop_path": f"crops/{cls}/{pid}.jpg", "class_name": cls,
                             "photo_id": pid, "colony_id": f"{c:03d}"})
    return pd.DataFrame(rows)


def test_split_by_group_keeps_groups_together_and_hits_ratio():
    df = _balanced_records()
    df["split"] = split_by_group(df, "colony_id")
    assert (df.groupby("colony_id")["split"].nunique() == 1).all()
    counts = df.groupby("split")["colony_id"].nunique().to_dict()
    assert counts == {"train": 12, "val": 4, "test": 4}
    assert is_balanced(df)


def test_make_splits_uses_colony_when_balanced():
    out, method = make_splits(_balanced_records(), max_per_class=10_000)
    assert method == "colony"
    assert (out.groupby("photo_id")["split"].nunique() == 1).all()


def test_make_splits_falls_back_to_photo_stratified():
    out, method = make_splits(_skewed_records(), max_per_class=10_000)
    assert method == "photo_stratified"
    assert (out.groupby("photo_id")["split"].nunique() == 1).all()
    mite = out[out["class_name"] == "성충_응애"]["split"].value_counts().to_dict()
    assert mite == {"train": 18, "val": 6, "test": 6}


def test_is_balanced_false_when_class_missing_from_a_split():
    df = _balanced_records()
    df["split"] = "train"
    assert not is_balanced(df)


def test_cap_train_only_touches_train():
    df = _balanced_records()
    df["split"] = split_by_group(df, "colony_id")
    capped = cap_train(df, max_per_class=10)
    train_counts = capped[capped["split"] == "train"]["class_name"].value_counts()
    assert (train_counts == 10).all()
    for s in ("val", "test"):
        assert (capped["split"] == s).sum() == (df["split"] == s).sum()
    assert (capped["split"] == "unused").sum() == (df["split"] == "train").sum() - 10 * len(CLASSES)


def test_make_splits_is_deterministic_and_dedupes():
    df = _balanced_records()
    doubled = pd.concat([df, df.head(7)], ignore_index=True)  # 이어하기로 생긴 중복 행
    a, _ = make_splits(doubled, seed=1)
    b, _ = make_splits(doubled, seed=1)
    assert len(a) == len(df)
    assert a["split"].tolist() == b["split"].tolist()


def test_write_split_files_one_file_per_split(tmp_path):
    df = _balanced_records()
    df["split"] = split_by_group(df, "colony_id")
    df = cap_train(df, max_per_class=10)
    out = write_split_files(df, tmp_path / "splits")
    assert set(out) == {"train", "val", "test", "unused"}
    for name, path in out.items():
        assert path == tmp_path / "splits" / f"{name}.csv"
        part = pd.read_csv(path, dtype=str)
        assert (part["split"] == name).all()
    assert sum(len(pd.read_csv(p)) for p in out.values()) == len(df)


def test_make_splits_keeps_rows_with_empty_colony_and_photo_id(tmp_path):
    df = _balanced_records()
    df.loc[df["colony_id"] == "000", "colony_id"] = ""  # 벌통 번호가 빈 줄
    df.loc[df["photo_id"] == "C01_P0", "photo_id"] = ""  # 사진 번호가 빈 줄
    csv_path = tmp_path / "records.csv"
    df.to_csv(csv_path, index=False)
    records = pd.read_csv(csv_path, dtype=str)  # 빈 칸은 NaN으로 읽힌다
    assert records["colony_id"].isna().any()

    out, _ = make_splits(records, max_per_class=10_000)
    assert len(out) == len(df)
    assert out["split"].notna().all()
    files = write_split_files(out, tmp_path / "splits")
    total = sum(len(pd.read_csv(p)) for p in files.values())
    assert total == len(df)
    all_paths = pd.concat([pd.read_csv(p) for p in files.values()])["crop_path"]
    assert all_paths.is_unique


def test_summarize_lists_classes_missing_from_val_or_test():
    df = _balanced_records()
    df["split"] = split_by_group(df, "colony_id")
    ok = summarize(df, "colony")
    assert "빠진 클래스 없음" in ok
    gone = df[~((df["class_name"] == "성충_응애") & (df["split"] == "test"))]
    text = summarize(gone, "photo_stratified")
    assert "⚠ 빠진 클래스" in text and "성충_응애" in text


def _write_records(root):
    rows = []
    for p in range(10):
        for cls in CLASSES:
            rows.append({"crop_path": f"crops/{cls}/P{p}.jpg", "class_name": cls,
                         "photo_id": f"P{p}", "colony_id": f"{p % 5:03d}"})
    (root / "splits").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "splits" / "crop_records.csv", index=False)


def test_main_refuses_resplit_unless_force(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path))
    _write_records(tmp_path)
    assert split.main([]) == 0
    first = (tmp_path / "splits" / "test.csv").read_text(encoding="utf-8")
    assert split.main(["--seed", "7"]) == 1
    assert "--force" in capsys.readouterr().err
    assert (tmp_path / "splits" / "test.csv").read_text(encoding="utf-8") == first  # 그대로
    assert split.main(["--seed", "7", "--force"]) == 0
