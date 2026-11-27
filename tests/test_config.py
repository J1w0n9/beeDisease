from pathlib import Path

from src.config import CLASS_TO_IDX, CLASSES, NUM_CLASSES, PROJECT_ROOT, SPLITS, get_paths


def test_classes_follow_dataset_category_ids():
    assert NUM_CLASSES == 7
    assert CLASSES[0] == "유충_정상"
    assert CLASSES[3] == "유충_부저병"
    assert CLASSES[6] == "성충_날개불구바이러스감염증"
    assert CLASS_TO_IDX["성충_응애"] == 5
    assert SPLITS == ("train", "val", "test")


def test_default_data_dir_is_inside_project(monkeypatch):
    monkeypatch.delenv("BEE_DATA_DIR", raising=False)
    assert get_paths().root == PROJECT_ROOT / "data"


def test_env_override_and_ensure(monkeypatch, tmp_path):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path))
    paths = get_paths().ensure()
    assert paths.root == Path(tmp_path)
    for d in (paths.raw, paths.crops, paths.splits, paths.models, paths.reports):
        assert d.is_dir()
    assert paths.crops == tmp_path / "crops"


def test_explicit_root_beats_env(monkeypatch, tmp_path):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path / "env"))
    assert get_paths(tmp_path / "explicit").root == tmp_path / "explicit"
