import csv

import torch

from src import train
from src.train import (
    append_scoreboard,
    build_model,
    disease_recall_mean,
    load_trained_model,
    phase_for_epoch,
    set_backbone_trainable,
)

FAST = ["--epochs-head", "1", "--epochs-finetune", "1", "--batch-size", "8",
        "--workers", "0", "--no-pretrained"]


def test_build_model_outputs_7_classes():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 112, 112)).shape == (2, 7)


def test_set_backbone_trainable():
    model = build_model(pretrained=False)
    set_backbone_trainable(model, False)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.features.parameters())


def test_phase_for_epoch():
    assert [phase_for_epoch(e, 2) for e in range(4)] == ["head", "head", "finetune", "finetune"]


def test_disease_recall_mean_ignores_normal_classes():
    names = ["유충_정상", "유충_응애", "성충_정상", "성충_응애"]
    # 질병: 유충_응애(1) 재현율 1/2, 성충_응애(3) 재현율 1/1 → 평균 0.75. 정상 클래스는 계산에서 뺀다.
    y_true = [0, 0, 1, 1, 3, 2]
    y_pred = [1, 1, 1, 0, 3, 3]
    assert abs(disease_recall_mean(y_true, y_pred, names) - 0.75) < 1e-9
    assert disease_recall_mean([0, 2], [0, 2], names) == 0.0  # 질병이 하나도 없으면 0


def test_append_scoreboard_writes_header_once(tmp_path):
    path = tmp_path / "scoreboard.csv"
    append_scoreboard(path, {"stage": "val", "model": "m", "disease_recall": 0.5})
    append_scoreboard(path, {"stage": "test", "model": "m", "disease_recall": 0.4})
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["stage"] for r in rows] == ["val", "test"]
    assert rows[0]["timestamp"] != ""
    assert list(rows[0]) == train.SCOREBOARD_FIELDS


def _log_rows(root):
    with open(root / "reports" / "train_log.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_main_trains_saves_resumes_and_never_opens_test(fake_crops):
    (fake_crops / "splits" / "test.csv").unlink()  # test.csv가 없어도 학습은 돌아가야 한다
    assert train.main(FAST) == 0
    assert (fake_crops / "models" / "best.pt").exists()
    assert (fake_crops / "models" / "last.pt").exists()
    rows = _log_rows(fake_crops)
    assert [r["phase"] for r in rows] == ["head", "finetune"]
    assert "val_disease_recall" in rows[0]

    resumed = FAST.copy()
    resumed[resumed.index("--epochs-finetune") + 1] = "2"
    assert train.main(resumed + ["--resume"]) == 0
    rows = _log_rows(fake_crops)
    assert [r["epoch"] for r in rows] == ["0", "1", "2"]

    with open(fake_crops / "scoreboard.csv", encoding="utf-8-sig", newline="") as f:
        board = list(csv.DictReader(f))
    assert [r["stage"] for r in board] == ["val", "val"]  # 학습 두 번 → 두 줄

    model, size = load_trained_model(fake_crops / "models" / "best.pt")
    assert size == 112
    assert not model.training


def test_main_without_splits_returns_1(tmp_path, monkeypatch):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path))
    assert train.main(FAST) == 1


def test_disease_classes_present_counts_only_seen_diseases():
    names = ["유충_정상", "유충_응애", "성충_정상", "성충_응애"]
    assert train.disease_classes_present([0, 1, 1, 2], names) == ["유충_응애"]
    assert train.disease_classes_present([0, 2], names) == []
