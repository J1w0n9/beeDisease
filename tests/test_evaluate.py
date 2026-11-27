import csv
import json

import torch

from src import evaluate
from src.config import CLASSES
from src.evaluate import compute_metrics
from src.train import build_model


def test_compute_metrics_known_values():
    names = ["유충_정상", "유충_응애", "유충_석고병"]
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1], class_names=names)
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    a, b, c = m["per_class"]
    assert a["recall"] == 0.5 and a["precision"] == 1.0
    assert b["recall"] == 1.0 and c["support"] == 0
    # macro F1은 실제로 나온 클래스(0, 1)만 평균: (0.6667 + 0.8) / 2
    assert abs(m["macro_f1"] - (2 / 3 + 0.8) / 2) < 1e-6
    # 질병 재현율 평균: 정상(0) 제외, 정답에 나온 질병은 유충_응애(1)뿐 → 1.0
    assert m["disease_recall"] == 1.0


def _save_random_checkpoint(root):
    (root / "models").mkdir(parents=True, exist_ok=True)
    model = build_model(pretrained=False)
    torch.save({"model": model.state_dict(), "classes": CLASSES, "input_size": 112, "epoch": 0, "val": {}},
               root / "models" / "best.pt")


def test_main_writes_reports_once(fake_crops):
    _save_random_checkpoint(fake_crops)
    assert evaluate.main(["--batch-size", "8"]) == 0
    reports = fake_crops / "reports"
    for name in ("test_metrics.json", "test_per_class.csv", "confusion_matrix.csv", "confusion_matrix.png"):
        assert (reports / name).exists(), name
    metrics = json.loads((reports / "test_metrics.json").read_text(encoding="utf-8"))
    assert sum(r["support"] for r in metrics["per_class"]) == 7 * 2
    assert 0.0 <= metrics["disease_recall"] <= 1.0
    with open(fake_crops / "scoreboard.csv", encoding="utf-8-sig", newline="") as f:
        board = list(csv.DictReader(f))
    assert [r["stage"] for r in board] == ["test"]

    assert evaluate.main(["--batch-size", "8"]) == 1  # test는 한 번만
    assert evaluate.main(["--batch-size", "8", "--force"]) == 0


def test_main_without_model_returns_1(fake_crops):
    assert evaluate.main([]) == 1


def test_main_png_failure_still_writes_lock(fake_crops, monkeypatch, capsys):
    _save_random_checkpoint(fake_crops)

    def boom(*a, **k):
        raise RuntimeError("font missing")

    monkeypatch.setattr(evaluate, "save_confusion_png", boom)
    assert evaluate.main(["--batch-size", "8"]) == 0
    assert (fake_crops / "reports" / "test_metrics.json").exists()
    assert not (fake_crops / "reports" / "confusion_matrix.png").exists()
    out = capsys.readouterr()
    assert "경고" in out.out + out.err
    assert "질병 클래스" in out.out  # 평균에 들어간 질병 클래스 수


def test_main_lock_not_written_if_scoreboard_fails(fake_crops, monkeypatch):
    _save_random_checkpoint(fake_crops)

    def boom(*a, **k):
        raise OSError("scoreboard locked")

    monkeypatch.setattr(evaluate, "append_scoreboard", boom)
    try:
        evaluate.main(["--batch-size", "8"])
    except OSError:
        pass
    assert not (fake_crops / "reports" / "test_metrics.json").exists()  # 잠금은 맨 마지막에
