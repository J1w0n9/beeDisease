"""MobileNetV3-Small을 CPU에서 2단계로 미세조정한다.

1단계(head): 이미 똑똑한 앞부분(백본)은 그대로 두고, 마지막 판단 부분(분류층)만 학습한다.
2단계(finetune): 전체를 아주 조금씩(낮은 학습률) 고친다.
가장 중요하게 보는 점수는 '질병 재현율 평균'이다(병든 벌을 놓치지 않는 비율).
이 점수가 patience번 연속 오르지 않으면 멈춘다.
이 파일은 train.csv, val.csv만 연다. test.csv는 최종 판정 전까지 열지 않는다.

실행(백그라운드 권장): .venv\\Scripts\\python -m src.train [--resume]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.config import CLASSES, NUM_CLASSES, get_paths
from src.dataset import INPUT_SIZE, BeeCropDataset, build_transforms, class_weights

SEED = 42
MODEL_NAME = "mobilenet_v3_small"
LOG_FIELDS = ["epoch", "phase", "train_loss", "val_loss", "val_acc", "val_macro_f1", "val_disease_recall", "seconds"]
SCOREBOARD_FIELDS = ["timestamp", "stage", "model", "input_size", "epochs_run", "best_epoch",
                     "accuracy", "macro_f1", "disease_recall", "note"]


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for p in model.features.parameters():
        p.requires_grad = trainable


def phase_for_epoch(epoch: int, epochs_head: int) -> str:
    return "head" if epoch < epochs_head else "finetune"


def _make_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)


def train_one_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def disease_classes_present(y_true: list[int], class_names: list[str] = CLASSES) -> list[str]:
    """질병 재현율 평균에 실제로 들어가는 질병 클래스 이름들(정답에 한 번이라도 나온 질병)."""
    seen = set(y_true)
    return [n for i, n in enumerate(class_names) if not n.endswith("_정상") and i in seen]


def disease_recall_mean(y_true: list[int], y_pred: list[int], class_names: list[str] = CLASSES) -> float:
    """질병 클래스마다 '실제 그 질병인 것 중 맞힌 비율(재현율)'을 구해 평균 낸다.

    이름이 '_정상'으로 끝나는 클래스는 뺀다. 정답에 한 번도 안 나온 질병도 뺀다.
    """
    recalls = []
    for idx, name in enumerate(class_names):
        if name.endswith("_정상"):
            continue
        total = sum(1 for t in y_true if t == idx)
        if total == 0:
            continue
        hit = sum(1 for t, p in zip(y_true, y_pred) if t == idx and p == idx)
        recalls.append(hit / total)
    return sum(recalls) / len(recalls) if recalls else 0.0


@torch.no_grad()
def evaluate_loader(model, loader, criterion) -> dict:
    model.eval()
    total = 0.0
    ys: list[int] = []
    preds: list[int] = []
    for x, y in loader:
        out = model(x)
        total += criterion(out, y).item() * len(y)
        ys += y.tolist()
        preds += out.argmax(1).tolist()
    n = max(len(ys), 1)
    acc = sum(int(a == b) for a, b in zip(ys, preds)) / n
    f1 = f1_score(ys, preds, labels=sorted(set(ys)), average="macro", zero_division=0) if ys else 0.0
    return {"loss": total / n, "acc": acc, "macro_f1": float(f1), "disease_recall": disease_recall_mean(ys, preds)}


def append_scoreboard(path: Path, row: dict) -> None:
    """scoreboard.csv에 결과 한 줄을 덧붙인다. 파일이 없으면 제목 줄부터 쓴다."""
    is_new = not path.exists() or path.stat().st_size == 0
    full = {"timestamp": datetime.now().isoformat(timespec="seconds"), **row}
    with open(path, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCOREBOARD_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: full.get(k, "") for k in SCOREBOARD_FIELDS})


def load_trained_model(path: Path) -> tuple[nn.Module, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, int(ckpt.get("input_size", INPUT_SIZE))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="꿀벌 질병 분류기 학습(CPU)")
    ap.add_argument("--epochs-head", type=int, default=3)
    ap.add_argument("--epochs-finetune", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--input-size", type=int, default=INPUT_SIZE)
    ap.add_argument("--limit", type=int, default=None, help="세트당 사용할 crop 수(연기 테스트용)")
    ap.add_argument("--resume", action="store_true", help="models/last.pt에서 이어서 학습")
    ap.add_argument("--no-pretrained", action="store_true", help="사전학습 가중치 없이(테스트용)")
    args = ap.parse_args(argv)

    torch.manual_seed(SEED)
    paths = get_paths().ensure()
    train_csv, val_csv = paths.splits / "train.csv", paths.splits / "val.csv"
    for p in (train_csv, val_csv):
        if not p.exists():
            print(f"[오류] {p} 이(가) 없습니다. 먼저 python -m src.split 을 실행하세요.", file=sys.stderr)
            return 1

    train_ds = BeeCropDataset(train_csv, paths.root, build_transforms(True, args.input_size), args.limit)
    val_ds = BeeCropDataset(val_csv, paths.root, build_transforms(False, args.input_size), args.limit)
    if len(train_ds) == 0 or len(val_ds) == 0:
        print("[오류] train 또는 val 세트가 비어 있습니다.", file=sys.stderr)
        return 1
    loader_kw = {"batch_size": args.batch_size, "num_workers": args.workers,
                 "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(pretrained=not args.no_pretrained)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_ds.labels))
    val_criterion = nn.CrossEntropyLoss()

    last_path, best_path = paths.models / "last.pt", paths.models / "best.pt"
    start_epoch, best_score, no_improve = 0, -1.0, 0
    resume_state = None
    if args.resume and last_path.exists():
        resume_state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_state["model"])
        start_epoch = resume_state["epoch"] + 1
        best_score = resume_state["best_score"]
        no_improve = resume_state["no_improve"]
        print(f"[이어하기] epoch {start_epoch}부터, 지금까지 최고 val 질병 재현율 평균 {best_score:.4f}")

    total_epochs = args.epochs_head + args.epochs_finetune
    log_path = paths.reports / "train_log.csv"
    append_log = args.resume and log_path.exists()
    optimizer = None
    current_phase = None
    epochs_run = start_epoch  # 지금까지 끝낸 epoch 수(이어하기면 이전 학습분 포함)
    print(f"train {len(train_ds)}개, val {len(val_ds)}개, 총 {total_epochs} epoch")
    n_dis = len(disease_classes_present(val_ds.labels))
    print(f"val 질병 재현율 평균에 들어가는 질병 클래스: {n_dis}개 (질병은 모두 5개)"
          + ("" if n_dis == 5 else " ⚠ 빠진 질병이 있어 평균이 왜곡될 수 있습니다"))

    with open(log_path, "a" if append_log else "w", newline="", encoding="utf-8") as lf:
        log = csv.writer(lf)
        if not append_log:
            log.writerow(LOG_FIELDS)
        for epoch in range(start_epoch, total_epochs):
            phase = phase_for_epoch(epoch, args.epochs_head)
            if phase != current_phase:
                set_backbone_trainable(model, phase == "finetune")
                optimizer = _make_optimizer(model, args.lr_head if phase == "head" else args.lr_finetune)
                same_phase_resume = resume_state is not None and resume_state.get("phase") == phase
                if same_phase_resume:
                    optimizer.load_state_dict(resume_state["optimizer"])
                elif phase == "finetune":
                    no_improve = 0
                resume_state = None
                current_phase = phase

            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
            val = evaluate_loader(model, val_loader, val_criterion)
            secs = time.time() - t0
            epochs_run = epoch + 1
            log.writerow([epoch, phase, f"{train_loss:.4f}", f"{val['loss']:.4f}", f"{val['acc']:.4f}",
                          f"{val['macro_f1']:.4f}", f"{val['disease_recall']:.4f}", f"{secs:.0f}"])
            lf.flush()
            print(f"epoch {epoch} [{phase}] train_loss {train_loss:.4f} | val 정확도 {val['acc']:.4f} "
                  f"macro F1 {val['macro_f1']:.4f} 질병 재현율 평균 {val['disease_recall']:.4f} | {secs:.0f}초",
                  flush=True)

            # 1순위 지표(질병 재현율 평균)가 지금까지 중 가장 좋으면 best.pt로 저장한다
            if val["disease_recall"] > best_score:
                best_score = val["disease_recall"]
                no_improve = 0
                torch.save({"model": model.state_dict(), "classes": CLASSES, "input_size": args.input_size,
                            "epoch": epoch, "val": val}, best_path)
            elif phase == "finetune":
                no_improve += 1
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "phase": phase, "best_score": best_score, "no_improve": no_improve,
                        "classes": CLASSES, "input_size": args.input_size}, last_path)
            if phase == "finetune" and no_improve >= args.patience:
                print(f"[조기 종료] val 질병 재현율 평균이 {args.patience} epoch 연속 오르지 않았습니다.")
                break

    if best_path.exists():
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        append_scoreboard(paths.root / "scoreboard.csv", {
            "stage": "val", "model": MODEL_NAME, "input_size": args.input_size,
            "epochs_run": epochs_run, "best_epoch": best["epoch"],
            "accuracy": f"{best['val']['acc']:.4f}", "macro_f1": f"{best['val']['macro_f1']:.4f}",
            "disease_recall": f"{best['val']['disease_recall']:.4f}",
            "note": f"train {len(train_ds)}개, val {len(val_ds)}개",
        })
    print(f"[완료] 최고 val 질병 재현율 평균 {best_score:.4f} → {best_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
