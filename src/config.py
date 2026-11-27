"""프로젝트 공통 설정: 클래스 목록과 데이터 경로."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 순서 = AI Hub 데이터셋의 category id (0~6)
CLASSES: list[str] = [
    "유충_정상",
    "유충_응애",
    "유충_석고병",
    "유충_부저병",
    "성충_정상",
    "성충_응애",
    "성충_날개불구바이러스감염증",
]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def crops(self) -> Path:
        return self.root / "crops"

    @property
    def splits(self) -> Path:
        return self.root / "splits"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> "DataPaths":
        for d in (self.raw, self.crops, self.splits, self.models, self.reports):
            d.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(root: str | Path | None = None) -> DataPaths:
    if root is None:
        root = os.environ.get("BEE_DATA_DIR") or (PROJECT_ROOT / "data")
    return DataPaths(Path(root))
