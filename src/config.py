"""프로젝트 공통 설정: 클래스 목록과 데이터 경로."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# 프로젝트 맨 위 폴더(이 파일의 두 단계 위)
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
# 클래스 이름 -> 번호 (예: "유충_정상" -> 0). 모델은 번호로 정답을 다룬다
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
# 데이터를 나누는 세 세트: 공부용(train), 중간 점검용(val), 최종 시험용(test)
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DataPaths:
    """데이터 폴더 안의 하위 폴더 위치를 한곳에 모아 둔 것."""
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
        """필요한 폴더가 없으면 만든다(이미 있으면 그대로 둔다)."""
        for d in (self.raw, self.crops, self.splits, self.models, self.reports):
            d.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(root: str | Path | None = None) -> DataPaths:
    """데이터 폴더 위치를 정한다. 우선순위: 직접 준 값 > 환경변수 BEE_DATA_DIR > 프로젝트의 data 폴더."""
    if root is None:
        root = os.environ.get("BEE_DATA_DIR") or (PROJECT_ROOT / "data")
    return DataPaths(Path(root))
