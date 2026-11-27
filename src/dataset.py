"""crop 이미지를 읽는 PyTorch Dataset과 이미지 변환."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.config import CLASS_TO_IDX, NUM_CLASSES

INPUT_SIZE = 112
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PadToSquare:
    """긴 변에 맞춰 검정 여백을 넣어 정사각형으로 만든다(predict에서 임의 크기 입력용)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        side = max(img.size)
        return ImageOps.pad(img, (side, side), color=(0, 0, 0))


def build_transforms(train: bool, size: int = INPUT_SIZE) -> T.Compose:
    """이미지를 모델 입력으로 바꾸는 순서를 만든다.

    공통: 정사각형 만들기 -> 크기 맞추기 -> 숫자 텐서로 -> ImageNet 평균/표준편차로 정규화.
    train일 때만 뒤집기·회전·밝기 조절을 넣어, 같은 사진을 조금씩 다르게 보여 주며 공부시킨다.
    """
    ops: list = [PadToSquare(), T.Resize((size, size))]
    if train:
        ops += [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


class BeeCropDataset(Dataset):
    """한 세트의 CSV(예: splits/train.csv)에 적힌 crop 이미지와 정답 번호를 하나씩 꺼내 준다."""

    def __init__(self, csv_path: Path, data_root: Path, transform=None, limit: int | None = None):
        df = pd.read_csv(csv_path, dtype=str)  # 모든 열을 글자로 읽는다(번호가 숫자로 바뀌지 않게)
        if limit is not None and limit < len(df):
            # 연기 테스트용: 일부만 무작위로 뽑는다(항상 같은 결과가 나오게 42로 고정)
            df = df.sample(n=limit, random_state=42).reset_index(drop=True)
        self.data_root = Path(data_root)
        # 이미지 경로 목록과 정답 번호 목록(같은 순서)
        self.paths: list[str] = df["crop_path"].tolist()
        self.labels: list[int] = [CLASS_TO_IDX[c] for c in df["class_name"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        """i번째 (이미지 텐서, 정답 번호)를 돌려준다. 이미지는 이때 파일에서 읽는다."""
        with Image.open(self.data_root / self.paths[i]) as im:
            img = im.convert("RGB")
        x = self.transform(img) if self.transform is not None else T.functional.to_tensor(img)
        return x, self.labels[i]


def class_weights(labels: list[int], num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """w_c = N / (K * n_c). 데이터에 없는 클래스는 0."""
    counts = torch.bincount(torch.as_tensor(labels, dtype=torch.long), minlength=num_classes).float()
    weights = torch.zeros(num_classes)
    present = counts > 0
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights
