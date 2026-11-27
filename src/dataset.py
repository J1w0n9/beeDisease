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
        df = pd.read_csv(csv_path, dtype=str)
        if limit is not None and limit < len(df):
            # 연기 테스트용: 일부만 무작위로 뽑는다(항상 같은 결과가 나오게 42로 고정)
            df = df.sample(n=limit, random_state=42).reset_index(drop=True)
        self.data_root = Path(data_root)
        self.paths: list[str] = df["crop_path"].tolist()
        self.labels: list[int] = [CLASS_TO_IDX[c] for c in df["class_name"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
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
