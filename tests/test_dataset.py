import torch
from PIL import Image

from src.dataset import BeeCropDataset, PadToSquare, build_transforms, class_weights


def test_pad_to_square():
    out = PadToSquare()(Image.new("RGB", (40, 10)))
    assert out.size == (40, 40)


def test_dataset_reads_one_split_file_and_returns_tensors(fake_crops):
    ds = BeeCropDataset(fake_crops / "splits" / "train.csv", fake_crops, build_transforms(True))
    assert len(ds) == 7 * 4
    x, y = ds[0]
    assert x.shape == (3, 112, 112)
    assert isinstance(y, int) and 0 <= y < 7
    val = BeeCropDataset(fake_crops / "splits" / "val.csv", fake_crops, build_transforms(False))
    assert len(val) == 7 * 2


def test_dataset_limit(fake_crops):
    ds = BeeCropDataset(fake_crops / "splits" / "train.csv", fake_crops, build_transforms(False), limit=5)
    assert len(ds) == 5


def test_eval_transform_is_deterministic():
    img = Image.new("RGB", (50, 30), (10, 200, 30))
    tf = build_transforms(False)
    assert torch.equal(tf(img), tf(img))


def test_class_weights_inverse_frequency():
    w = class_weights([0, 0, 0, 1], num_classes=3)
    assert w[2] == 0
    assert torch.isclose(w[1], 3 * w[0])
    assert torch.isclose(w[0] * 3 + w[1] * 1, torch.tensor(4.0))
