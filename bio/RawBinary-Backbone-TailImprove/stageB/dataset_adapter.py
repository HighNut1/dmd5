from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


TRAIN_DIR = Path("/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train")
TEST_DIR = Path("/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test")


def build_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def parse_user_id(path: str | Path) -> str:
    return Path(path).name.split("_")[0]


def parse_order_id(path: str | Path) -> int:
    parts = Path(path).stem.split("_")
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return 0


class FingerprintPathDataset(Dataset):
    def __init__(self, image_paths: list[str], label_map: dict[str, int], *, transform=None) -> None:
        self.image_paths = [str(path) for path in image_paths]
        self.user_ids = [parse_user_id(path) for path in self.image_paths]
        self.order_ids = [parse_order_id(path) for path in self.image_paths]
        self.label_map = dict(label_map)
        self.labels = [int(self.label_map.get(user_id, -1)) for user_id in self.user_ids]
        self.transform = transform or build_transform()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        return tensor, int(self.labels[index]), str(self.user_ids[index]), str(path)


@dataclass
class DatasetBundle:
    train_dataset: FingerprintPathDataset
    val_dataset: FingerprintPathDataset
    full_train_dataset: FingerprintPathDataset
    test_dataset: FingerprintPathDataset
    train_user_ids: list[str]
    test_user_ids: list[str]
    checkpoint_num_classes: int


def _sorted_paths(root: Path) -> list[str]:
    return [str(path) for path in sorted(root.glob("*.bmp"))]


def _train_label_map() -> dict[str, int]:
    user_ids = sorted({parse_user_id(path) for path in _sorted_paths(TRAIN_DIR)})
    return {user_id: idx for idx, user_id in enumerate(user_ids)}


def _test_label_map() -> dict[str, int]:
    user_ids = sorted({parse_user_id(path) for path in _sorted_paths(TEST_DIR)})
    return {user_id: idx for idx, user_id in enumerate(user_ids)}


def build_dataset_bundle(*, checkpoint_num_classes: int, val_per_user: int = 8) -> DatasetBundle:
    train_label_map = _train_label_map()
    if len(train_label_map) < int(checkpoint_num_classes):
        raise ValueError(f"train users {len(train_label_map)} smaller than checkpoint classes {checkpoint_num_classes}")
    selected_train_users = sorted(train_label_map.keys())[: int(checkpoint_num_classes)]
    selected_label_map = {user_id: idx for idx, user_id in enumerate(selected_train_users)}
    grouped_train_paths: dict[str, list[str]] = {user_id: [] for user_id in selected_train_users}
    for path in _sorted_paths(TRAIN_DIR):
        user_id = parse_user_id(path)
        if user_id in grouped_train_paths:
            grouped_train_paths[user_id].append(str(path))

    train_paths: list[str] = []
    val_paths: list[str] = []
    full_train_paths: list[str] = []
    for user_id in selected_train_users:
        user_paths = sorted(grouped_train_paths[user_id], key=lambda item: (parse_order_id(item), Path(item).name))
        full_train_paths.extend(user_paths)
        cutoff = max(1, min(int(val_per_user), len(user_paths) - 1))
        train_paths.extend(user_paths[:-cutoff])
        val_paths.extend(user_paths[-cutoff:])

    test_label_map = _test_label_map()
    test_paths = _sorted_paths(TEST_DIR)

    transform = build_transform()
    return DatasetBundle(
        train_dataset=FingerprintPathDataset(train_paths, selected_label_map, transform=transform),
        val_dataset=FingerprintPathDataset(val_paths, selected_label_map, transform=transform),
        full_train_dataset=FingerprintPathDataset(full_train_paths, selected_label_map, transform=transform),
        test_dataset=FingerprintPathDataset(test_paths, test_label_map, transform=transform),
        train_user_ids=selected_train_users,
        test_user_ids=sorted(test_label_map.keys()),
        checkpoint_num_classes=int(checkpoint_num_classes),
    )


def build_sequential_loader(dataset: Dataset, *, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), drop_last=False)
