from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from metric_utils import load_embedding_npz


TRAIN_DIR = Path("/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train")
TEST_DIR = Path("/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test")
BASELINE_TRAIN_NPZ = Path(
    "/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/"
    "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz"
)
BASELINE_TEST_NPZ = Path(
    "/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/"
    "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz"
)

_CANONICAL_CACHE: dict[str, dict[str, Any]] = {}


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


def parse_variant(path: str | Path) -> str:
    parts = Path(path).stem.split("_")
    return "_".join(parts[2:]) if len(parts) > 2 else ""


def _load_canonical_split(split_name: str) -> dict[str, Any]:
    cache_key = str(split_name)
    if cache_key in _CANONICAL_CACHE:
        return _CANONICAL_CACHE[cache_key]
    split = load_embedding_npz(BASELINE_TRAIN_NPZ if split_name == "train" else BASELINE_TEST_NPZ, split_name)
    if split.embeddings is None or split.paths is None or split.user_ids is None:
        raise ValueError(f"baseline canonical {split_name} split could not be loaded")
    order_ids = split.order_ids if split.order_ids is not None else np.asarray([parse_order_id(path) for path in split.paths.tolist()], dtype=np.int64)
    labels: list[int] = []
    with np.load(BASELINE_TRAIN_NPZ if split_name == "train" else BASELINE_TEST_NPZ, allow_pickle=False) as data:
        if "labels" in data.files:
            labels = [int(item) for item in np.asarray(data["labels"]).tolist()]
    if not labels:
        labels = [int(user_id) - 1 for user_id in split.user_ids.tolist()]
    payload = {
        "paths": [str(path) for path in split.paths.tolist()],
        "user_ids": [str(user_id) for user_id in split.user_ids.tolist()],
        "order_ids": [int(order_id) for order_id in np.asarray(order_ids).tolist()],
        "variants": [parse_variant(path) for path in split.paths.tolist()],
        "labels": labels,
    }
    _CANONICAL_CACHE[cache_key] = payload
    return payload


class CanonicalFingerprintDataset(Dataset):
    def __init__(
        self,
        image_paths: list[str],
        label_map: dict[str, int] | None,
        *,
        labels: list[int] | None = None,
        user_ids: list[str] | None = None,
        order_ids: list[int] | None = None,
        variants: list[str] | None = None,
        transform=None,
    ) -> None:
        self.image_paths = [str(path) for path in image_paths]
        self.user_ids = [str(item) for item in (user_ids or [parse_user_id(path) for path in self.image_paths])]
        self.order_ids = [int(item) for item in (order_ids or [parse_order_id(path) for path in self.image_paths])]
        self.variants = [str(item) for item in (variants or [parse_variant(path) for path in self.image_paths])]
        self.label_map = {} if label_map is None else dict(label_map)
        self.labels = [int(item) for item in labels] if labels is not None else [int(self.label_map.get(user_id, -1)) for user_id in self.user_ids]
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
    train_dataset: CanonicalFingerprintDataset
    val_dataset: CanonicalFingerprintDataset
    full_train_dataset: CanonicalFingerprintDataset
    test_dataset: CanonicalFingerprintDataset
    train_user_ids: list[str]
    test_user_ids: list[str]
    checkpoint_num_classes: int


def build_dataset_bundle(*, checkpoint_num_classes: int, val_per_user: int = 0) -> DatasetBundle:
    _ = val_per_user
    train_split = _load_canonical_split("train")
    test_split = _load_canonical_split("test")
    train_user_ids = sorted(set(train_split["user_ids"]))
    test_user_ids = sorted(set(test_split["user_ids"]))
    train_label_max = max(train_split["labels"]) if train_split["labels"] else -1
    test_label_max = max(test_split["labels"]) if test_split["labels"] else -1
    if int(checkpoint_num_classes) <= max(train_label_max, test_label_max):
        raise ValueError(
            f"aligned checkpoint classes smaller than canonical labels: checkpoint={checkpoint_num_classes}, max_label={max(train_label_max, test_label_max)}"
        )
    transform = build_transform()
    full_train_dataset = CanonicalFingerprintDataset(
        train_split["paths"],
        None,
        labels=train_split["labels"],
        user_ids=train_split["user_ids"],
        order_ids=train_split["order_ids"],
        variants=train_split["variants"],
        transform=transform,
    )
    test_dataset = CanonicalFingerprintDataset(
        test_split["paths"],
        None,
        labels=test_split["labels"],
        user_ids=test_split["user_ids"],
        order_ids=test_split["order_ids"],
        variants=test_split["variants"],
        transform=transform,
    )
    return DatasetBundle(
        train_dataset=full_train_dataset,
        val_dataset=full_train_dataset,
        full_train_dataset=full_train_dataset,
        test_dataset=test_dataset,
        train_user_ids=train_user_ids,
        test_user_ids=test_user_ids,
        checkpoint_num_classes=int(checkpoint_num_classes),
    )


def build_sequential_loader(dataset: Dataset, *, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), drop_last=False)


def canonical_path_rows(split_name: str) -> list[dict[str, Any]]:
    split = _load_canonical_split(split_name)
    return [
        {
            "split": str(split_name),
            "index": int(index),
            "image_path": str(path),
            "user_id": str(user_id),
            "order_id": int(order_id),
            "variant": str(variant),
        }
        for index, (path, user_id, order_id, variant) in enumerate(
            zip(split["paths"], split["user_ids"], split["order_ids"], split["variants"])
        )
    ]
