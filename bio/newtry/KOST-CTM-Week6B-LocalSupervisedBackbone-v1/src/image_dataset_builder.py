"""Torch datasets for Week6B image training/export."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _read_image(path: str, size: int, augment: bool = False) -> torch.Tensor:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if augment:
        if np.random.rand() < 0.5:
            alpha = float(np.random.uniform(0.85, 1.15))
            beta = float(np.random.uniform(-12, 12))
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if np.random.rand() < 0.2:
            k = int(np.random.choice([3, 5]))
            img = cv2.GaussianBlur(img, (k, k), 0)
    arr = img.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr3 = np.repeat(arr[None, :, :], 3, axis=0)
    return torch.from_numpy(arr3)


class Week6BImageDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], image_size: int, augment: bool = False) -> None:
        self.rows = rows
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        return {
            "image": _read_image(row["path"], self.image_size, self.augment),
            "label": torch.tensor(int(row.get("label", -1)), dtype=torch.long),
            "domain": torch.tensor(int(row.get("domain", 1)), dtype=torch.long),
            "path": row["rel_path"],
            "finger_id": row.get("finger_id", row.get("finger_key", "")),
            "split": row.get("split", ""),
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "domain": torch.stack([b["domain"] for b in batch], dim=0),
        "path": [b["path"] for b in batch],
        "finger_id": [b["finger_id"] for b in batch],
        "split": [b["split"] for b in batch],
    }


def build_datasets(data_manifest: dict[str, Any], config: dict[str, Any]) -> tuple[Week6BImageDataset, Week6BImageDataset]:
    size = int(config.get("training", {}).get("image_size", 96))
    return (
        Week6BImageDataset(data_manifest["train_rows"], size, augment=True),
        Week6BImageDataset(data_manifest["db1_export_rows"], size, augment=False),
    )

