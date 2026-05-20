from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _image_tensor(path: str) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


class StandardRGBDataset(Dataset):
    """Manifest-backed RGB dataset for RawBinary/CTM/Final-D4 style experiments."""

    def __init__(self, manifest_csv: str | Path, require_label: bool = True):
        with open(manifest_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.rows = [r for r in rows if r.get("standard_image_path")]
        if require_label:
            self.rows = [r for r in self.rows if int(float(r.get("global_label_int", -1))) >= 0]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, dict[str, Any]]:
        row = self.rows[idx]
        image = _image_tensor(row["standard_image_path"])
        label = int(float(row.get("global_label_int", -1)))
        metadata = dict(row)
        return image, label, metadata
