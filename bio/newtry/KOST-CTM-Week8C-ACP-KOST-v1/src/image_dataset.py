"""Image dataset for Week8C."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import assert_no_db2_path


class FingerprintRowsDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], image_size: int, augment: bool = False) -> None:
        self.rows = rows
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        path = Path(row["path"])
        assert_no_db2_path(path)
        img = Image.open(path).convert("L").resize((self.image_size, self.image_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr)[None, :, :].repeat(3, 1, 1)
        x = (x - 0.5) / 0.5
        return {
            "image": x,
            "label": int(row.get("label", -1)),
            "domain": int(row.get("domain", 0)),
            "path": str(path),
            "finger_id": row.get("finger_id", ""),
            "split": row.get("split", ""),
        }


def collate_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([i["image"] for i in items], dim=0),
        "label": torch.tensor([i["label"] for i in items], dtype=torch.long),
        "domain": torch.tensor([i["domain"] for i in items], dtype=torch.long),
        "path": [i["path"] for i in items],
        "finger_id": [i["finger_id"] for i in items],
        "split": [i["split"] for i in items],
    }
