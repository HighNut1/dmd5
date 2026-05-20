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


class OFGPriorDataset(Dataset):
    """Manifest-backed OFG dataset returning image, orientation/quality priors, label, metadata."""

    def __init__(self, manifest_csv: str | Path, require_prior: bool = True):
        with open(manifest_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.rows = [r for r in rows if r.get("standard_image_path")]
        if require_prior:
            self.rows = [r for r in self.rows if r.get("prior_npz_path")]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = _image_tensor(row["standard_image_path"])
        with np.load(row["prior_npz_path"], allow_pickle=False) as npz:
            ori_sin = torch.from_numpy(np.asarray(npz["ori_sin"], dtype=np.float32)).unsqueeze(0)
            ori_cos = torch.from_numpy(np.asarray(npz["ori_cos"], dtype=np.float32)).unsqueeze(0)
            quality = torch.from_numpy(np.asarray(npz["quality"], dtype=np.float32)).unsqueeze(0)
        label = int(float(row.get("global_label_int", -1)))
        metadata = dict(row)
        if label < 0:
            metadata["ssl_only"] = "true"
        return image, ori_sin, ori_cos, quality, label, metadata
