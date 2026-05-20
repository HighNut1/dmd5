from __future__ import annotations

from pathlib import Path


STANDARD_RGB_DATASET = r'''from __future__ import annotations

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
'''


OFG_PRIOR_DATASET = r'''from __future__ import annotations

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
'''


SSL_PAIR_DATASET = r'''from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def _augment(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = random.uniform(0.85, 1.0)
    crop_w, crop_h = max(1, int(w * scale)), max(1, int(h * scale))
    left = random.randint(0, w - crop_w)
    top = random.randint(0, h - crop_h)
    img = img.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), Image.BICUBIC)
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0, 1.2)))
    if random.random() < 0.5:
        img = img.rotate(random.uniform(-8, 8), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if random.random() < 0.5:
        arr = np.clip(arr + np.random.normal(0.0, random.uniform(0.0, 0.04), arr.shape), 0.0, 1.0)
    if random.random() < 0.5:
        cut = int(min(w, h) * random.uniform(0.04, 0.12))
        if cut > 0:
            x = random.randint(0, w - cut)
            y = random.randint(0, h - cut)
            arr[y : y + cut, x : x + cut] = 1.0
    return Image.fromarray((arr * 255).astype(np.uint8))


class SSLPairDataset(Dataset):
    """Manifest-backed SSL dataset. Priors are disabled for augmented views by default."""

    def __init__(self, manifest_csv: str | Path, use_prior: bool = False):
        if use_prior:
            raise ValueError("SSL augmented views require recomputing priors after augmentation or joint image+prior transforms.")
        with open(manifest_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.rows = [r for r in rows if r.get("standard_image_path")]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        row = self.rows[idx]
        with Image.open(row["standard_image_path"]) as img:
            base = img.convert("RGB")
        return _to_tensor(_augment(base)), _to_tensor(_augment(base)), dict(row)
'''


def export_adapters(adapters_dir: Path) -> dict[str, str]:
    adapters_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "standard_rgb_dataset.py": STANDARD_RGB_DATASET,
        "ofg_prior_dataset.py": OFG_PRIOR_DATASET,
        "ssl_pair_dataset.py": SSL_PAIR_DATASET,
    }
    paths: dict[str, str] = {}
    for name, content in files.items():
        path = adapters_dir / name
        path.write_text(content, encoding="utf-8")
        paths[name] = str(path)
    return paths

