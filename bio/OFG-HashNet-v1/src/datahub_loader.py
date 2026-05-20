from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def image_tensor(path: str) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def prior_tensors(path: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(path, allow_pickle=False) as npz:
        ori_sin = torch.from_numpy(np.asarray(npz["ori_sin"], dtype=np.float32)).unsqueeze(0)
        ori_cos = torch.from_numpy(np.asarray(npz["ori_cos"], dtype=np.float32)).unsqueeze(0)
        quality = torch.from_numpy(np.asarray(npz["quality"], dtype=np.float32)).unsqueeze(0)
        foreground = torch.from_numpy(np.asarray(npz["foreground"], dtype=np.float32)).unsqueeze(0)
    return ori_sin, ori_cos, quality, foreground


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        text = str(value).strip()
        if not text:
            return default
        return int(float(text))
    except (TypeError, ValueError):
        return default


class DataHubRGBDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, label_map: dict[str, int] | None = None, require_label: bool = True):
        self.rows = [row for row in read_csv_rows(Path(manifest_csv)) if row.get("standard_image_path")]
        self.label_map = label_map or {}
        self.require_label = require_label
        if require_label:
            self.rows = [row for row in self.rows if row.get("global_finger_id") in self.label_map]

    def __len__(self) -> int:
        return len(self.rows)

    def label_for(self, row: dict[str, str]) -> int:
        if row.get("global_finger_id") in self.label_map:
            return int(self.label_map[row["global_finger_id"]])
        return -1

    def __getitem__(self, idx: int):
        row = dict(self.rows[idx])
        label = self.label_for(row)
        row["local_label"] = str(label)
        return image_tensor(row["standard_image_path"]), label, row


class DataHubOFGDataset(DataHubRGBDataset):
    def __getitem__(self, idx: int):
        row = dict(self.rows[idx])
        label = self.label_for(row)
        row["local_label"] = str(label)
        image = image_tensor(row["standard_image_path"])
        ori_sin, ori_cos, quality, foreground = prior_tensors(row["prior_npz_path"])
        return image, ori_sin, ori_cos, quality, foreground, label, row


def collate_rgb(batch):
    images, labels, metas = zip(*batch)
    return torch.stack(images, 0), torch.tensor(labels, dtype=torch.long), list(metas)


def collate_ofg(batch):
    images, ori_sin, ori_cos, quality, foreground, labels, metas = zip(*batch)
    return (
        torch.stack(images, 0),
        torch.stack(ori_sin, 0),
        torch.stack(ori_cos, 0),
        torch.stack(quality, 0),
        torch.stack(foreground, 0),
        torch.tensor(labels, dtype=torch.long),
        list(metas),
    )


def make_loader(
    manifest_csv: str | Path,
    label_map: dict[str, int] | None,
    batch_size: int,
    num_workers: int,
    mode: str,
    shuffle: bool,
    require_label: bool = True,
) -> DataLoader:
    if mode == "rgb":
        dataset = DataHubRGBDataset(manifest_csv, label_map=label_map, require_label=require_label)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate_rgb, pin_memory=torch.cuda.is_available())
    if mode == "ofg":
        dataset = DataHubOFGDataset(manifest_csv, label_map=label_map, require_label=require_label)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate_ofg, pin_memory=torch.cuda.is_available())
    raise ValueError(f"unknown loader mode: {mode}")


def run_dataloader_smoke_test(config: dict[str, Any], label_map: dict[str, int]) -> dict[str, Any]:
    random.seed(int(config.get("seed", 0)))
    torch.manual_seed(int(config.get("seed", 0)))
    results_dir = Path(config["experiment_root"]) / "results"
    batch_size = min(8, int(config.get("batch_size", 64)))
    rgb_loader = make_loader(config["train_manifest"], label_map, batch_size, 0, "rgb", False, True)
    ofg_loader = make_loader(config["train_manifest"], label_map, batch_size, 0, "ofg", False, True)
    rgb_images, rgb_labels, rgb_meta = next(iter(rgb_loader))
    image, ori_sin, ori_cos, quality, foreground, ofg_labels, ofg_meta = next(iter(ofg_loader))
    prior_stack = torch.cat([ori_sin, ori_cos, quality], dim=1)
    payload = {
        "rgb_batch_shape": list(rgb_images.shape),
        "rgb_label_min": int(rgb_labels.min().item()),
        "rgb_label_max": int(rgb_labels.max().item()),
        "ofg_image_shape": list(image.shape),
        "ori_sin_shape": list(ori_sin.shape),
        "ori_cos_shape": list(ori_cos.shape),
        "quality_shape": list(quality.shape),
        "foreground_shape": list(foreground.shape),
        "prior_stack_shape": list(prior_stack.shape),
        "ofg_label_min": int(ofg_labels.min().item()),
        "ofg_label_max": int(ofg_labels.max().item()),
        "metadata_has_global_finger_id": all("global_finger_id" in row for row in ofg_meta + rgb_meta),
        "no_nan_inf_image": bool(torch.isfinite(image).all().item() and torch.isfinite(rgb_images).all().item()),
        "no_nan_inf_prior": bool(torch.isfinite(prior_stack).all().item()),
        "labels_in_0_69": bool(int(ofg_labels.min()) >= 0 and int(ofg_labels.max()) <= 69 and int(rgb_labels.min()) >= 0 and int(rgb_labels.max()) <= 69),
        "random_geometric_augmentation": False,
        "new_augmented_images_generated": False,
    }
    payload["passed"] = (
        payload["rgb_batch_shape"][1:] == [3, 224, 224]
        and payload["ofg_image_shape"][1:] == [3, 224, 224]
        and payload["prior_stack_shape"][1:] == [3, 224, 224]
        and payload["metadata_has_global_finger_id"]
        and payload["no_nan_inf_image"]
        and payload["no_nan_inf_prior"]
        and payload["labels_in_0_69"]
    )
    write_json(results_dir / "dataloader_smoke_test.json", payload)
    return payload

