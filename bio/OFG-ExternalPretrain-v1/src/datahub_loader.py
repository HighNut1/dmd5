from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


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


def prior_tensors(path: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(path, allow_pickle=False) as npz:
        ori_sin = torch.from_numpy(np.asarray(npz["ori_sin"], dtype=np.float32)).unsqueeze(0)
        ori_cos = torch.from_numpy(np.asarray(npz["ori_cos"], dtype=np.float32)).unsqueeze(0)
        quality = torch.from_numpy(np.asarray(npz["quality"], dtype=np.float32)).unsqueeze(0)
    return ori_sin, ori_cos, quality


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
        finger = row.get("global_finger_id", "")
        if finger in self.label_map:
            return int(self.label_map[finger])
        return -1

    def __getitem__(self, idx: int):
        row = dict(self.rows[idx])
        local_label = self.label_for(row)
        row["local_label"] = str(local_label)
        row["ce_label_source"] = "split_local_global_finger_id_remap"
        return image_tensor(row["standard_image_path"]), local_label, row


class DataHubOFGDataset(DataHubRGBDataset):
    def __getitem__(self, idx: int):
        row = dict(self.rows[idx])
        local_label = self.label_for(row)
        row["local_label"] = str(local_label)
        row["ce_label_source"] = "split_local_global_finger_id_remap"
        image = image_tensor(row["standard_image_path"])
        ori_sin, ori_cos, quality = prior_tensors(row["prior_npz_path"])
        return image, ori_sin, ori_cos, quality, local_label, row


def collate_rgb(batch):
    images, labels, metas = zip(*batch)
    return torch.stack(images, 0), torch.tensor(labels, dtype=torch.long), list(metas)


def collate_ofg(batch):
    images, ori_sin, ori_cos, quality, labels, metas = zip(*batch)
    return (
        torch.stack(images, 0),
        torch.stack(ori_sin, 0),
        torch.stack(ori_cos, 0),
        torch.stack(quality, 0),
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


def _smoke_one(manifest: str, label_map: dict[str, int], batch_size: int, split_name: str) -> dict[str, Any]:
    rgb_loader = make_loader(manifest, label_map, batch_size, 0, "rgb", False, True)
    ofg_loader = make_loader(manifest, label_map, batch_size, 0, "ofg", False, True)
    rgb_images, rgb_labels, rgb_meta = next(iter(rgb_loader))
    images, ori_sin, ori_cos, quality, ofg_labels, ofg_meta = next(iter(ofg_loader))
    prior_stack = torch.cat([ori_sin, ori_cos, quality], dim=1)
    return {
        "split": split_name,
        "rgb_batch_shape": list(rgb_images.shape),
        "rgb_label_min": int(rgb_labels.min().item()),
        "rgb_label_max": int(rgb_labels.max().item()),
        "ofg_image_shape": list(images.shape),
        "ori_sin_shape": list(ori_sin.shape),
        "ori_cos_shape": list(ori_cos.shape),
        "quality_shape": list(quality.shape),
        "prior_stack_shape": list(prior_stack.shape),
        "ofg_label_min": int(ofg_labels.min().item()),
        "ofg_label_max": int(ofg_labels.max().item()),
        "metadata_has_required_fields": all(
            all(field in row for field in ["global_label_int", "global_finger_id", "local_finger_id", "dataset_name"])
            for row in ofg_meta + rgb_meta
        ),
        "no_nan_inf_image": bool(torch.isfinite(images).all().item() and torch.isfinite(rgb_images).all().item()),
        "no_nan_inf_prior": bool(torch.isfinite(prior_stack).all().item()),
    }


def run_dataloader_smoke_test(config: dict[str, Any], external_map: dict[str, int], fvc2004_map: dict[str, int]) -> dict[str, Any]:
    batch_size = min(8, int(config.get("batch_size", 64)))
    external = _smoke_one(config["external_train_manifest"], external_map, batch_size, "external_train")
    fvc = _smoke_one(config["fvc2004_train_manifest"], fvc2004_map, batch_size, "fvc2004_train")
    payload = {
        "standard_rgb_dataset_supported": True,
        "ofg_prior_dataset_supported": True,
        "random_geometric_augmentation": False,
        "new_augmented_images_generated": False,
        "image_normalization": "RGB ImageNet mean/std",
        "prior_normalization": "float tensor, no ImageNet normalization",
        "checks": [external, fvc],
    }
    payload["passed"] = all(
        item["rgb_batch_shape"][1:] == [3, 224, 224]
        and item["ofg_image_shape"][1:] == [3, 224, 224]
        and item["prior_stack_shape"][1:] == [3, 224, 224]
        and item["metadata_has_required_fields"]
        and item["no_nan_inf_image"]
        and item["no_nan_inf_prior"]
        and item["rgb_label_min"] >= 0
        and item["ofg_label_min"] >= 0
        for item in payload["checks"]
    )
    write_json(Path(config["experiment_root"]) / "results" / "dataloader_smoke_test.json", payload)
    return payload
