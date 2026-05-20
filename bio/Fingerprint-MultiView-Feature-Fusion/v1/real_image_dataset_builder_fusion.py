from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from identity_balanced_sampler_fusion import IdentityBalancedBatchSampler


@dataclass
class SplitArrays:
    name: str
    z: np.ndarray
    labels: np.ndarray
    finger_ids: np.ndarray
    paths: np.ndarray
    order_ids: np.ndarray


def load_npz_split(path: str | Path, split: str) -> SplitArrays:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data.get("embeddings", data.get("z_prebinary")), dtype=np.float32)
    labels = np.asarray(data.get("labels", data.get("identity_ids")), dtype=np.int64)
    finger_ids = np.asarray([str(x) for x in np.asarray(data.get("user_ids", data.get("finger_ids", labels))).tolist()], dtype=object)
    paths = np.asarray([str(x) for x in np.asarray(data.get("image_paths", data.get("paths"))).tolist()], dtype=object)
    order_ids = np.asarray(data.get("impression_ids", data.get("order_ids", np.arange(len(z)))), dtype=np.int64)
    return SplitArrays(split, z, labels, finger_ids, paths, order_ids)


def make_transform() -> Any:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class RealFingerprintDataset(Dataset):
    def __init__(self, split: SplitArrays, transform: Any):
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.split.z))

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = str(self.split.paths[index])
        image = Image.open(path).convert("RGB")
        return {
            "image": self.transform(image),
            "label": int(self.split.labels[index]),
            "finger_id": str(self.split.finger_ids[index]),
            "path": path,
            "index": int(index),
            "order_id": int(self.split.order_ids[index]),
            "z_ref": torch.from_numpy(np.asarray(self.split.z[index], dtype=np.float32)),
        }


def build_dataloaders(
    train_split: SplitArrays,
    test_split: SplitArrays,
    dataset_candidates: list[Path],
    *,
    p: int = 8,
    k: int = 4,
    export_batch_size: int = 96,
    max_batches: int | None = None,
) -> tuple[dict[str, DataLoader], dict]:
    transform = make_transform()
    train_ds = RealFingerprintDataset(train_split, transform)
    test_ds = RealFingerprintDataset(test_split, transform)
    sampler = IdentityBalancedBatchSampler(train_split.finger_ids, p=p, k=k, max_batches=max_batches)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, pin_memory=torch.cuda.is_available())
    train_export = DataLoader(train_ds, batch_size=export_batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    test_export = DataLoader(test_ds, batch_size=export_batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    sample = train_ds[0]["image"]
    missing_paths = [str(p) for p in list(train_split.paths[:10]) + list(test_split.paths[:10]) if not Path(str(p)).exists()]
    selected_dataset = next((path for path in dataset_candidates if path.exists()), None)
    audit = {
        "dataloader_available": len(train_ds) > 0 and len(test_ds) > 0 and not missing_paths,
        "dataset_path": str(selected_dataset) if selected_dataset else None,
        "num_train_images": int(len(train_ds)),
        "num_test_images": int(len(test_ds)),
        "num_fingers": int(len(set(map(str, train_split.finger_ids.tolist())))),
        "num_classes": int(max(np.max(train_split.labels), np.max(test_split.labels)) + 1),
        "image_shape_sample": list(sample.shape),
        "channel_mode": "RGB converted from source fingerprint image",
        "transform_used": "PIL RGB -> ToTensor -> ImageNet Normalize",
        "identity_balanced_sampler_available": bool(sampler.identities),
        "num_batches": int(len(sampler)),
        "p_identities": int(sampler.p),
        "images_per_identity": int(sampler.k),
        "export_batch_size": int(export_batch_size),
        "missing_path_examples": missing_paths,
        "real_image_training": True,
        "notes": "Dataset ordering follows baseline embedding NPZ image_paths to make Z0/R0 alignment exact.",
    }
    return {"train": train_loader, "train_export": train_export, "test_export": test_export}, audit

