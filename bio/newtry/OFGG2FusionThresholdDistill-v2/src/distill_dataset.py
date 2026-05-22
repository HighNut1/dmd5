from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from . import BIO_ROOT


TRAIN_MANIFEST = BIO_ROOT / "DataHub/v1/manifests/splits/fvc2004_current_finetune_train.csv"


def read_manifest_rows(path: Path = TRAIN_MANIFEST) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def choose_smoke_rows(path: Path = TRAIN_MANIFEST, *, users: int = 2, samples_per_user: int = 2) -> list[dict[str, str]]:
    rows = read_manifest_rows(path)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["local_finger_id"])].append(row)
    selected: list[dict[str, str]] = []
    for user in sorted(grouped.keys())[: int(users)]:
        selected.extend(grouped[user][: int(samples_per_user)])
    if len(selected) < 2:
        raise RuntimeError("not enough manifest rows for smoke batch")
    return selected


def image_to_tensor(path: str) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


def build_smoke_batch(*, users: int = 2, samples_per_user: int = 2) -> dict[str, Any]:
    rows = choose_smoke_rows(users=users, samples_per_user=samples_per_user)
    labels_by_user = {user: idx for idx, user in enumerate(sorted({str(row["local_finger_id"]) for row in rows}))}
    images = torch.stack([image_to_tensor(str(row["standard_image_path"])) for row in rows], dim=0)
    labels = torch.as_tensor([labels_by_user[str(row["local_finger_id"])] for row in rows], dtype=torch.long)
    users_out = [str(row["local_finger_id"]) for row in rows]
    paths = [str(row["standard_image_path"]) for row in rows]
    pair_left: list[int] = []
    pair_right: list[int] = []
    pair_labels: list[int] = []
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            pair_left.append(left)
            pair_right.append(right)
            pair_labels.append(int(labels[left].item() == labels[right].item()))
    return {
        "images": images,
        "labels": labels,
        "users": users_out,
        "paths": paths,
        "pair_left": torch.as_tensor(pair_left, dtype=torch.long),
        "pair_right": torch.as_tensor(pair_right, dtype=torch.long),
        "pair_labels": torch.as_tensor(pair_labels, dtype=torch.long),
        "num_rows": int(len(rows)),
        "num_pairs": int(len(pair_labels)),
    }

