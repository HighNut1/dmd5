from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .reporting import BIO_ROOT


class FingerprintImageDataset(Dataset):
    def __init__(self, data_dir: str | Path, id_to_label: dict[str, int] | None = None, transform: Any | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.paths = sorted([p for p in self.data_dir.glob("*.bmp")])
        if id_to_label is None:
            ids = sorted({p.name.split("_")[0] for p in self.paths})
            self.id_to_label = {fid: idx for idx, fid in enumerate(ids)}
        else:
            self.id_to_label = dict(id_to_label)
        self.transform = transform or default_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        fid = path.name.split("_")[0]
        label = self.id_to_label.get(fid, -1)
        impression = int(path.stem.split("_")[1]) if "_" in path.stem and path.stem.split("_")[1].isdigit() else idx
        return tensor, int(label), str(fid), int(impression), str(path)


def default_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_image_datasets(train_dir: str | Path | None = None, test_dir: str | Path | None = None) -> tuple[FingerprintImageDataset, FingerprintImageDataset, int]:
    train_dir = Path(train_dir) if train_dir else BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train"
    test_dir = Path(test_dir) if test_dir else BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"
    ids = sorted({p.name.split("_")[0] for p in train_dir.glob("*.bmp")} | {p.name.split("_")[0] for p in test_dir.glob("*.bmp")})
    id_to_label = {fid: idx for idx, fid in enumerate(ids)}
    return FingerprintImageDataset(train_dir, id_to_label), FingerprintImageDataset(test_dir, id_to_label), len(ids)


@torch.no_grad()
def extract_rab_codes(model: torch.nn.Module, dataset: Dataset, batch_size: int, device: torch.device, beta: float = 4.0) -> dict[str, np.ndarray]:
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available())
    binaries: list[np.ndarray] = []
    softs: list[np.ndarray] = []
    logits_list: list[np.ndarray] = []
    reliabilities: list[np.ndarray] = []
    labels: list[int] = []
    user_ids: list[str] = []
    impression_ids: list[int] = []
    image_paths: list[str] = []
    model.eval()
    for images, lab, fid, imp, paths in loader:
        images = images.to(device, non_blocking=True)
        out = model(images, beta=beta)
        binaries.append(out["block_binary"].detach().cpu().numpy().astype(np.int8))
        softs.append(out["block_soft"].detach().cpu().numpy().astype(np.float32))
        logits_list.append(out["block_logits"].detach().cpu().numpy().astype(np.float32))
        if "reliability" in out:
            reliabilities.append(out["reliability"].detach().cpu().numpy().astype(np.float32))
        labels.extend([int(x) for x in lab.tolist()])
        user_ids.extend([str(x) for x in fid])
        impression_ids.extend([int(x) for x in imp.tolist()])
        image_paths.extend([str(x) for x in paths])
    payload = {
        "block_binary": np.concatenate(binaries, axis=0),
        "block_soft": np.concatenate(softs, axis=0),
        "block_logits": np.concatenate(logits_list, axis=0),
        "labels": np.asarray(labels, dtype=np.int64),
        "user_ids": np.asarray(user_ids),
        "impression_ids": np.asarray(impression_ids, dtype=np.int64),
        "image_paths": np.asarray(image_paths),
    }
    if reliabilities:
        payload["reliability"] = np.concatenate(reliabilities, axis=0)
    return payload


def rab_payload_to_embedding_set(payload: dict[str, np.ndarray], name: str, path: Path):
    from .pair_protocol import EmbeddingSet

    block_binary = np.asarray(payload["block_binary"], dtype=np.int8)
    hard = block_binary.reshape(block_binary.shape[0], -1)
    z = np.asarray(payload.get("block_logits", payload.get("block_soft")), dtype=np.float32).reshape(hard.shape[0], -1)
    grouped: dict[str, list[int]] = {}
    user_ids = np.asarray(payload["user_ids"]).astype(str)
    for idx, fid in enumerate(user_ids.tolist()):
        grouped.setdefault(str(fid), []).append(int(idx))
    return EmbeddingSet(
        name=name,
        path=path,
        hard_pm1=hard,
        z=z,
        labels=np.asarray(payload["labels"]),
        user_ids=user_ids,
        impression_ids=np.asarray(payload["impression_ids"], dtype=np.int64),
        image_paths=np.asarray(payload["image_paths"]).astype(str),
        variants=np.asarray([""] * hard.shape[0]),
        grouped={u: v for u, v in sorted(grouped.items()) if len(v) >= 2},
        audit={"source": "rab_model_extraction", "samples": int(hard.shape[0]), "bits": int(hard.shape[1])},
    )

