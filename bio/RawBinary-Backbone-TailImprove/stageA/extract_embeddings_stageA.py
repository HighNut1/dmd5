from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from safety_utils import EMBEDDINGS_DIR, set_no_bytecode


MODEL_FILE = Path("/root/autodl-tmp/cui/bio/models/backbone/resnet34/model.py")
DATASET_FILE = Path("/root/autodl-tmp/cui/bio/dataProject/dataset.py")


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_original_modules():
    dataset_module = _load_module("stageA_original_dataset", DATASET_FILE)
    model_module = _load_module("stageA_original_model", MODEL_FILE)
    return dataset_module, model_module


def build_backbone_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class DatasetWithPath(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        image, label, finger_id = self.base_dataset[index]
        image_path = self.base_dataset.image_paths[index]
        return image, label, finger_id, image_path


def build_backbone_dataloaders(
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    train_shuffle: bool = True,
    with_paths: bool = False,
) -> tuple[DataLoader, DataLoader, int]:
    dataset_module, _ = load_original_modules()
    global_id_to_label = dataset_module.build_global_id_to_label(dataset_module.TRAIN_DIR, dataset_module.TEST_DIR)
    transform = build_backbone_transform()
    train_base = dataset_module.FingerprintDataset(
        data_dir=dataset_module.TRAIN_DIR,
        transform=transform,
        id_to_label=global_id_to_label,
        return_finger_id=True,
    )
    test_base = dataset_module.FingerprintDataset(
        data_dir=dataset_module.TEST_DIR,
        transform=transform,
        id_to_label=global_id_to_label,
        return_finger_id=True,
    )
    if with_paths:
        train_dataset = DatasetWithPath(train_base)
        test_dataset = DatasetWithPath(test_base)
    else:
        train_dataset = train_base
        test_dataset = test_base

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(batch_size),
        shuffle=bool(train_shuffle),
        num_workers=int(num_workers),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        drop_last=False,
    )
    return train_loader, test_loader, int(train_base.num_classes)


def _checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict):
        return payload
    raise ValueError("unsupported checkpoint payload")


def infer_checkpoint_num_classes(checkpoint_path: str | Path, device: torch.device | None = None) -> int:
    runtime_device = device or torch.device("cpu")
    payload = torch.load(Path(checkpoint_path), map_location=runtime_device)
    state_dict = _checkpoint_state_dict(payload)
    weight = state_dict.get("classifier.weight")
    if weight is None:
        raise KeyError("classifier.weight not found in checkpoint")
    return int(weight.shape[0])


def load_checkpoint_model(checkpoint_path: str | Path, num_classes: int | None, device: torch.device) -> torch.nn.Module:
    _, model_module = load_original_modules()
    payload = torch.load(Path(checkpoint_path), map_location=device)
    state_dict = _checkpoint_state_dict(payload)
    resolved_num_classes = int(num_classes) if num_classes is not None else int(state_dict["classifier.weight"].shape[0])
    model = model_module.FingerprintHashNet(num_classes=resolved_num_classes, hash_bit=1024, pretrained=False)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def parse_impression_id(image_path: str) -> int:
    stem = Path(image_path).stem
    parts = stem.split("_")
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return 0


def extract_embeddings_for_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    beta: float = 50.0,
) -> dict[str, np.ndarray]:
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    user_ids: list[str] = []
    impression_ids: list[int] = []
    image_paths: list[str] = []

    with torch.no_grad():
        for batch in loader:
            images, batch_labels, batch_user_ids, batch_paths = batch
            images = images.to(device, non_blocking=True)
            hash_code, _ = model(images, beta=float(beta))
            embeddings.append(hash_code.detach().cpu().numpy().astype(np.float32, copy=False))
            labels.append(np.asarray(batch_labels, dtype=np.int64))
            user_ids.extend([str(item) for item in batch_user_ids])
            image_paths.extend([str(item) for item in batch_paths])
            impression_ids.extend([parse_impression_id(str(item)) for item in batch_paths])

    return {
        "embeddings": np.concatenate(embeddings, axis=0).astype(np.float32, copy=False),
        "labels": np.concatenate(labels, axis=0).astype(np.int64, copy=False),
        "user_ids": np.asarray(user_ids, dtype=np.str_),
        "impression_ids": np.asarray(impression_ids, dtype=np.int32),
        "image_paths": np.asarray(image_paths, dtype=np.str_),
    }


def extract_checkpoint_embeddings(
    checkpoint_path: str | Path,
    *,
    output_dir: str | Path = EMBEDDINGS_DIR,
    batch_size: int = 32,
    num_workers: int = 0,
    beta: float = 50.0,
    device: str | None = None,
    splits: tuple[str, ...] = ("test",),
    output_prefix: str = "smoke",
) -> dict[str, str]:
    set_no_bytecode()
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    runtime_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader, test_loader, num_classes = build_backbone_dataloaders(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        train_shuffle=False,
        with_paths=True,
    )
    _ = num_classes
    model = load_checkpoint_model(checkpoint_path, num_classes=None, device=runtime_device)

    outputs: dict[str, str] = {}
    for split in splits:
        loader = train_loader if split == "train" else test_loader
        payload = extract_embeddings_for_loader(model, loader, device=runtime_device, beta=float(beta))
        output_path = output_root / f"{output_prefix}_{split}_embeddings.npz"
        np.savez_compressed(output_path, **payload)
        outputs[split] = str(output_path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract backbone embeddings into stageA.")
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--beta", type=float, default=50.0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--output-prefix", type=str, default="smoke")
    args = parser.parse_args()

    outputs = extract_checkpoint_embeddings(
        args.checkpoint_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        beta=args.beta,
        device=args.device or None,
        splits=tuple(str(item) for item in args.splits),
        output_prefix=str(args.output_prefix),
    )
    for split, path in outputs.items():
        print(f"{split}: {path}")


if __name__ == "__main__":
    main()
