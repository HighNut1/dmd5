from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataset_adapter import build_dataset_bundle, build_sequential_loader
from model_loader import build_model_from_checkpoint
from safety_utils import EMBEDDINGS_DIR, set_no_bytecode


def extract_embeddings_for_loader(model, loader, *, device: torch.device, beta: float, export_key: str) -> dict[str, np.ndarray]:
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    user_ids: list[str] = []
    impression_ids: list[int] = []
    image_paths: list[str] = []
    variants: list[str] = []
    with torch.no_grad():
        for images, batch_labels, batch_user_ids, batch_paths in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images, beta=float(beta))
            export_name = str(export_key)
            if export_name not in outputs and export_name == "prebinary" and "z" in outputs:
                export_name = "z"
            embeddings.append(outputs[str(export_name)].detach().cpu().numpy().astype(np.float32, copy=False))
            labels.append(np.asarray(batch_labels, dtype=np.int64))
            user_ids.extend([str(item) for item in batch_user_ids])
            image_paths.extend([str(item) for item in batch_paths])
            for path in batch_paths:
                parts = Path(path).stem.split("_")
                impression_ids.append(int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0)
                variants.append("_".join(parts[2:]) if len(parts) > 2 else "")
    return {
        "embeddings": np.concatenate(embeddings, axis=0).astype(np.float32, copy=False),
        "labels": np.concatenate(labels, axis=0).astype(np.int64, copy=False),
        "user_ids": np.asarray(user_ids, dtype=np.str_),
        "impression_ids": np.asarray(impression_ids, dtype=np.int32),
        "variants": np.asarray(variants, dtype=np.str_),
        "image_paths": np.asarray(image_paths, dtype=np.str_),
    }


def extract_group_embeddings(
    checkpoint_path: str | Path,
    *,
    group_name: str,
    checkpoint_tag: str,
    batch_size: int,
    num_workers: int,
    beta: float,
    device: str | None = None,
    export_key: str = "z",
    output_dir: str | Path = EMBEDDINGS_DIR,
) -> dict[str, str]:
    set_no_bytecode()
    runtime_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _, checkpoint_num_classes = build_model_from_checkpoint(checkpoint_path, device=runtime_device, pretrained=False)
    model.eval()
    bundle = build_dataset_bundle(checkpoint_num_classes=checkpoint_num_classes)
    train_loader = build_sequential_loader(bundle.full_train_dataset, batch_size=int(batch_size), num_workers=int(num_workers))
    test_loader = build_sequential_loader(bundle.test_dataset, batch_size=int(batch_size), num_workers=int(num_workers))
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, str] = {}
    for split_name, loader in (("train", train_loader), ("test", test_loader)):
        payload = extract_embeddings_for_loader(model, loader, device=runtime_device, beta=float(beta), export_key=str(export_key))
        output_path = output_root / f"{group_name}_{checkpoint_tag}_{split_name}_embeddings.npz"
        np.savez_compressed(output_path, **payload)
        output_paths[split_name] = str(output_path)
    return output_paths


def export_checkpoint_embeddings(
    checkpoint_path: str | Path,
    *,
    group_name: str,
    checkpoint_tag: str,
    batch_size: int,
    num_workers: int,
    beta: float,
    device: str | None = None,
    export_key: str = "prebinary",
    output_dir: str | Path = EMBEDDINGS_DIR,
) -> dict[str, str]:
    return extract_group_embeddings(
        checkpoint_path,
        group_name=group_name,
        checkpoint_tag=checkpoint_tag,
        batch_size=batch_size,
        num_workers=num_workers,
        beta=beta,
        device=device,
        export_key=export_key,
        output_dir=output_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export StageB-Refine-Tail-v2 train/test embeddings from a checkpoint.")
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--group-name", type=str, required=True)
    parser.add_argument("--checkpoint-tag", type=str, default="last")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--export-key", type=str, default="z")
    args = parser.parse_args()
    outputs = export_checkpoint_embeddings(
        args.checkpoint_path,
        group_name=str(args.group_name),
        checkpoint_tag=str(args.checkpoint_tag),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        beta=float(args.beta),
        device=args.device or None,
        export_key=str(args.export_key),
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
