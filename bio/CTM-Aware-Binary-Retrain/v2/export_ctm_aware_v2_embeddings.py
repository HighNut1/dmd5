from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from load_ctm_aware_v2_resources import (
    EMBEDDINGS_DIR,
    assert_inside_stage,
    build_dataset_bundle,
    build_sequential_loader,
    load_model_from_checkpoint,
    set_no_bytecode,
    sha256_file,
)


def _parse_impression_and_variant(path: str) -> tuple[int, str]:
    stem = Path(path).stem
    parts = stem.split("_")
    impression = 0
    if len(parts) > 1:
        digits = "".join(ch for ch in parts[1] if ch.isdigit())
        impression = int(digits) if digits else 0
    variant = "_".join(parts[2:]) if len(parts) > 2 else ""
    return impression, variant


def extract_embeddings_for_loader(model, loader, *, device: torch.device, beta: float, group_name: str, checkpoint_tag: str, split: str) -> dict[str, np.ndarray]:
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    user_ids: list[str] = []
    paths: list[str] = []
    impression_ids: list[int] = []
    variants: list[str] = []
    model.eval()
    with torch.no_grad():
        for images, batch_labels, batch_user_ids, batch_paths in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images, beta=float(beta))
            z = outputs["z"].detach().cpu().numpy().astype(np.float32, copy=False)
            embeddings.append(z)
            labels.append(np.asarray(batch_labels, dtype=np.int64))
            for path in batch_paths:
                impression, variant = _parse_impression_and_variant(str(path))
                impression_ids.append(int(impression))
                variants.append(str(variant))
                paths.append(str(path))
            user_ids.extend([str(item) for item in batch_user_ids])
    z_all = np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
    denom = np.linalg.norm(z_all, axis=1, keepdims=True).clip(min=1e-12)
    metadata = {
        "group_name": str(group_name),
        "checkpoint_tag": str(checkpoint_tag),
        "split": str(split),
        "embedding_semantics": "z_prebinary_before_sign",
        "binary_template_semantics": "hard_sign(z_prebinary >= 0)",
    }
    return {
        "embeddings": z_all,
        "z_prebinary": z_all,
        "norm_embeddings": (z_all / denom).astype(np.float32, copy=False),
        "binary_templates": (z_all >= 0.0).astype(np.uint8, copy=False),
        "labels": np.concatenate(labels, axis=0).astype(np.int64, copy=False),
        "user_ids": np.asarray(user_ids, dtype=np.str_),
        "impression_ids": np.asarray(impression_ids, dtype=np.int32),
        "variants": np.asarray(variants, dtype=np.str_),
        "image_paths": np.asarray(paths, dtype=np.str_),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True), dtype=np.str_),
    }


def export_group_embeddings(
    checkpoint_path: str | Path,
    *,
    group_name: str,
    checkpoint_tag: str,
    batch_size: int,
    num_workers: int,
    beta: float,
    device: str | None = None,
    output_dir: str | Path = EMBEDDINGS_DIR,
) -> dict[str, Any]:
    set_no_bytecode()
    runtime_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _, checkpoint_num_classes = load_model_from_checkpoint(checkpoint_path, device=runtime_device)
    bundle = build_dataset_bundle(checkpoint_num_classes=checkpoint_num_classes)
    loaders = {
        "train": build_sequential_loader(bundle.train_dataset, batch_size=int(batch_size), num_workers=int(num_workers)),
        "test": build_sequential_loader(bundle.test_dataset, batch_size=int(batch_size), num_workers=int(num_workers)),
    }
    root = Path(output_dir) / f"{group_name}_{checkpoint_tag}"
    assert_inside_stage(root)
    root.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, str] = {}
    summaries: dict[str, Any] = {}
    for split_name, loader in loaders.items():
        payload = extract_embeddings_for_loader(
            model,
            loader,
            device=runtime_device,
            beta=float(beta),
            group_name=group_name,
            checkpoint_tag=checkpoint_tag,
            split=split_name,
        )
        out_path = root / f"{split_name}_embeddings.npz"
        assert_inside_stage(out_path)
        np.savez_compressed(out_path, **payload)
        output_paths[split_name] = str(out_path)
        summaries[split_name] = {
            "path": str(out_path),
            "shape": list(payload["embeddings"].shape),
            "sha256": sha256_file(out_path),
        }
    return {
        "group_name": str(group_name),
        "checkpoint_tag": str(checkpoint_tag),
        "checkpoint_path": str(checkpoint_path),
        "device": str(runtime_device),
        "paths": output_paths,
        "summary": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BQCT ctm_aware-retrain train/test z_prebinary embeddings.")
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--group-name", type=str, required=True)
    parser.add_argument("--checkpoint-tag", type=str, default="last")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()
    result = export_group_embeddings(
        args.checkpoint_path,
        group_name=args.group_name,
        checkpoint_tag=args.checkpoint_tag,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        beta=args.beta,
        device=args.device or None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
