"""Export single 1024-d prebinary vectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import ROOT, sha256_file, write_csv
from .acp_model import ACPKOSTModel
from .image_dataset import FingerprintRowsDataset, collate_batch


def _device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable and --allow-cpu not set")


def _export_split(model: torch.nn.Module, rows: list[dict[str, Any]], image_size: int, device: torch.device) -> dict[str, Any]:
    ds = FingerprintRowsDataset(rows, image_size=image_size, augment=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=collate_batch)
    zs: list[np.ndarray] = []
    paths, fingers, splits = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["image"].to(device), batch["domain"].to(device))
            zs.append(out["prebinary_z"].detach().cpu().numpy().astype(np.float32))
            paths.extend(batch["path"])
            fingers.extend(batch["finger_id"])
            splits.extend(batch["split"])
    return {
        "prebinary_z": np.concatenate(zs, axis=0) if zs else np.zeros((0, 1024), dtype=np.float32),
        "image_paths": np.asarray(paths, dtype="U512"),
        "finger_ids": np.asarray(fingers, dtype="U128"),
        "split": np.asarray(splits, dtype="U64"),
    }


def run(config: dict[str, Any], manifest: dict[str, Any], registry: dict[str, Any], train_rows: list[dict[str, Any]], allow_cpu: bool) -> list[dict[str, Any]]:
    device = _device(allow_cpu)
    image_size = int(config.get("model", {}).get("image_size", 96))
    train_lookup = {r["experiment_id"]: r for r in train_rows if r.get("checkpoint")}
    exp_lookup = {e["experiment_id"]: e for e in registry.get("experiments", [])}
    split_map = {
        "current_inner_val": manifest["current_inner_val_rows"],
        "db1_inner_val": manifest["db1_inner_val_rows"],
        "db1_final_diagnostic": manifest["db1_final_diagnostic_rows"],
    }
    summaries: list[dict[str, Any]] = []
    for eid, train in train_lookup.items():
        exp = exp_lookup[eid]
        ckpt_path = ROOT / train["checkpoint"]
        model = ACPKOSTModel(int(manifest["class_count"]), config, exp)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.to(device)
        model.eval()
        for split, rows in split_map.items():
            payload = _export_split(model, rows, image_size, device)
            out_path = ROOT / "embeddings" / f"{eid}_{split}.npz"
            np.savez_compressed(
                out_path,
                **payload,
                checkpoint_hash=np.asarray(sha256_file(ckpt_path) or ""),
                experiment_id=np.asarray(eid),
                single_1024d_prebinary_only=np.asarray(True),
                DB1_final_diagnostic_only=np.asarray(split == "db1_final_diagnostic"),
                DB2_accessed=np.asarray(False),
            )
            summaries.append({"experiment_id": eid, "split": split, "embedding_path": str(out_path.relative_to(ROOT)), "num_images": int(payload["prebinary_z"].shape[0]), "prebinary_shape": list(payload["prebinary_z"].shape), "checkpoint_hash": sha256_file(ckpt_path), "DB2_accessed": False})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(ROOT / "results/embedding_export_summary.csv", summaries, ["experiment_id", "split", "embedding_path", "num_images", "prebinary_shape", "checkpoint_hash", "DB2_accessed"])
    return summaries
