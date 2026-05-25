"""Export DB1 embeddings for Week6B candidates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import ROOT, sha256_file, write_csv
from .candidate_registry import CANDIDATES
from .image_dataset_builder import Week6BImageDataset, collate_batch
from .local_global_model import build_model
from .model_init import load_init


def _device(allow_cpu: bool) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch.cuda.is_available() or allow_cpu else torch.device("cpu")


def _load_checkpoint(model: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    ckpt = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return ckpt


def run(config: dict[str, Any], data_manifest: dict[str, Any], train_rows: list[dict[str, Any]], init_report: dict[str, Any], allow_cpu: bool) -> list[dict[str, Any]]:
    device = _device(allow_cpu)
    image_size = int(config.get("training", {}).get("image_size", 96))
    dataset = Week6BImageDataset(data_manifest["db1_export_rows"], image_size=image_size, augment=False)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=int(config.get("training", {}).get("num_workers", 2)), collate_fn=collate_batch)
    summaries: list[dict[str, Any]] = []
    train_lookup = {r["candidate"]: r for r in train_rows}

    for candidate in CANDIDATES:
        name = candidate["name"]
        ckpt_path = ROOT / train_lookup.get(name, {}).get("checkpoint", f"checkpoints/{name}/last.pth")
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        model = build_model(candidate, data_manifest["num_train_classes"])
        _load_checkpoint(model, ckpt_path)
        model.to(device)
        model.eval()
        zs: list[np.ndarray] = []
        softs: list[np.ndarray] = []
        hards: list[np.ndarray] = []
        paths: list[str] = []
        fingers: list[str] = []
        splits: list[str] = []
        with torch.no_grad():
            for batch in loader:
                out = model(batch["image"].to(device))
                z = out["prebinary_z"].detach().cpu().numpy().astype(np.float32)
                zs.append(z)
                softs.append(np.tanh(z).astype(np.float32))
                hards.append(np.sign(z).astype(np.int8))
                paths.extend(batch["path"])
                fingers.extend([str(x) for x in batch["finger_id"]])
                splits.extend(batch["split"])
        z_all = np.concatenate(zs, axis=0) if zs else np.zeros((0, 1024), dtype=np.float32)
        out_path = ROOT / "embeddings" / f"{name}_db1_embeddings.npz"
        np.savez_compressed(
            out_path,
            prebinary_z=z_all,
            embeddings=z_all,
            soft_binary=np.concatenate(softs, axis=0) if softs else np.zeros((0, 1024), dtype=np.float32),
            hard_binary=np.concatenate(hards, axis=0) if hards else np.zeros((0, 1024), dtype=np.int8),
            image_paths=np.asarray(paths, dtype="U512"),
            finger_ids=np.asarray(fingers, dtype="U64"),
            split=np.asarray(splits, dtype="U32"),
            candidate=np.asarray(name),
            checkpoint_sha256=np.asarray(sha256_file(ckpt_path) or ""),
            DB1_final_diagnostic_only=np.asarray(True),
            DB2_accessed=np.asarray(False),
        )
        summaries.append(
            {
                "candidate": name,
                "embedding_path": str(out_path.relative_to(ROOT)),
                "checkpoint": str(ckpt_path.relative_to(ROOT)),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "num_images": int(z_all.shape[0]),
                "prebinary_shape": list(z_all.shape),
                "DB1_final_diagnostic_only": True,
                "DB2_accessed": False,
            }
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(ROOT / "results/embedding_export_summary.csv", summaries, ["candidate", "embedding_path", "checkpoint", "checkpoint_sha256", "num_images", "prebinary_shape", "DB1_final_diagnostic_only", "DB2_accessed"])
    return summaries

