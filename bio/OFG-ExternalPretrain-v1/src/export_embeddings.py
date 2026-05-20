from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .datahub_loader import make_loader


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def _local_finger(row: dict[str, str]) -> str:
    try:
        return f"{int(float(row.get('local_finger_id', -1))):03d}"
    except (TypeError, ValueError):
        return row.get("local_finger_id", "unknown")


def export_split_embeddings(
    group: str,
    checkpoint_tag: str,
    model: nn.Module,
    config: dict[str, Any],
    label_map: dict[str, int],
    device: torch.device,
    split_name: str,
    manifest_csv: str,
    mode: str,
) -> tuple[Path, dict[str, Any]]:
    loader = make_loader(
        manifest_csv,
        label_map,
        int(config["eval_batch_size"]),
        int(config.get("num_workers", 0)),
        mode,
        shuffle=False,
        require_label=False,
    )
    dataset = loader.dataset
    hash_bit = int(getattr(model.hash_layer.fc, "out_features", 1024))
    n = len(dataset)
    z_all = np.zeros((n, hash_bit), dtype=np.float32)
    soft_all = np.zeros((n, hash_bit), dtype=np.float32)
    labels = np.zeros((n,), dtype=np.int64)
    local_labels = np.zeros((n,), dtype=np.int64)
    global_finger_ids: list[str] = []
    user_ids: list[str] = []
    impression_ids: list[int] = []
    paths: list[str] = []
    metadata_json: list[str] = []
    cursor = 0
    diagnostics: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            if mode == "rgb":
                images, batch_labels, metas = batch
                priors = None
            else:
                images, ori_sin, ori_cos, quality, batch_labels, metas = batch
                priors = torch.cat([ori_sin, ori_cos, quality], dim=1)
            images = images.to(device, non_blocking=True)
            priors = priors.to(device, non_blocking=True) if priors is not None else None
            z, soft_binary, _logits, diag = model(images, priors, beta=float(config["eval_beta"]))
            bs = int(images.shape[0])
            z_all[cursor : cursor + bs] = z.detach().cpu().numpy().astype(np.float32)
            soft_all[cursor : cursor + bs] = soft_binary.detach().cpu().numpy().astype(np.float32)
            local_labels[cursor : cursor + bs] = np.asarray(batch_labels, dtype=np.int64)
            for meta in metas:
                global_finger_ids.append(meta.get("global_finger_id", ""))
                user_ids.append(_local_finger(meta))
                impression_ids.append(max(1, int(float(meta.get("impression_id", 1) or 1))))
                paths.append(meta.get("standard_image_path", ""))
                metadata_json.append(json.dumps(meta, ensure_ascii=False, sort_keys=True))
            if diag:
                diagnostics.append(diag)
            cursor += bs
    eval_map = {finger: idx for idx, finger in enumerate(sorted(set(global_finger_ids)))}
    labels[:] = [eval_map[finger] for finger in global_finger_ids]
    hard_all = (z_all >= 0.0).astype(np.int8)
    out_dir = Path(config["experiment_root"]) / "embeddings" / group / checkpoint_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split_name}_embeddings.npz"
    metadata_arr = np.asarray(metadata_json, dtype="<U4096")
    np.savez_compressed(
        out_path,
        prebinary_z=z_all,
        embeddings=z_all,
        soft_binary=soft_all,
        hard_binary=hard_all,
        labels=labels,
        local_labels=local_labels,
        global_finger_ids=np.asarray(global_finger_ids, dtype="<U128"),
        user_ids=np.asarray(user_ids, dtype="<U32"),
        impression_ids=np.asarray(impression_ids, dtype=np.int64),
        paths=np.asarray(paths, dtype="<U512"),
        image_paths=np.asarray(paths, dtype="<U512"),
        metadata=metadata_arr,
        metadata_json=metadata_arr,
    )
    info = {
        "group": group,
        "checkpoint_tag": checkpoint_tag,
        "split": split_name,
        "manifest": manifest_csv,
        "embedding_path": str(out_path),
        "image_count": n,
        "embedding_dim": hash_bit,
        "mode": mode,
        "eval_beta": float(config["eval_beta"]),
        "z_mean": float(np.mean(z_all)),
        "z_std": float(np.std(z_all)),
    }
    append_csv(
        Path(config["experiment_root"]) / "results" / "export_trace.csv",
        info,
        ["group", "checkpoint_tag", "split", "manifest", "embedding_path", "image_count", "embedding_dim", "mode", "eval_beta", "z_mean", "z_std"],
    )
    return out_path, {"info": info, "diagnostics": diagnostics}
