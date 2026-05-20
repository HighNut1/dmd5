from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from load_fusion_resources import EMBEDDINGS_DIR, assert_inside_stage, ensure_dir


def _nan_like(batch: int, dim: int) -> np.ndarray:
    return np.full((batch, dim), np.nan, dtype=np.float32)


@torch.no_grad()
def export_fusion_embeddings(model, loaders: dict, group_name: str, checkpoint_tag: str, beta: float, device: torch.device) -> dict[str, Path]:
    model.eval()
    out_dir = ensure_dir(EMBEDDINGS_DIR / f"{group_name}_{checkpoint_tag}")
    paths: dict[str, Path] = {}
    for split_name, loader_name in (("train", "train_export"), ("test", "test_export")):
        chunks: dict[str, list[Any]] = defaultdict(list)
        for batch in loaders[loader_name]:
            image = batch["image"].to(device, non_blocking=True)
            output = model(image, beta=beta)
            b = int(image.size(0))
            dim = int(output["z_global"].size(1))
            for key in ("feature_global", "z_global", "soft_global", "hard_global", "feature_fused", "z_fused", "soft_fused", "hard_fused"):
                chunks[key].append(output[key].detach().cpu().numpy().astype(np.float32))
            for key in ("feature_local", "z_local", "soft_local", "hard_local"):
                value = output.get(key)
                if value is None:
                    out_dim = 512 if key == "feature_local" else dim
                    chunks[key].append(_nan_like(b, out_dim))
                else:
                    chunks[key].append(value.detach().cpu().numpy().astype(np.float32))
            gate = output.get("fusion_gate")
            chunks["fusion_gate"].append(gate.detach().cpu().numpy().astype(np.float32) if gate is not None else _nan_like(b, dim))
            chunks["labels"].append(batch["label"].numpy())
            chunks["finger_ids"].extend([str(x) for x in batch["finger_id"]])
            chunks["paths"].extend([str(x) for x in batch["path"]])
            chunks["order_ids"].append(batch["order_id"].numpy())
        payload = {
            "labels": np.concatenate(chunks["labels"], axis=0).astype(np.int64),
            "finger_ids": np.asarray(chunks["finger_ids"], dtype=object),
            "paths": np.asarray(chunks["paths"], dtype=object),
            "order_ids": np.concatenate(chunks["order_ids"], axis=0).astype(np.int64),
            "metadata": np.asarray(
                [
                    json.dumps(
                        {
                            "group_name": group_name,
                            "checkpoint_tag": checkpoint_tag,
                            "beta": beta,
                            "export_from_real_checkpoint": True,
                            "single_modal_multi_view_feature_fusion": True,
                        },
                        sort_keys=True,
                    )
                ],
                dtype=object,
            ),
        }
        for key in (
            "feature_global",
            "z_global",
            "soft_global",
            "hard_global",
            "feature_local",
            "z_local",
            "soft_local",
            "hard_local",
            "feature_fused",
            "z_fused",
            "soft_fused",
            "hard_fused",
            "fusion_gate",
        ):
            payload[key] = np.concatenate(chunks[key], axis=0).astype(np.float32)
        target = out_dir / f"{split_name}_embeddings.npz"
        assert_inside_stage(target)
        np.savez_compressed(target, **payload)
        paths[split_name] = target
    return paths

