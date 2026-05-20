from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .block_ctm import compute_block_bit_quality
from .feature_extractor import build_image_datasets, extract_rab_codes, rab_payload_to_embedding_set
from .model_loader import load_resnet34_conv_from_fingerprint_checkpoint
from .rab_losses import reliability_proxy_loss
from .rab_model import RABBlockBinaryModel
from .reliability_fusion import block_quality_to_reliability
from .reporting import RAB_ROOT, read_json, write_csv


def train_rab_v2(config: dict[str, Any], v1_state: dict[str, Any]) -> dict[str, Any]:
    v2_cfg = {**config, **config.get("v2", {})}
    device = torch.device("cuda" if torch.cuda.is_available() and v2_cfg.get("device", "auto") != "cpu" else "cpu")
    train_ds, test_ds, num_classes = build_image_datasets(v2_cfg.get("train_image_dir"), v2_cfg.get("test_image_dir"))
    v1_ckpt = Path(v1_state["checkpoints"]["head_only"])
    train_cache_path = Path(v1_state["caches"]["head_only"]["train"])
    with np.load(train_cache_path, allow_pickle=False) as data:
        train_payload = {key: data[key] for key in data.files}
    train_source = rab_payload_to_embedding_set(train_payload, "rab_v1_head_train", train_cache_path)
    quality = compute_block_bit_quality(train_source)
    target_q = torch.from_numpy(block_quality_to_reliability(quality)).float().to(device)
    backbone = load_resnet34_conv_from_fingerprint_checkpoint(v2_cfg["final_checkpoint"], device=device)
    model = RABBlockBinaryModel(backbone, num_classes, int(v2_cfg.get("grid_size", 4)), int(v2_cfg.get("block_bits", 64)), hidden_dim=int(v2_cfg.get("hidden_dim", 256)), reliability=True).to(device)
    payload = torch.load(v1_ckpt, map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=False)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = "reliability_head" in name
    model.freeze_bn()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(v2_cfg.get("lr_reliability", 1e-4)), weight_decay=float(v2_cfg.get("weight_decay", 1e-4)))
    loader = DataLoader(train_ds, batch_size=int(v2_cfg.get("batch_size", 32)), shuffle=True, num_workers=4, drop_last=True, pin_memory=torch.cuda.is_available())
    rows: list[dict[str, Any]] = []
    epochs = int(v2_cfg.get("epochs_reliability", 1))
    beta = float(v2_cfg.get("beta", 4.0))
    for epoch in range(1, epochs + 1):
        model.train()
        model.freeze_bn()
        total = 0.0
        steps = 0
        for images, *_ in loader:
            images = images.to(device, non_blocking=True)
            out = model(images, beta=beta)
            target = target_q[None, :].expand_as(out["reliability"])
            loss = reliability_proxy_loss(out["reliability"], target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
            steps += 1
        rows.append({"variant": "reliability_head", "epoch": epoch, "loss": total / max(1, steps), "steps": steps, "target_q_mean": float(target_q.mean().detach().cpu()), "target_q_std": float(target_q.std(unbiased=False).detach().cpu())})
    ckpt = RAB_ROOT / "checkpoints" / "rab_v2_reliability_best.pth"
    torch.save({"model_state_dict": model.state_dict(), "variant": "rab_v2_reliability", "num_classes": num_classes, "config": v2_cfg, "quality_target": target_q.detach().cpu().numpy()}, ckpt)
    train_codes = extract_rab_codes(model, train_ds, int(v2_cfg.get("eval_batch_size", 64)), device, beta=beta)
    test_codes = extract_rab_codes(model, test_ds, int(v2_cfg.get("eval_batch_size", 64)), device, beta=beta)
    train_path = RAB_ROOT / "cache" / "rab_v2_reliability_train_codes.npz"
    test_path = RAB_ROOT / "cache" / "rab_v2_reliability_test_codes.npz"
    np.savez_compressed(train_path, **train_codes)
    np.savez_compressed(test_path, **test_codes)
    rel = np.asarray(test_codes["reliability"], dtype=np.float32)
    rel_rows = [
        {
            "block_id": block,
            "block_reliability_mean": float(np.mean(rel[:, block])),
            "block_reliability_std": float(np.std(rel[:, block])),
            "proxy_target": float(target_q[block].detach().cpu()),
            "collapse_score": float(abs(np.mean(rel[:, block]) - 0.5)),
        }
        for block in range(rel.shape[1])
    ]
    write_csv(RAB_ROOT / "results" / "rab_v2_reliability_eval.csv", rel_rows)
    return {"checkpoint": ckpt, "caches": {"train": train_path, "test": test_path}, "training_rows": rows, "quality": quality}


if __name__ == "__main__":
    cfg = read_json(RAB_ROOT / "configs" / "rab_default.json", default={}) or {}
    dummy = {"checkpoints": {"head_only": RAB_ROOT / "checkpoints" / "rab_v1_head_only_best.pth"}, "caches": {"head_only": {"train": RAB_ROOT / "cache" / "rab_v1_head_only_train_codes.npz"}}}
    train_rab_v2(cfg, dummy)

