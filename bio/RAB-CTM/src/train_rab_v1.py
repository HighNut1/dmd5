from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .feature_extractor import build_image_datasets, extract_rab_codes
from .model_loader import load_resnet34_conv_from_fingerprint_checkpoint
from .rab_losses import binary_approx_loss, bit_balance_loss, block_decorrelation_loss, block_same_triplet_losses
from .rab_model import RABBlockBinaryModel
from .reporting import RAB_ROOT, read_json, write_csv


def train_one_variant(config: dict[str, Any], variant: str, unfreeze_layer4: bool, init_checkpoint: Path | None = None) -> tuple[Path, list[dict[str, Any]]]:
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("device", "auto") != "cpu" else "cpu")
    train_ds, test_ds, num_classes = build_image_datasets(config.get("train_image_dir"), config.get("test_image_dir"))
    backbone = load_resnet34_conv_from_fingerprint_checkpoint(config["final_checkpoint"], device=device)
    model = RABBlockBinaryModel(
        backbone=backbone,
        num_classes=num_classes,
        grid_size=int(config.get("grid_size", 4)),
        block_bits=int(config.get("block_bits", 64)),
        hidden_dim=int(config.get("hidden_dim", 256)),
        reliability=False,
    ).to(device)
    if init_checkpoint and init_checkpoint.exists():
        payload = torch.load(init_checkpoint, map_location="cpu")
        model.load_state_dict(payload["model_state_dict"], strict=False)
    model.freeze_backbone(unfreeze_layer4=unfreeze_layer4)
    model.freeze_bn()
    epochs = int(config.get("epochs_layer4" if unfreeze_layer4 else "epochs_head_only", 1))
    if epochs <= 0:
        out_path = RAB_ROOT / "checkpoints" / f"rab_v1_{variant}_best.pth"
        torch.save({"model_state_dict": model.state_dict(), "variant": variant, "skipped_training": True, "num_classes": num_classes}, out_path)
        return out_path, [{"variant": variant, "epoch": 0, "skipped_training": True}]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(config.get("lr_layer4" if unfreeze_layer4 else "lr_head", 1e-4)), weight_decay=float(config.get("weight_decay", 1e-4)))
    loader = DataLoader(
        train_ds,
        batch_size=int(config.get("batch_size", 32)),
        shuffle=True,
        num_workers=4,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    rows: list[dict[str, Any]] = []
    best_loss = float("inf")
    out_path = RAB_ROOT / "checkpoints" / f"rab_v1_{variant}_best.pth"
    beta = float(config.get("beta", 4.0))
    lambdas = config.get("loss", {})
    for epoch in range(1, epochs + 1):
        model.train()
        model.freeze_bn()
        totals = {"loss": 0.0, "ce": 0.0, "binary": 0.0, "balance": 0.0, "same": 0.0, "triplet": 0.0, "decor": 0.0}
        steps = 0
        for images, labels, *_ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            out = model(images, beta=beta)
            ce = F.cross_entropy(out["logits"], labels)
            binary = binary_approx_loss(out["block_soft"])
            balance = bit_balance_loss(out["block_soft"])
            same, triplet = block_same_triplet_losses(out["block_soft"], labels, margin=float(config.get("triplet_margin", 0.08)))
            decor = block_decorrelation_loss(out["block_soft"])
            loss = (
                float(lambdas.get("ce", 1.0)) * ce
                + float(lambdas.get("binary", 0.02)) * binary
                + float(lambdas.get("balance", 0.02)) * balance
                + float(lambdas.get("block_same", 0.2)) * same
                + float(lambdas.get("block_triplet", 0.2)) * triplet
                + float(lambdas.get("block_decor", 0.03)) * decor
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optimizer.step()
            for key, value in [("loss", loss), ("ce", ce), ("binary", binary), ("balance", balance), ("same", same), ("triplet", triplet), ("decor", decor)]:
                totals[key] += float(value.detach().cpu())
            steps += 1
        row = {"variant": variant, "epoch": epoch, **{key: val / max(1, steps) for key, val in totals.items()}, "steps": steps}
        rows.append(row)
        if row["loss"] < best_loss:
            best_loss = float(row["loss"])
            torch.save({"model_state_dict": model.state_dict(), "variant": variant, "num_classes": num_classes, "config": config, "best_loss": best_loss}, out_path)
    return out_path, rows


def extract_and_cache(config: dict[str, Any], checkpoint_path: Path, variant: str) -> dict[str, Path]:
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("device", "auto") != "cpu" else "cpu")
    train_ds, test_ds, num_classes = build_image_datasets(config.get("train_image_dir"), config.get("test_image_dir"))
    backbone = load_resnet34_conv_from_fingerprint_checkpoint(config["final_checkpoint"], device=device)
    model = RABBlockBinaryModel(backbone, num_classes, int(config.get("grid_size", 4)), int(config.get("block_bits", 64)), hidden_dim=int(config.get("hidden_dim", 256))).to(device)
    payload = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=False)
    model.eval()
    train_payload = extract_rab_codes(model, train_ds, int(config.get("eval_batch_size", 64)), device, beta=float(config.get("beta", 4.0)))
    test_payload = extract_rab_codes(model, test_ds, int(config.get("eval_batch_size", 64)), device, beta=float(config.get("beta", 4.0)))
    train_path = RAB_ROOT / "cache" / f"rab_v1_{variant}_train_codes.npz"
    test_path = RAB_ROOT / "cache" / f"rab_v1_{variant}_test_codes.npz"
    np.savez_compressed(train_path, **train_payload)
    np.savez_compressed(test_path, **test_payload)
    return {"train": train_path, "test": test_path}


def train_rab_v1(config: dict[str, Any]) -> dict[str, Any]:
    v1_cfg = {**config, **config.get("v1", {})}
    head_ckpt, head_rows = train_one_variant(v1_cfg, "head_only", unfreeze_layer4=False)
    layer_ckpt, layer_rows = train_one_variant(v1_cfg, "layer4", unfreeze_layer4=True, init_checkpoint=head_ckpt)
    rows = head_rows + layer_rows
    write_csv(RAB_ROOT / "results" / "rab_v1_training_curves.csv", rows)
    head_cache = extract_and_cache(v1_cfg, head_ckpt, "head_only")
    layer_cache = extract_and_cache(v1_cfg, layer_ckpt, "layer4")
    return {"checkpoints": {"head_only": head_ckpt, "layer4": layer_ckpt}, "caches": {"head_only": head_cache, "layer4": layer_cache}, "curves": rows}


if __name__ == "__main__":
    cfg = read_json(RAB_ROOT / "configs" / "rab_default.json", default={}) or {}
    train_rab_v1(cfg)

