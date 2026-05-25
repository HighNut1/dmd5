"""Smoke trainer for Week7A RMDG groups."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from . import ROOT, sha256_file, write_csv
from .fingerprint_augment import ImageRowsDataset, collate_batch
from .losses import compute
from .model_registry import load_init
from .rmdg_model import build_model, configure_trainable


def _device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable and --allow-cpu not set")


def _save(path: Path, model: torch.nn.Module, group: dict[str, Any], steps: int, loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "group": group,
            "steps": steps,
            "final_loss": loss,
            "DB1_final_used_for_training": False,
            "DB2_accessed": False,
            "single_vector_export": True,
        },
        path,
    )


def _param_groups(model: torch.nn.Module, config: dict[str, Any]) -> list[dict[str, Any]]:
    head = []
    backbone = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone if "backbone.7" in name else head).append(p)
    return [
        {"params": head, "lr": float(config["training"].get("lr_head", 2e-4))},
        {"params": backbone, "lr": float(config["training"].get("lr_backbone", 5e-5))},
    ]


def run(config: dict[str, Any], data_manifest: dict[str, Any], registry: dict[str, Any], init_report: dict[str, Any], allow_cpu: bool) -> list[dict[str, Any]]:
    device = _device(allow_cpu)
    image_size = int(config["training"].get("image_size", 96))
    dataset = ImageRowsDataset(data_manifest["train_rows"], image_size, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"].get("batch_size", 20)),
        shuffle=True,
        num_workers=int(config["training"].get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_batch,
    )
    rows: list[dict[str, Any]] = []
    for group in registry["groups"]:
        name = group["group"]
        ckpt_path = ROOT / "checkpoints" / name / "last.pth"
        if group.get("status") == "skipped_unavailable":
            rows.append({"group": name, "status": "skipped_unavailable", "steps": 0, "final_loss": "", "grad_ok": False, "checkpoint": "", "skip_reason": group.get("skip_reason", "")})
            continue
        model = build_model(group, data_manifest["class_count"])
        load_init(model, init_report)
        if not group.get("training"):
            _save(ckpt_path, model, group, 0, math.nan)
            rows.append({"group": name, "status": "no_train_replay", "steps": 0, "final_loss": "", "grad_ok": True, "checkpoint": str(ckpt_path.relative_to(ROOT)), "checkpoint_sha256": sha256_file(ckpt_path), "skip_reason": ""})
            continue
        configure_trainable(model, bool(config["training"].get("train_backbone_layer4", True)))
        model.to(device)
        model.train()
        opt = torch.optim.AdamW(_param_groups(model, config), weight_decay=float(config["training"].get("weight_decay", 1e-4)))
        steps = int(group.get("steps_smoke", config["training"].get("smoke_steps_default", 2000)))
        log_rows: list[dict[str, Any]] = []
        status = "trained"
        grad_ok = True
        final_loss = math.nan
        iterator = itertools.cycle(loader)
        step = 0
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                domains = batch["domain"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = model(images)
                losses = compute(out, images, labels, domains, config["loss_weights"], name)
                total = losses["total"]
                if not torch.isfinite(total):
                    status = "stopped_nan"
                    grad_ok = False
                    break
                total.backward()
                grad = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                if not torch.isfinite(grad):
                    status = "stopped_bad_grad"
                    grad_ok = False
                    break
                opt.step()
                final_loss = float(total.detach().cpu())
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    status = "stopped_oom"
                    grad_ok = False
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                raise
            if step == 1 or step % int(config["training"].get("log_every", 100)) == 0 or step == steps:
                log_rows.append(
                    {
                        "step": step,
                        "total": final_loss,
                        "id": float(losses["id"].detach().cpu()),
                        "supcon": float(losses["supcon"].detach().cpu()),
                        "pair": float(losses["pair"].detach().cpu()),
                        "local_consistency": float(losses["local_consistency"].detach().cpu()),
                        "enh": float(losses["enh"].detach().cpu()),
                        "coral": float(losses["coral"].detach().cpu()),
                        "domain_grl": float(losses["domain_grl"].detach().cpu()),
                        "quant": float(losses["quant"].detach().cpu()),
                        "grad_norm": float(grad.detach().cpu()),
                        "lr_head": float(config["training"].get("lr_head", 2e-4)),
                        "lr_backbone": float(config["training"].get("lr_backbone", 5e-5)),
                    }
                )
        write_csv(ROOT / "logs" / f"{name}_loss.csv", log_rows, ["step", "total", "id", "supcon", "pair", "local_consistency", "enh", "coral", "domain_grl", "quant", "grad_norm", "lr_head", "lr_backbone"])
        _save(ckpt_path, model.cpu(), group, step, final_loss)
        rows.append({"group": name, "status": status, "steps": step, "final_loss": final_loss, "grad_ok": grad_ok, "checkpoint": str(ckpt_path.relative_to(ROOT)), "checkpoint_sha256": sha256_file(ckpt_path), "skip_reason": ""})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(ROOT / "results/week7a_smoke_train_summary.csv", rows, ["group", "status", "steps", "final_loss", "grad_ok", "checkpoint", "checkpoint_sha256", "skip_reason"])
    return rows

