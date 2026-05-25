"""Training loop for pre-registered Week6B candidates."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from . import ROOT, sha256_file, write_csv
from .candidate_registry import CANDIDATES
from .image_dataset_builder import Week6BImageDataset, collate_batch
from .local_global_model import build_model, configure_trainable
from .model_init import load_init
from .pair_sampler import build_sampler
from .training_losses import compute_losses


def _device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable and --allow-cpu not set")


def _save_checkpoint(path: Path, model: torch.nn.Module, candidate: dict[str, Any], steps: int, final_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "candidate": candidate,
            "steps": steps,
            "final_loss": final_loss,
            "week6b_checkpoint": True,
            "DB1_final_used_for_training": False,
            "DB2_accessed": False,
        },
        path,
    )


def run(
    config: dict[str, Any],
    data_manifest: dict[str, Any],
    init_report: dict[str, Any],
    max_steps: int,
    allow_cpu: bool,
    skip_training: bool = False,
) -> list[dict[str, Any]]:
    device = _device(allow_cpu)
    train_cfg = config.get("training", {})
    batch_size = int(train_cfg.get("batch_size", 24))
    num_workers = int(train_cfg.get("num_workers", 2))
    image_size = int(train_cfg.get("image_size", 96))
    dataset = Week6BImageDataset(data_manifest["train_rows"], image_size=image_size, augment=True)
    rows: list[dict[str, Any]] = []

    for candidate in CANDIDATES:
        name = candidate["name"]
        ckpt_path = ROOT / "checkpoints" / name / "last.pth"
        log_path = ROOT / "logs" / f"{name}_loss.csv"
        if not candidate.get("training"):
            model = build_model(candidate, data_manifest["num_train_classes"])
            load_init(model, init_report)
            _save_checkpoint(ckpt_path, model, candidate, 0, math.nan)
            rows.append(
                {
                    "candidate": name,
                    "steps": 0,
                    "final_loss": "",
                    "grad_ok": True,
                    "checkpoint": str(ckpt_path.relative_to(ROOT)),
                    "checkpoint_sha256": sha256_file(ckpt_path),
                    "status": "no_train_replay",
                    "trainable_params": 0,
                }
            )
            continue
        if skip_training:
            rows.append({"candidate": name, "steps": 0, "final_loss": "", "grad_ok": False, "checkpoint": "", "checkpoint_sha256": "", "status": "skipped_by_cli", "trainable_params": 0})
            continue

        model = build_model(candidate, data_manifest["num_train_classes"])
        load_init(model, init_report)
        param_info = configure_trainable(model, bool(train_cfg.get("train_backbone_layer4", True)))
        model.to(device)
        model.train()
        sampler = build_sampler(data_manifest["train_rows"], name)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            collate_fn=collate_batch,
        )
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=float(train_cfg.get("lr", 3e-4)), weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
        fieldnames = ["step", "total", "id", "supcon", "pair", "quant", "domain", "active", "local_consistency", "grad_norm"]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_rows: list[dict[str, Any]] = []
        final_loss = math.nan
        grad_ok = True
        status = "trained"
        iterator = itertools.cycle(loader)
        for step in range(1, max_steps + 1):
            batch = next(iterator)
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            domains = batch["domain"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            outputs = model(images)
            losses = compute_losses(outputs, labels, domains, config.get("loss_weights", {}), name)
            total = losses["total"]
            if not torch.isfinite(total):
                status = "stopped_nan"
                grad_ok = False
                break
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=5.0)
            if not torch.isfinite(grad_norm):
                grad_ok = False
                status = "stopped_bad_grad"
                break
            opt.step()
            final_loss = float(total.detach().cpu())
            if step % int(train_cfg.get("log_every", 50)) == 0 or step == 1 or step == max_steps:
                log_rows.append(
                    {
                        "step": step,
                        "total": final_loss,
                        "id": float(losses["id"].detach().cpu()),
                        "supcon": float(losses["supcon"].detach().cpu()),
                        "pair": float(losses["pair"].detach().cpu()),
                        "quant": float(losses["quant"].detach().cpu()),
                        "domain": float(losses["domain"].detach().cpu()),
                        "active": float(losses["active"].detach().cpu()),
                        "local_consistency": float(losses["local_consistency"].detach().cpu()),
                        "grad_norm": float(grad_norm.detach().cpu()),
                    }
                )
        write_csv(log_path, log_rows, fieldnames)
        _save_checkpoint(ckpt_path, model.cpu(), candidate, step if "step" in locals() else 0, final_loss)
        rows.append(
            {
                "candidate": name,
                "steps": step if "step" in locals() else 0,
                "final_loss": final_loss,
                "grad_ok": grad_ok,
                "checkpoint": str(ckpt_path.relative_to(ROOT)),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "status": status,
                "trainable_params": param_info["trainable_params"],
            }
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_csv(ROOT / "results/train_summary.csv", rows, ["candidate", "steps", "final_loss", "grad_ok", "checkpoint", "checkpoint_sha256", "status", "trainable_params"])
    return rows

