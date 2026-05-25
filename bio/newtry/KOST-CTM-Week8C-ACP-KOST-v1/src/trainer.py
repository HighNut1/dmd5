"""Fixed-budget ACP-KOST trainer."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from . import ROOT, sha256_file, write_csv
from .acp_model import ACPKOSTModel, configure_trainable
from .image_dataset import FingerprintRowsDataset, collate_batch
from .losses import compute
from .model_init import load_a2_compatible


def _device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable and --allow-cpu not set")


def _save(path: Path, model: torch.nn.Module, exp: dict[str, Any], steps: int, loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "experiment": exp,
            "steps": steps,
            "final_loss": loss,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
            "P1_used_as_initialization": False,
            "single_vector_export": True,
        },
        path,
    )


def _param_groups(model: torch.nn.Module, config: dict[str, Any]) -> list[dict[str, Any]]:
    head, backbone = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone if "backbone.7" in name else head).append(p)
    return [
        {"params": head, "lr": float(config["training"].get("lr_head", 2e-4))},
        {"params": backbone, "lr": float(config["training"].get("lr_backbone", 5e-5))},
    ]


def run(config: dict[str, Any], manifest: dict[str, Any], registry: dict[str, Any], allow_cpu: bool) -> list[dict[str, Any]]:
    device = _device(allow_cpu)
    image_size = int(config.get("model", {}).get("image_size", 96))
    dataset = FingerprintRowsDataset(manifest["train_rows"], image_size=image_size, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=int(config.get("training", {}).get("batch_size", 20)),
        shuffle=True,
        num_workers=int(config.get("training", {}).get("num_workers", 2)),
        drop_last=True,
        collate_fn=collate_batch,
    )
    rows: list[dict[str, Any]] = []
    for exp in registry.get("experiments", []):
        eid = exp["experiment_id"]
        if eid == "E0":
            rows.append({"experiment_id": eid, "status": "no_train_replay", "steps": 0, "final_loss": "", "checkpoint": "", "checkpoint_sha256": "", "skip_reason": "A2 replay baseline"})
            continue
        if exp.get("status") != "registered" or not exp.get("training"):
            rows.append({"experiment_id": eid, "status": exp.get("status", "skipped"), "steps": 0, "final_loss": "", "checkpoint": "", "checkpoint_sha256": "", "skip_reason": exp.get("skip_reason", "")})
            continue
        model = ACPKOSTModel(int(manifest["class_count"]), config, exp)
        init_report = load_a2_compatible(model, config, eid) if exp.get("uses_a2_init") else {"compatible_keys_loaded": 0}
        configure_trainable(model, train_backbone_layer4=True)
        model.to(device)
        model.train()
        opt = torch.optim.AdamW(_param_groups(model, config), weight_decay=float(config.get("training", {}).get("weight_decay", 1e-4)))
        steps = int(exp.get("max_steps", config.get("training", {}).get("max_steps", 2000)))
        status = "trained"
        final_loss = math.nan
        iterator = itertools.cycle(loader)
        for step in range(1, steps + 1):
            batch = next(iterator)
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            domains = batch["domain"].to(device)
            opt.zero_grad(set_to_none=True)
            out = model(images, domains)
            losses = compute(out, labels, config, token_consistency=bool(exp.get("uses_token_consistency")))
            total = losses["total"]
            if not torch.isfinite(total):
                status = "stopped_nan"
                break
            total.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            opt.step()
            final_loss = float(total.detach().cpu())
        ckpt_path = ROOT / "checkpoints" / eid / "last.pth"
        _save(ckpt_path, model, exp, step if steps else 0, final_loss)
        rows.append(
            {
                "experiment_id": eid,
                "status": status,
                "steps": step if steps else 0,
                "max_steps": steps,
                "dynamic_extension": False,
                "final_loss": final_loss if math.isfinite(final_loss) else "",
                "checkpoint": str(ckpt_path.relative_to(ROOT)),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "a2_compatible_keys_loaded": init_report.get("compatible_keys_loaded", 0),
                "skip_reason": "",
            }
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv(ROOT / "results/train_summary.csv", rows, ["experiment_id", "status", "steps", "max_steps", "dynamic_extension", "final_loss", "checkpoint", "checkpoint_sha256", "a2_compatible_keys_loaded", "skip_reason"])
    return rows
