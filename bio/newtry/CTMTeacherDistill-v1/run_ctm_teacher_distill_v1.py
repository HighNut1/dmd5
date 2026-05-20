from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SCHEME_ROOT = Path(__file__).resolve().parent
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
BQCT_V1_ROOT = BIO_ROOT / "BQCT-Guided-Margin-Retrain-v1"
MODEL_FILE = BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py"

ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
)
TEACHER_TRAIN_NPZ = BIO_ROOT / "CTM-Aware Joint Binary Retrain/v1/embeddings/J2_layer4_fixed_mask_epoch4/train_embeddings.npz"
BASE_TRAIN_NPZ = BQCT_V1_ROOT / "embeddings/Z0_no_train_export_no_train/train_embeddings.npz"
MASK_JSON = BIO_ROOT / "CTM-Aware Joint Binary Retrain/v1/masks/cycle0_mask.json"

CHECKPOINTS_DIR = SCHEME_ROOT / "checkpoints"
EMBEDDINGS_DIR = SCHEME_ROOT / "embeddings"
RESULTS_DIR = SCHEME_ROOT / "results"

for item in (str(BQCT_V1_ROOT), str(NEWTRY_ROOT)):
    if item not in sys.path:
        sys.path.insert(0, item)

from common.evaluate_embeddings import evaluate_embeddings  # noqa: E402
from load_margin_retrain_resources import (  # noqa: E402
    build_dataset_bundle,
    build_sequential_loader,
    build_train_loader,
    freeze_batchnorm_and_dropout,
    load_model_from_checkpoint,
    set_seed,
)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(str(key))
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_state_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        if payload and all(torch.is_tensor(item) for item in payload.values()):
            return payload
    raise ValueError("unsupported checkpoint payload")


def load_export_model(checkpoint_path: Path, device: torch.device):
    model_module = load_module("ctm_teacher_distill_export_model", MODEL_FILE)
    payload = torch.load(checkpoint_path, map_location=device)
    state = checkpoint_state_dict(payload)
    num_classes = int(payload.get("checkpoint_num_classes", state["classifier.weight"].shape[0])) if isinstance(payload, dict) else int(state["classifier.weight"].shape[0])
    hash_bit = int(state["hash_layer.fc.weight"].shape[0])
    model = model_module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model


def prebinary_z(model, images: torch.Tensor) -> torch.Tensor:
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    return model.hash_layer.fc(features)


def configure_trainable(model: nn.Module, mode: str) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    if mode == "head":
        for module_name in ("hash_layer", "classifier"):
            module = getattr(model, module_name)
            for parameter in module.parameters():
                parameter.requires_grad = True
    elif mode == "layer4_head":
        for name, parameter in model.backbone.named_parameters():
            if str(name).startswith("7."):
                parameter.requires_grad = True
        for module_name in ("hash_layer", "classifier"):
            module = getattr(model, module_name)
            for parameter in module.parameters():
                parameter.requires_grad = True
    elif mode == "all":
        for parameter in model.parameters():
            parameter.requires_grad = True
    else:
        raise ValueError(f"unknown trainable mode: {mode}")
    freeze_batchnorm_and_dropout(model, affine_trainable=False)
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return {"trainable_mode": mode, "num_total_params": total, "num_trainable_params": trainable}


def load_targets() -> dict[str, Any]:
    with np.load(TEACHER_TRAIN_NPZ, allow_pickle=True) as teacher, np.load(BASE_TRAIN_NPZ, allow_pickle=True) as base:
        teacher_paths = np.asarray(teacher["image_paths"]).astype(str)
        base_paths = np.asarray(base["image_paths"]).astype(str)
        if teacher_paths.shape != base_paths.shape or not np.all(teacher_paths == base_paths):
            raise RuntimeError("teacher/base train paths are not aligned")
        mask = json.loads(MASK_JSON.read_text(encoding="utf-8"))
        selected = mask.get("selected_indices") or mask.get("selected_bits")
        selected_indices = np.asarray(selected, dtype=np.int64)
        path_to_index = {str(path): int(idx) for idx, path in enumerate(teacher_paths.tolist())}
        teacher_z = np.asarray(teacher["z_prebinary"], dtype=np.float32)
        teacher_soft = np.asarray(teacher["soft_binary"], dtype=np.float32)
        base_z = np.asarray(base["z_prebinary"], dtype=np.float32)
    return {
        "path_to_index": path_to_index,
        "selected_indices": selected_indices,
        "teacher_z": torch.from_numpy(teacher_z),
        "teacher_soft": torch.from_numpy(teacher_soft),
        "base_z": torch.from_numpy(base_z),
        "target_meta": {
            "num_train_targets": int(teacher_z.shape[0]),
            "dim": int(teacher_z.shape[1]),
            "selected_count": int(selected_indices.shape[0]),
            "teacher_selected_abs_delta_mean": float(np.mean(np.abs(teacher_z[:, selected_indices] - base_z[:, selected_indices]))),
            "teacher_sign_flip_vs_base": float(np.mean((teacher_z >= 0.0) != (base_z >= 0.0))),
        },
    }


def batch_target_indices(paths: list[str], path_to_index: dict[str, int]) -> torch.Tensor:
    return torch.as_tensor([path_to_index[str(path)] for path in paths], dtype=torch.long)


def high_conf_sign_preserve_loss(z: torch.Tensor, base_z: torch.Tensor, *, threshold: float, margin: float) -> torch.Tensor:
    mask = torch.abs(base_z) >= float(threshold)
    if int(mask.sum().item()) == 0:
        return z.sum() * 0.0
    signed = z * torch.sign(base_z).clamp(min=-1.0, max=1.0)
    return torch.mean(F.relu(float(margin) - signed[mask]) ** 2)


def selected_pair_loss(z: torch.Tensor, labels: torch.Tensor, selected: torch.Tensor, *, impostor_margin: float, max_pairs: int, seed: int) -> torch.Tensor:
    if int(z.shape[0]) < 2:
        return z.sum() * 0.0
    soft = torch.tanh(z.index_select(dim=1, index=selected))
    grid = torch.triu_indices(int(z.shape[0]), int(z.shape[0]), offset=1, device=z.device)
    same = labels[grid[0]] == labels[grid[1]]
    losses: list[torch.Tensor] = []
    for is_same, offset in ((True, 17), (False, 29)):
        pair_grid = grid[:, same if is_same else ~same].T
        if int(pair_grid.shape[0]) == 0:
            continue
        if int(pair_grid.shape[0]) > int(max_pairs):
            generator = torch.Generator(device=z.device)
            generator.manual_seed(int(seed) + int(offset))
            keep = torch.randperm(int(pair_grid.shape[0]), generator=generator, device=z.device)[: int(max_pairs)]
            pair_grid = pair_grid.index_select(0, keep)
        a = soft.index_select(0, pair_grid[:, 0])
        b = soft.index_select(0, pair_grid[:, 1])
        dist = torch.mean((1.0 - a * b) / 2.0, dim=1)
        if is_same:
            losses.append(torch.mean(dist))
        else:
            losses.append(torch.mean(F.relu(float(impostor_margin) - dist) ** 2))
    if not losses:
        return z.sum() * 0.0
    return sum(losses)


@torch.no_grad()
def export_embeddings(model, dataset, output_path: Path, *, device: torch.device, batch_size: int, num_workers: int) -> None:
    loader = build_sequential_loader(dataset, batch_size=int(batch_size), num_workers=int(num_workers))
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    user_ids: list[str] = []
    image_paths: list[str] = []
    impression_ids: list[int] = []
    model.eval()
    for images, batch_labels, batch_user_ids, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        z = prebinary_z(model, images).detach().cpu().numpy().astype(np.float32, copy=False)
        embeddings.append(z)
        labels.append(np.asarray(batch_labels, dtype=np.int64))
        user_ids.extend([str(item) for item in batch_user_ids])
        for path in batch_paths:
            image_paths.append(str(path))
            stem = Path(str(path)).stem.split("_")
            impression_ids.append(int("".join(ch for ch in stem[1] if ch.isdigit())) if len(stem) > 1 else 0)
    arr = np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=arr,
        prebinary_z=arr,
        hard_binary=(arr >= 0.0).astype(np.uint8),
        labels=np.concatenate(labels, axis=0).astype(np.int64, copy=False),
        user_ids=np.asarray(user_ids, dtype=np.str_),
        image_paths=np.asarray(image_paths, dtype=np.str_),
        impression_ids=np.asarray(impression_ids, dtype=np.int64),
    )


def save_checkpoint(path: Path, *, model, optimizer, group_cfg: dict[str, Any], step: int, checkpoint_num_classes: int, loss_row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "checkpoint_num_classes": int(checkpoint_num_classes),
            "group_config": dict(group_cfg),
            "global_step": int(step),
            "loss_row": dict(loss_row),
            "stage": "CTMTeacherDistill-v1",
            "teacher_train_npz": str(TEACHER_TRAIN_NPZ),
            "base_train_npz": str(BASE_TRAIN_NPZ),
            "mask_json": str(MASK_JSON),
        },
        path,
    )


def run_group(group_cfg: dict[str, Any], targets: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    start_checkpoint = Path(str(group_cfg.get("start_checkpoint", ALIGNED_CHECKPOINT)))
    model, criterion, checkpoint_num_classes = load_model_from_checkpoint(start_checkpoint, device=device)
    trainable_info = configure_trainable(model, str(group_cfg["trainable_mode"]))
    bundle = build_dataset_bundle(checkpoint_num_classes=checkpoint_num_classes)
    loader_cfg = {
        "users_per_batch": int(group_cfg.get("users_per_batch", 4)),
        "samples_per_user": int(group_cfg.get("samples_per_user", 4)),
        "num_workers": int(args.num_workers),
        "max_batches": int(group_cfg["max_batches"]),
        "seed": int(group_cfg.get("seed", args.seed)),
    }
    loader = build_train_loader(bundle.train_dataset, loader_cfg)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(group_cfg["lr"]),
        weight_decay=float(group_cfg.get("weight_decay", 1e-5)),
    )
    selected = torch.as_tensor(targets["selected_indices"], dtype=torch.long, device=device)
    teacher_z_cpu: torch.Tensor = targets["teacher_z"]
    teacher_soft_cpu: torch.Tensor = targets["teacher_soft"]
    base_z_cpu: torch.Tensor = targets["base_z"]
    path_to_index = targets["path_to_index"]

    save_steps = sorted({int(item) for item in group_cfg["save_steps"]})
    curve_rows: list[dict[str, Any]] = []
    saved: dict[str, str] = {}
    group_name = str(group_cfg["name"])
    model.train()
    sampler = getattr(loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(int(group_cfg.get("sampler_epoch", 1)))

    print(
        f"[group] {group_name} mode={group_cfg['trainable_mode']} lr={group_cfg['lr']} "
        f"selected_soft={group_cfg['lambda_selected_soft']} selected_z={group_cfg['lambda_selected_z']} "
        f"preserve={group_cfg['lambda_global_preserve']} pair={group_cfg['lambda_pair']}",
        flush=True,
    )

    for step, (images, labels, _, paths) in enumerate(loader, start=1):
        if step > int(group_cfg["max_batches"]):
            break
        freeze_batchnorm_and_dropout(model, affine_trainable=False)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        indices = batch_target_indices([str(item) for item in paths], path_to_index)
        teacher_z = teacher_z_cpu.index_select(0, indices).to(device, non_blocking=True)
        teacher_soft = teacher_soft_cpu.index_select(0, indices).to(device, non_blocking=True)
        base_z = base_z_cpu.index_select(0, indices).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images, beta=float(group_cfg.get("beta", 1.0)))
        z = outputs["z"]
        loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_b"], outputs["logits"], labels)
        z_sel = z.index_select(dim=1, index=selected)
        teacher_z_sel = teacher_z.index_select(dim=1, index=selected)
        teacher_soft_sel = teacher_soft.index_select(dim=1, index=selected)
        loss_selected_z = F.smooth_l1_loss(z_sel, teacher_z_sel)
        loss_selected_soft = F.mse_loss(torch.tanh(float(group_cfg.get("teacher_beta", 1.0)) * z_sel), teacher_soft_sel)
        loss_global_preserve = F.smooth_l1_loss(z, base_z)
        loss_high_conf = high_conf_sign_preserve_loss(
            z,
            base_z,
            threshold=float(group_cfg.get("high_conf_threshold", 0.20)),
            margin=float(group_cfg.get("high_conf_margin", 0.04)),
        )
        loss_pair = selected_pair_loss(
            z,
            labels,
            selected,
            impostor_margin=float(group_cfg.get("pair_impostor_margin", 0.45)),
            max_pairs=int(group_cfg.get("max_pairs", 128)),
            seed=int(group_cfg.get("seed", args.seed)) + int(step),
        )
        loss_total = (
            float(group_cfg.get("lambda_original", 1.0)) * loss_original
            + float(group_cfg["lambda_selected_z"]) * loss_selected_z
            + float(group_cfg["lambda_selected_soft"]) * loss_selected_soft
            + float(group_cfg["lambda_global_preserve"]) * loss_global_preserve
            + float(group_cfg["lambda_high_conf"]) * loss_high_conf
            + float(group_cfg["lambda_pair"]) * loss_pair
        )
        if not torch.isfinite(loss_total):
            raise RuntimeError(f"non-finite loss at {group_name} step {step}")
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(group_cfg.get("grad_clip_norm", 1.0)))
        optimizer.step()

        row = {
            "group": group_name,
            "step": int(step),
            "loss_total": float(loss_total.detach().cpu().item()),
            "loss_original": float(loss_original.detach().cpu().item()),
            "loss_cls": float(loss_cls.detach().cpu().item()),
            "loss_quant": float(loss_quant.detach().cpu().item()),
            "loss_balance": float(loss_balance.detach().cpu().item()),
            "loss_selected_z": float(loss_selected_z.detach().cpu().item()),
            "loss_selected_soft": float(loss_selected_soft.detach().cpu().item()),
            "loss_global_preserve": float(loss_global_preserve.detach().cpu().item()),
            "loss_high_conf": float(loss_high_conf.detach().cpu().item()),
            "loss_pair": float(loss_pair.detach().cpu().item()),
        }
        curve_rows.append(row)
        if step == 1 or step % 5 == 0 or step in save_steps:
            print(
                f"{group_name} step={step} total={row['loss_total']:.6f} "
                f"orig={row['loss_original']:.6f} z={row['loss_selected_z']:.6f} "
                f"soft={row['loss_selected_soft']:.6f} preserve={row['loss_global_preserve']:.6f}",
                flush=True,
            )
        if step in save_steps:
            tag = f"step{step}"
            ckpt_path = CHECKPOINTS_DIR / f"{group_name}_{tag}.pth"
            save_checkpoint(ckpt_path, model=model, optimizer=optimizer, group_cfg=group_cfg, step=step, checkpoint_num_classes=checkpoint_num_classes, loss_row=row)
            saved[tag] = str(ckpt_path)

    write_csv(RESULTS_DIR / f"{group_name}_training_curve.csv", curve_rows)
    eval_rows: list[dict[str, Any]] = []
    for tag, ckpt_text in saved.items():
        eval_model = load_export_model(Path(ckpt_text), device)
        emb_dir = EMBEDDINGS_DIR / f"{group_name}_{tag}"
        train_npz = emb_dir / "train_embeddings.npz"
        test_npz = emb_dir / "test_embeddings.npz"
        export_embeddings(eval_model, bundle.train_dataset, train_npz, device=device, batch_size=int(args.export_batch_size), num_workers=int(args.num_workers))
        export_embeddings(eval_model, bundle.test_dataset, test_npz, device=device, batch_size=int(args.export_batch_size), num_workers=int(args.num_workers))
        summary = evaluate_embeddings(train_npz, test_npz, RESULTS_DIR / f"{group_name}_{tag}", num_seeds=int(args.eval_num_seeds))
        eval_row = {
            "group": group_name,
            "tag": tag,
            "checkpoint": str(ckpt_text),
            "final_d4_eer": summary["final_d4"]["ctm_weighted_eer"],
            "delta_final_d4": summary["deltas"]["final_d4_eer"],
            "full1024_gate_eer": summary["full1024_gate"]["eer"],
            "allpairs_eer": summary["allpairs"]["eer"],
            "overlap_proxy": summary["allpairs"]["overlap_proxy"],
            "unknown_key_eer": summary["final_d4"]["unknown_key_eer"],
            "revocation": summary["final_d4"]["revocation_unlinkability"],
            "deploy_candidate": summary["passes"]["deploy_candidate"],
        }
        eval_rows.append(eval_row)
        print(
            f"[eval] {group_name}/{tag} d4={eval_row['final_d4_eer']:.9f} "
            f"delta={eval_row['delta_final_d4']:.9f} full={eval_row['full1024_gate_eer']:.9f} "
            f"all={eval_row['allpairs_eer']:.9f} deploy={eval_row['deploy_candidate']}",
            flush=True,
        )
    write_csv(RESULTS_DIR / f"{group_name}_summary_eval_rows.csv", eval_rows)
    best = min(eval_rows, key=lambda row: float(row["final_d4_eer"])) if eval_rows else None
    report = {
        "group": group_name,
        "group_cfg": group_cfg,
        "start_checkpoint": str(start_checkpoint),
        "target_meta": targets["target_meta"],
        "trainable_info": trainable_info,
        "saved": saved,
        "eval_rows": eval_rows,
        "best": best,
    }
    write_json(RESULTS_DIR / f"{group_name}_run_report.json", report)
    return report


def default_groups() -> list[dict[str, Any]]:
    return [
        {
            "name": "D1_head_soft_preserve",
            "trainable_mode": "head",
            "lr": 1e-6,
            "weight_decay": 1e-5,
            "max_batches": 20,
            "save_steps": [5, 10, 20],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 1,
            "seed": 20260520,
            "beta": 1.0,
            "teacher_beta": 1.0,
            "lambda_original": 1.0,
            "lambda_selected_z": 0.02,
            "lambda_selected_soft": 0.02,
            "lambda_global_preserve": 0.05,
            "lambda_high_conf": 0.01,
            "lambda_pair": 0.0,
        },
        {
            "name": "D2_layer4_soft_preserve",
            "trainable_mode": "layer4_head",
            "lr": 2e-7,
            "weight_decay": 1e-5,
            "max_batches": 20,
            "save_steps": [5, 10, 20],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 1,
            "seed": 20260520,
            "beta": 1.0,
            "teacher_beta": 1.0,
            "lambda_original": 1.0,
            "lambda_selected_z": 0.02,
            "lambda_selected_soft": 0.02,
            "lambda_global_preserve": 0.08,
            "lambda_high_conf": 0.02,
            "lambda_pair": 0.0,
        },
        {
            "name": "D3_layer4_pair_gentle",
            "trainable_mode": "layer4_head",
            "lr": 1e-7,
            "weight_decay": 1e-5,
            "max_batches": 20,
            "save_steps": [5, 10, 20],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 3,
            "seed": 20260521,
            "beta": 1.0,
            "teacher_beta": 1.0,
            "lambda_original": 1.0,
            "lambda_selected_z": 0.015,
            "lambda_selected_soft": 0.015,
            "lambda_global_preserve": 0.08,
            "lambda_high_conf": 0.02,
            "lambda_pair": 0.01,
            "pair_impostor_margin": 0.45,
            "max_pairs": 128,
        },
        {
            "name": "D4_layer4_teacher_strong",
            "trainable_mode": "layer4_head",
            "lr": 3e-7,
            "weight_decay": 1e-5,
            "max_batches": 30,
            "save_steps": [5, 10, 20, 30],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 5,
            "seed": 20260522,
            "beta": 1.0,
            "teacher_beta": 1.0,
            "lambda_original": 0.8,
            "lambda_selected_z": 0.08,
            "lambda_selected_soft": 0.08,
            "lambda_global_preserve": 0.12,
            "lambda_high_conf": 0.05,
            "lambda_pair": 0.006,
            "pair_impostor_margin": 0.45,
            "max_pairs": 128,
        },
        {
            "name": "D5_m2_teacher_guardrail",
            "start_checkpoint": str(BQCT_V1_ROOT / "checkpoints/M2_margin_mid_batch10.pth"),
            "trainable_mode": "layer4_head",
            "lr": 1e-8,
            "weight_decay": 1e-5,
            "max_batches": 12,
            "save_steps": [2, 4, 8, 12],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 21,
            "seed": 20260523,
            "beta": 1.0,
            "teacher_beta": 1.0,
            "lambda_original": 1.0,
            "lambda_selected_z": 0.04,
            "lambda_selected_soft": 0.04,
            "lambda_global_preserve": 0.16,
            "lambda_high_conf": 0.05,
            "lambda_pair": 0.004,
            "pair_impostor_margin": 0.45,
            "max_pairs": 128,
        },
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CTM teacher distillation from Joint-v1 proxy embeddings.")
    parser.add_argument("--groups", type=str, default="")
    parser.add_argument("--eval-num-seeds", type=int, default=50)
    parser.add_argument("--export-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))
    for path in (CHECKPOINTS_DIR, EMBEDDINGS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    targets = load_targets()
    requested = {item.strip() for item in args.groups.split(",") if item.strip()}
    reports: list[dict[str, Any]] = []
    for group in default_groups():
        if requested and str(group["name"]) not in requested:
            continue
        reports.append(run_group(group, targets, args))
    rows = [row for report in reports for row in report["eval_rows"]]
    write_csv(RESULTS_DIR / "summary_eval_rows.csv", rows)
    best = min(rows, key=lambda row: float(row["final_d4_eer"])) if rows else None
    if best:
        write_json(RESULTS_DIR / "best_candidate.json", best)
        print(f"[best] {best}", flush=True)
    write_json(RESULTS_DIR / "run_report.json", {"target_meta": targets["target_meta"], "reports": reports})


if __name__ == "__main__":
    main()
