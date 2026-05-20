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
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
MODEL_FILE = BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py"
ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
)
M2_BATCH10 = BQCT_V1_ROOT / "checkpoints/M2_margin_mid_batch10.pth"
OFG_G2_TRAIN_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz"
BASE_TRAIN_NPZ = BQCT_V1_ROOT / "embeddings/Z0_no_train_export_no_train/train_embeddings.npz"

CHECKPOINTS_DIR = SCHEME_ROOT / "checkpoints"
EMBEDDINGS_DIR = SCHEME_ROOT / "embeddings"
RESULTS_DIR = SCHEME_ROOT / "results"

for item in (str(BQCT_V1_ROOT), str(NEWTRY_ROOT), str(NOBIN_ROOT)):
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
from src.distance_metrics import selected_indices_by_user  # noqa: E402


NOBIN_CONFIG = json.loads((NOBIN_ROOT / "configs/no_binarization_default.json").read_text(encoding="utf-8"))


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
    model_module = load_module("ofg_score_distill_export_model", MODEL_FILE)
    payload = torch.load(checkpoint_path, map_location=device)
    state = checkpoint_state_dict(payload)
    num_classes = int(payload.get("checkpoint_num_classes", state["classifier.weight"].shape[0])) if isinstance(payload, dict) else int(state["classifier.weight"].shape[0])
    hash_bit = int(state["hash_layer.fc.weight"].shape[0])
    model = model_module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model


def configure_trainable(model: nn.Module, mode: str) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    if mode == "head":
        modules = [model.hash_layer, model.classifier]
    elif mode == "layer4_head":
        modules = [model.hash_layer, model.classifier]
        for name, parameter in model.backbone.named_parameters():
            if str(name).startswith("7."):
                parameter.requires_grad = True
    elif mode == "all":
        modules = [model]
    else:
        raise ValueError(f"unknown trainable mode: {mode}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    freeze_batchnorm_and_dropout(model, affine_trainable=False)
    return {
        "trainable_mode": str(mode),
        "num_total_params": int(sum(p.numel() for p in model.parameters())),
        "num_trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def prebinary_z(model, images: torch.Tensor) -> torch.Tensor:
    features = model.backbone(images)
    features = features.view(features.size(0), -1)
    return model.hash_layer.fc(features)


def original_path_from_metadata(value: Any, fallback: str) -> str:
    try:
        meta = json.loads(str(value))
        original = meta.get("original_image_path")
        if original:
            return str(original)
    except Exception:
        pass
    return str(fallback)


def load_targets() -> dict[str, Any]:
    with np.load(OFG_G2_TRAIN_NPZ, allow_pickle=True) as ofg, np.load(BASE_TRAIN_NPZ, allow_pickle=True) as base:
        ofg_z = np.asarray(ofg["prebinary_z"], dtype=np.float32)
        ofg_soft = np.asarray(ofg["soft_binary"], dtype=np.float32)
        ofg_users = np.asarray(ofg["user_ids"]).astype(str)
        ofg_paths = np.asarray(ofg["image_paths"]).astype(str)
        ofg_meta = np.asarray(ofg["metadata_json"]).astype(str)
        original_paths = np.asarray([original_path_from_metadata(meta, path) for meta, path in zip(ofg_meta.tolist(), ofg_paths.tolist())])
        base_paths = np.asarray(base["image_paths"]).astype(str)
        base_z = np.asarray(base["z_prebinary"], dtype=np.float32)
    ofg_path_to_idx = {str(path): int(idx) for idx, path in enumerate(original_paths.tolist())}
    base_path_to_idx = {str(path): int(idx) for idx, path in enumerate(base_paths.tolist())}
    missing = [path for path in base_paths.tolist() if path not in ofg_path_to_idx]
    if missing:
        raise RuntimeError(f"missing OFG teacher targets for {len(missing)} canonical paths")
    selected_by_user_np, selected_info = selected_indices_by_user(ofg_users, NOBIN_CONFIG, int(ofg_z.shape[1]))
    return {
        "ofg_z": torch.from_numpy(ofg_z),
        "ofg_soft": torch.from_numpy(ofg_soft),
        "base_z": torch.from_numpy(base_z),
        "ofg_path_to_idx": ofg_path_to_idx,
        "base_path_to_idx": base_path_to_idx,
        "selected_by_user": {str(user): torch.as_tensor(sel, dtype=torch.long) for user, sel in selected_by_user_np.items()},
        "target_meta": {
            "num_targets": int(ofg_z.shape[0]),
            "dim": int(ofg_z.shape[1]),
            "selected_info": selected_info,
            "ofg_abs_mean": float(np.mean(np.abs(ofg_z))),
            "base_abs_mean": float(np.mean(np.abs(base_z))),
        },
    }


def batch_indices(paths: list[str], mapping: dict[str, int]) -> torch.Tensor:
    return torch.as_tensor([mapping[str(path)] for path in paths], dtype=torch.long)


def high_conf_sign_preserve_loss(z: torch.Tensor, base_z: torch.Tensor, *, threshold: float, margin: float) -> torch.Tensor:
    mask = torch.abs(base_z) >= float(threshold)
    if int(mask.sum().item()) == 0:
        return z.sum() * 0.0
    signed = z * torch.sign(base_z).clamp(min=-1.0, max=1.0)
    return torch.mean(F.relu(float(margin) - signed[mask]) ** 2)


def selected_soft_dist(z_a: torch.Tensor, z_b: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    a = z_a.index_select(0, sel)
    b = z_b.index_select(0, sel)
    weights = torch.minimum(torch.abs(a), torch.abs(b)).clamp(max=2.0)
    soft_mismatch = (1.0 - torch.tanh(a) * torch.tanh(b)) * 0.5
    return torch.sum(weights * soft_mismatch) / torch.clamp(torch.sum(weights), min=1e-6)


def teacher_weighted_dist(t_a: torch.Tensor, t_b: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    a = t_a.index_select(0, sel)
    b = t_b.index_select(0, sel)
    weights = torch.minimum(torch.abs(a), torch.abs(b)).clamp(max=2.0)
    mismatch = (a >= 0.0) != (b >= 0.0)
    return torch.sum(weights * mismatch.to(weights.dtype)) / torch.clamp(torch.sum(weights), min=1e-6)


def pair_score_loss(
    z: torch.Tensor,
    teacher_z: torch.Tensor,
    labels: torch.Tensor,
    users: list[str],
    selected_by_user: dict[str, torch.Tensor],
    *,
    max_pairs: int,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    n = int(z.shape[0])
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > int(max_pairs):
        generator = torch.Generator(device=z.device)
        generator.manual_seed(int(seed))
        order = torch.randperm(len(pairs), generator=generator, device=z.device)[: int(max_pairs)].detach().cpu().tolist()
        pairs = [pairs[int(i)] for i in order]
    losses: list[torch.Tensor] = []
    genuine = 0
    impostor = 0
    for i, j in pairs:
        sel = selected_by_user[str(users[i])].to(z.device)
        model_d = selected_soft_dist(z[i], z[j], sel)
        with torch.no_grad():
            target_d = teacher_weighted_dist(teacher_z[i], teacher_z[j], sel)
        weight = 1.2 if labels[i].item() == labels[j].item() else 1.0
        genuine += int(labels[i].item() == labels[j].item())
        impostor += int(labels[i].item() != labels[j].item())
        losses.append(float(weight) * F.smooth_l1_loss(model_d, target_d))
    if not losses:
        return z.sum() * 0.0, {"num_pairs": 0, "genuine_pairs": 0, "impostor_pairs": 0}
    return sum(losses) / float(len(losses)), {"num_pairs": len(losses), "genuine_pairs": genuine, "impostor_pairs": impostor}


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
            "stage": "OFGScoreTeacherDistill-v1",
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
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(group_cfg["lr"]), weight_decay=float(group_cfg.get("weight_decay", 1e-5)))
    ofg_z_cpu: torch.Tensor = targets["ofg_z"]
    ofg_soft_cpu: torch.Tensor = targets["ofg_soft"]
    base_z_cpu: torch.Tensor = targets["base_z"]
    ofg_map = targets["ofg_path_to_idx"]
    base_map = targets["base_path_to_idx"]
    selected_by_user = targets["selected_by_user"]
    group_name = str(group_cfg["name"])
    save_steps = sorted({int(item) for item in group_cfg["save_steps"]})
    saved: dict[str, str] = {}
    curve_rows: list[dict[str, Any]] = []
    model.train()
    sampler = getattr(loader, "batch_sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(int(group_cfg.get("sampler_epoch", 1)))
    print(
        f"[group] {group_name} start={start_checkpoint.name} mode={group_cfg['trainable_mode']} lr={group_cfg['lr']} score={group_cfg['lambda_score']} soft={group_cfg['lambda_ofg_soft']}",
        flush=True,
    )
    for step, (images, labels, batch_users, paths) in enumerate(loader, start=1):
        if step > int(group_cfg["max_batches"]):
            break
        freeze_batchnorm_and_dropout(model, affine_trainable=False)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        path_list = [str(item) for item in paths]
        users = [str(item) for item in batch_users]
        ofg_idx = batch_indices(path_list, ofg_map)
        base_idx = batch_indices(path_list, base_map)
        ofg_z = ofg_z_cpu.index_select(0, ofg_idx).to(device, non_blocking=True)
        ofg_soft = ofg_soft_cpu.index_select(0, ofg_idx).to(device, non_blocking=True)
        base_z = base_z_cpu.index_select(0, base_idx).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images, beta=float(group_cfg.get("beta", 1.0)))
        z = outputs["z"]
        loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_b"], outputs["logits"], labels)
        loss_score, score_meta = pair_score_loss(
            z,
            ofg_z,
            labels,
            users,
            selected_by_user,
            max_pairs=int(group_cfg.get("max_pairs", 128)),
            seed=int(group_cfg.get("seed", args.seed)) + int(step),
        )
        loss_ofg_soft = F.mse_loss(torch.tanh(z), ofg_soft)
        loss_preserve = F.smooth_l1_loss(z, base_z)
        loss_high_conf = high_conf_sign_preserve_loss(
            z,
            base_z,
            threshold=float(group_cfg.get("high_conf_threshold", 0.20)),
            margin=float(group_cfg.get("high_conf_margin", 0.04)),
        )
        loss_total = (
            float(group_cfg.get("lambda_original", 1.0)) * loss_original
            + float(group_cfg["lambda_score"]) * loss_score
            + float(group_cfg["lambda_ofg_soft"]) * loss_ofg_soft
            + float(group_cfg["lambda_preserve"]) * loss_preserve
            + float(group_cfg["lambda_high_conf"]) * loss_high_conf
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
            "loss_score": float(loss_score.detach().cpu().item()),
            "loss_ofg_soft": float(loss_ofg_soft.detach().cpu().item()),
            "loss_preserve": float(loss_preserve.detach().cpu().item()),
            "loss_high_conf": float(loss_high_conf.detach().cpu().item()),
            **score_meta,
        }
        curve_rows.append(row)
        if step == 1 or step % 5 == 0 or step in save_steps:
            print(
                f"{group_name} step={step} total={row['loss_total']:.6f} orig={row['loss_original']:.6f} score={row['loss_score']:.6f} ofg_soft={row['loss_ofg_soft']:.6f}",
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
            f"[eval] {group_name}/{tag} d4={eval_row['final_d4_eer']:.9f} full={eval_row['full1024_gate_eer']:.9f} all={eval_row['allpairs_eer']:.9f} deploy={eval_row['deploy_candidate']}",
            flush=True,
        )
    write_csv(RESULTS_DIR / f"{group_name}_summary_eval_rows.csv", eval_rows)
    best = min(eval_rows, key=lambda row: float(row["final_d4_eer"])) if eval_rows else None
    report = {
        "group": group_name,
        "group_cfg": group_cfg,
        "start_checkpoint": str(start_checkpoint),
        "trainable_info": trainable_info,
        "target_meta": targets["target_meta"],
        "saved": saved,
        "eval_rows": eval_rows,
        "best": best,
    }
    write_json(RESULTS_DIR / f"{group_name}_run_report.json", report)
    return report


def default_groups() -> list[dict[str, Any]]:
    return [
        {
            "name": "S1_aligned_score_soft",
            "trainable_mode": "layer4_head",
            "lr": 2e-7,
            "weight_decay": 1e-5,
            "max_batches": 24,
            "save_steps": [6, 12, 24],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 7,
            "seed": 20260524,
            "lambda_original": 0.8,
            "lambda_score": 0.40,
            "lambda_ofg_soft": 0.08,
            "lambda_preserve": 0.12,
            "lambda_high_conf": 0.05,
            "max_pairs": 128,
        },
        {
            "name": "S2_m2_score_guardrail",
            "start_checkpoint": str(M2_BATCH10),
            "trainable_mode": "layer4_head",
            "lr": 1e-8,
            "weight_decay": 1e-5,
            "max_batches": 12,
            "save_steps": [2, 4, 8, 12],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 31,
            "seed": 20260525,
            "lambda_original": 1.0,
            "lambda_score": 0.25,
            "lambda_ofg_soft": 0.04,
            "lambda_preserve": 0.18,
            "lambda_high_conf": 0.06,
            "max_pairs": 128,
        },
        {
            "name": "S3_head_score_probe",
            "trainable_mode": "head",
            "lr": 8e-7,
            "weight_decay": 1e-5,
            "max_batches": 16,
            "save_steps": [4, 8, 16],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "sampler_epoch": 9,
            "seed": 20260526,
            "lambda_original": 0.9,
            "lambda_score": 0.35,
            "lambda_ofg_soft": 0.06,
            "lambda_preserve": 0.10,
            "lambda_high_conf": 0.04,
            "max_pairs": 128,
        },
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill OFG G2 score teacher into real HashNet.")
    parser.add_argument("--groups", type=str, default="")
    parser.add_argument("--eval-num-seeds", type=int, default=50)
    parser.add_argument("--export-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260524)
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

