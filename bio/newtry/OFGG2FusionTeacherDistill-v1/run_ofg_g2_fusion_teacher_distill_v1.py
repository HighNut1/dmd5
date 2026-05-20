from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


SCHEME_ROOT = Path(__file__).resolve().parent
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
HELPER_FILE = NEWTRY_ROOT / "OFGScoreDataHubDistill-v1/run_ofg_score_datahub_distill_v1.py"
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
CW_ROOT = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1"
H1_STEP6_CHECKPOINT = NEWTRY_ROOT / "OFGScoreDataHubDistill-v1/checkpoints/H1_datahub_score_soft_step6.pth"

CHECKPOINTS_DIR = SCHEME_ROOT / "checkpoints"
EMBEDDINGS_DIR = SCHEME_ROOT / "embeddings"
RESULTS_DIR = SCHEME_ROOT / "results"

for item in (str(NEWTRY_ROOT), str(NOBIN_ROOT)):
    if item not in sys.path:
        sys.path.insert(0, item)

from common.evaluate_embeddings import evaluate_embeddings  # noqa: E402
from src.distance_metrics import compute_distance, selected_indices_by_user  # noqa: E402


def load_helper():
    spec = importlib.util.spec_from_file_location("ofg_datahub_helper", str(HELPER_FILE))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load helper module: {HELPER_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = load_helper()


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


def read_pair_indices(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = CW_ROOT / "cache" / f"pairs_{split}.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (
        np.asarray([int(row["left_index"]) for row in rows], dtype=np.int64),
        np.asarray([int(row["right_index"]) for row in rows], dtype=np.int64),
        np.asarray([int(row["label"]) for row in rows], dtype=np.int8),
    )


def robust_fit(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(arr)),
        "iqr": max(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1e-8),
    }


def compute_teacher_norm_params() -> dict[str, Any]:
    with np.load(H.OFG_G2_TRAIN_NPZ, allow_pickle=True) as data:
        z = np.asarray(data["prebinary_z"], dtype=np.float32)
        users = np.asarray(data["user_ids"]).astype(str)
    left, right, _labels = read_pair_indices("calibration")
    selected, selected_info = selected_indices_by_user(users, H.NOBIN_CONFIG, int(z.shape[1]))
    soft_spec = {"representation_type": "soft_tanh_beta", "beta": 10.0, "selected_dims_used": True, "effective_dim": 768}
    ternary_spec = {"representation_type": "ternary_code", "tau": 0.02, "selected_dims_used": True, "effective_dim": 768}
    soft_dist, _ = compute_distance(z, users, left, right, soft_spec, selected_by_user=selected)
    ternary_dist, _ = compute_distance(z, users, left, right, ternary_spec, selected_by_user=selected)
    return {
        "soft_b10": robust_fit(soft_dist),
        "ternary_t02": robust_fit(ternary_dist),
        "alpha_soft": 0.05,
        "alpha_ternary": 0.95,
        "selected_info": selected_info,
        "num_calibration_pairs": int(len(left)),
    }


def robust_norm_torch(value: torch.Tensor, params: dict[str, float]) -> torch.Tensor:
    return (value - float(params["median"])) / max(float(params["iqr"]), 1e-8)


def selected_soft_b10_dist(z_a: torch.Tensor, z_b: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    a = z_a.index_select(0, sel)
    b = z_b.index_select(0, sel)
    soft_a = torch.tanh(10.0 * a)
    soft_b = torch.tanh(10.0 * b)
    return torch.mean((1.0 - soft_a * soft_b) * 0.5)


def teacher_ternary_t02_dist(t_a: torch.Tensor, t_b: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    a = t_a.index_select(0, sel)
    b = t_b.index_select(0, sel)
    valid = (torch.abs(a) >= 0.02) & (torch.abs(b) >= 0.02)
    denom = torch.sum(valid.to(a.dtype))
    if float(denom.detach().cpu().item()) <= 0.0:
        return a.sum() * 0.0 + 0.5
    mismatch = ((a >= 0.0) != (b >= 0.0)) & valid
    return torch.sum(mismatch.to(a.dtype)) / denom


def student_ternary_surrogate_dist(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    sel: torch.Tensor,
    *,
    tau: float = 0.02,
    gate_temp: float = 0.015,
    sign_beta: float = 12.0,
) -> torch.Tensor:
    a = z_a.index_select(0, sel)
    b = z_b.index_select(0, sel)
    gate_a = torch.sigmoid((torch.abs(a) - float(tau)) / float(gate_temp))
    gate_b = torch.sigmoid((torch.abs(b) - float(tau)) / float(gate_temp))
    valid_weight = gate_a * gate_b
    mismatch = (1.0 - torch.tanh(float(sign_beta) * a) * torch.tanh(float(sign_beta) * b)) * 0.5
    return torch.sum(valid_weight * mismatch) / torch.clamp(torch.sum(valid_weight), min=1e-6)


def fusion_pair_loss(
    z: torch.Tensor,
    teacher_z: torch.Tensor,
    labels: torch.Tensor,
    users: list[str],
    selected_by_user: dict[str, torch.Tensor],
    norm_params: dict[str, Any],
    *,
    max_pairs: int,
    seed: int,
    component_weight: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    n = int(z.shape[0])
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > int(max_pairs):
        generator = torch.Generator(device=z.device)
        generator.manual_seed(int(seed))
        order = torch.randperm(len(pairs), generator=generator, device=z.device)[: int(max_pairs)].detach().cpu().tolist()
        pairs = [pairs[int(idx)] for idx in order]
    losses: list[torch.Tensor] = []
    fusion_losses: list[torch.Tensor] = []
    component_losses: list[torch.Tensor] = []
    genuine = 0
    impostor = 0
    for i, j in pairs:
        sel = selected_by_user[str(users[i])].to(z.device)
        model_soft = selected_soft_b10_dist(z[i], z[j], sel)
        model_ternary = student_ternary_surrogate_dist(z[i], z[j], sel)
        with torch.no_grad():
            target_soft = selected_soft_b10_dist(teacher_z[i], teacher_z[j], sel)
            target_ternary = teacher_ternary_t02_dist(teacher_z[i], teacher_z[j], sel)
            target_fusion = (
                float(norm_params["alpha_soft"]) * robust_norm_torch(target_soft, norm_params["soft_b10"])
                + float(norm_params["alpha_ternary"]) * robust_norm_torch(target_ternary, norm_params["ternary_t02"])
            )
        model_fusion = (
            float(norm_params["alpha_soft"]) * robust_norm_torch(model_soft, norm_params["soft_b10"])
            + float(norm_params["alpha_ternary"]) * robust_norm_torch(model_ternary, norm_params["ternary_t02"])
        )
        fusion_loss = F.smooth_l1_loss(model_fusion, target_fusion)
        component_loss = F.smooth_l1_loss(model_soft, target_soft) + F.smooth_l1_loss(model_ternary, target_ternary)
        is_genuine = labels[i].item() == labels[j].item()
        weight = 1.25 if is_genuine else 1.0
        genuine += int(is_genuine)
        impostor += int(not is_genuine)
        fusion_losses.append(fusion_loss.detach())
        component_losses.append(component_loss.detach())
        losses.append(float(weight) * (fusion_loss + float(component_weight) * component_loss))
    if not losses:
        zero = z.sum() * 0.0
        return zero, {"num_pairs": 0, "genuine_pairs": 0, "impostor_pairs": 0}
    return sum(losses) / float(len(losses)), {
        "num_pairs": len(losses),
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
        "fusion_loss_mean": float(torch.stack(fusion_losses).mean().detach().cpu().item()),
        "component_loss_mean": float(torch.stack(component_losses).mean().detach().cpu().item()),
    }


def high_conf_teacher_sign_loss(
    z: torch.Tensor,
    teacher_z: torch.Tensor,
    *,
    threshold: float = 0.02,
    margin: float = 0.04,
) -> torch.Tensor:
    mask = torch.abs(teacher_z) >= float(threshold)
    if int(mask.sum().item()) == 0:
        return z.sum() * 0.0
    signed = z * torch.sign(teacher_z).clamp(min=-1.0, max=1.0)
    return torch.mean(F.relu(float(margin) - signed[mask]) ** 2)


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
            "stage": "OFGG2FusionTeacherDistill-v1",
        },
        path,
    )


def run_group(
    group_cfg: dict[str, Any],
    *,
    train_dataset,
    test_dataset,
    targets: dict[str, Any],
    norm_params: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    start_checkpoint = Path(str(group_cfg.get("start_checkpoint", H.ALIGNED_CHECKPOINT)))
    model, criterion, checkpoint_num_classes = H.load_model(start_checkpoint, device)
    trainable_info = H.configure_trainable(model, str(group_cfg["trainable_mode"]))
    loader = H.build_loader(
        train_dataset,
        users_per_batch=int(group_cfg.get("users_per_batch", 4)),
        samples_per_user=int(group_cfg.get("samples_per_user", 4)),
        max_batches=int(group_cfg["max_batches"]),
        seed=int(group_cfg.get("seed", args.seed)),
        num_workers=int(args.num_workers),
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(group_cfg["lr"]),
        weight_decay=float(group_cfg.get("weight_decay", 1e-5)),
    )
    ofg_z_cpu: torch.Tensor = targets["ofg_z"]
    base_z_cpu: torch.Tensor = targets["base_z"]
    ofg_map = targets["ofg_path_to_idx"]
    base_map = targets["base_path_to_idx"]
    selected_by_user = targets["selected_by_user"]
    group_name = str(group_cfg["name"])
    save_steps = sorted({int(item) for item in group_cfg["save_steps"]})
    saved: dict[str, str] = {}
    curve_rows: list[dict[str, Any]] = []
    model.train()
    print(
        f"[group] {group_name} start={start_checkpoint.name} mode={group_cfg['trainable_mode']} lr={group_cfg['lr']} fusion={group_cfg['lambda_fusion']}",
        flush=True,
    )
    for step, (images, labels, batch_users, paths, _) in enumerate(cycle(loader), start=1):
        if step > int(group_cfg["max_batches"]):
            break
        H.freeze_batchnorm(model, affine_trainable=False)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        path_list = [str(item) for item in paths]
        users = [str(item) for item in batch_users]
        ofg_idx = H.batch_indices(path_list, ofg_map)
        base_idx = H.batch_indices(path_list, base_map)
        ofg_z = ofg_z_cpu.index_select(0, ofg_idx).to(device, non_blocking=True)
        base_z = base_z_cpu.index_select(0, base_idx).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        soft, logits = model(images, beta=float(group_cfg.get("beta", 1.0)))
        z = H.prebinary_z(model, images)
        loss_original, loss_cls, loss_quant, loss_balance = criterion(soft, logits, labels)
        loss_fusion, fusion_meta = fusion_pair_loss(
            z,
            ofg_z,
            labels,
            users,
            selected_by_user,
            norm_params,
            max_pairs=int(group_cfg.get("max_pairs", 128)),
            seed=int(group_cfg.get("seed", args.seed)) + int(step),
            component_weight=float(group_cfg.get("component_weight", 0.20)),
        )
        loss_preserve = F.smooth_l1_loss(z, base_z)
        loss_high_conf = H.high_conf_sign_preserve_loss(
            z,
            base_z,
            threshold=float(group_cfg.get("high_conf_threshold", 0.20)),
            margin=float(group_cfg.get("high_conf_margin", 0.04)),
        )
        loss_compact = H.same_user_compactness_loss(z, labels)
        loss_ofg_z = F.smooth_l1_loss(z, ofg_z)
        loss_ofg_soft_b10 = F.mse_loss(torch.tanh(10.0 * z), torch.tanh(10.0 * ofg_z))
        loss_ofg_sign = high_conf_teacher_sign_loss(
            z,
            ofg_z,
            threshold=float(group_cfg.get("ofg_sign_threshold", 0.02)),
            margin=float(group_cfg.get("ofg_sign_margin", 0.04)),
        )
        loss_total = (
            float(group_cfg.get("lambda_original", 1.0)) * loss_original
            + float(group_cfg["lambda_fusion"]) * loss_fusion
            + float(group_cfg["lambda_preserve"]) * loss_preserve
            + float(group_cfg["lambda_high_conf"]) * loss_high_conf
            + float(group_cfg.get("lambda_compact", 0.0)) * loss_compact
            + float(group_cfg.get("lambda_ofg_z", 0.0)) * loss_ofg_z
            + float(group_cfg.get("lambda_ofg_soft_b10", 0.0)) * loss_ofg_soft_b10
            + float(group_cfg.get("lambda_ofg_sign", 0.0)) * loss_ofg_sign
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
            "loss_fusion": float(loss_fusion.detach().cpu().item()),
            "loss_preserve": float(loss_preserve.detach().cpu().item()),
            "loss_high_conf": float(loss_high_conf.detach().cpu().item()),
            "loss_compact": float(loss_compact.detach().cpu().item()),
            "loss_ofg_z": float(loss_ofg_z.detach().cpu().item()),
            "loss_ofg_soft_b10": float(loss_ofg_soft_b10.detach().cpu().item()),
            "loss_ofg_sign": float(loss_ofg_sign.detach().cpu().item()),
            **fusion_meta,
        }
        curve_rows.append(row)
        if step == 1 or step % 5 == 0 or step in save_steps:
            print(
                f"{group_name} step={step} total={row['loss_total']:.6f} orig={row['loss_original']:.6f} fusion={row['loss_fusion']:.6f}",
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
        eval_model = H.load_export_model(Path(ckpt_text), device)
        emb_dir = EMBEDDINGS_DIR / f"{group_name}_{tag}"
        train_npz = emb_dir / "train_embeddings.npz"
        test_npz = emb_dir / "test_embeddings.npz"
        H.export_embeddings(eval_model, train_dataset, train_npz, device=device, batch_size=int(args.export_batch_size), num_workers=int(args.num_workers))
        H.export_embeddings(eval_model, test_dataset, test_npz, device=device, batch_size=int(args.export_batch_size), num_workers=int(args.num_workers))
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
        "norm_params": norm_params,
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
            "name": "F1_aligned_fusion_gentle",
            "trainable_mode": "layer4_head",
            "lr": 2e-7,
            "weight_decay": 1e-5,
            "max_batches": 18,
            "save_steps": [6, 12, 18],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "seed": 20260530,
            "lambda_original": 0.75,
            "lambda_fusion": 0.35,
            "component_weight": 0.20,
            "lambda_preserve": 0.12,
            "lambda_high_conf": 0.05,
            "lambda_compact": 0.02,
            "max_pairs": 128,
        },
        {
            "name": "F2_h1_fusion_refine",
            "start_checkpoint": str(H1_STEP6_CHECKPOINT),
            "trainable_mode": "layer4_head",
            "lr": 4e-8,
            "weight_decay": 1e-5,
            "max_batches": 12,
            "save_steps": [2, 4, 8, 12],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "seed": 20260531,
            "lambda_original": 0.85,
            "lambda_fusion": 0.25,
            "component_weight": 0.20,
            "lambda_preserve": 0.16,
            "lambda_high_conf": 0.06,
            "lambda_compact": 0.02,
            "max_pairs": 128,
        },
        {
            "name": "F3_head_fusion_probe",
            "trainable_mode": "head",
            "lr": 8e-7,
            "weight_decay": 1e-5,
            "max_batches": 14,
            "save_steps": [4, 8, 14],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "seed": 20260532,
            "lambda_original": 0.80,
            "lambda_fusion": 0.45,
            "component_weight": 0.25,
            "lambda_preserve": 0.12,
            "lambda_high_conf": 0.05,
            "lambda_compact": 0.02,
            "max_pairs": 128,
        },
        {
            "name": "F4_h1_sign_soft_refine",
            "start_checkpoint": str(H1_STEP6_CHECKPOINT),
            "trainable_mode": "layer4_head",
            "lr": 2e-8,
            "weight_decay": 1e-5,
            "max_batches": 12,
            "save_steps": [2, 4, 8, 12],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "seed": 20260533,
            "lambda_original": 0.90,
            "lambda_fusion": 0.20,
            "component_weight": 0.20,
            "lambda_preserve": 0.20,
            "lambda_high_conf": 0.08,
            "lambda_compact": 0.02,
            "lambda_ofg_z": 0.02,
            "lambda_ofg_soft_b10": 0.05,
            "lambda_ofg_sign": 0.04,
            "max_pairs": 128,
        },
        {
            "name": "F5_aligned_sign_soft_probe",
            "trainable_mode": "layer4_head",
            "lr": 1e-7,
            "weight_decay": 1e-5,
            "max_batches": 18,
            "save_steps": [6, 12, 18],
            "users_per_batch": 4,
            "samples_per_user": 4,
            "seed": 20260534,
            "lambda_original": 0.80,
            "lambda_fusion": 0.25,
            "component_weight": 0.20,
            "lambda_preserve": 0.16,
            "lambda_high_conf": 0.06,
            "lambda_compact": 0.02,
            "lambda_ofg_z": 0.03,
            "lambda_ofg_soft_b10": 0.08,
            "lambda_ofg_sign": 0.05,
            "max_pairs": 128,
        },
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill calibrated OFG G2 soft/ternary fusion teacher into real HashNet.")
    parser.add_argument("--groups", type=str, default="")
    parser.add_argument("--eval-num-seeds", type=int, default=50)
    parser.add_argument("--export-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260530)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    H.set_seed(int(args.seed))
    for path in (CHECKPOINTS_DIR, EMBEDDINGS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    train_rows = H.read_manifest_rows(H.TRAIN_MANIFEST)
    test_rows = H.read_manifest_rows(H.TEST_MANIFEST)
    train_labels = sorted({str(row["local_finger_id"]) for row in train_rows})
    train_label_map = {label: idx for idx, label in enumerate(train_labels)}
    train_dataset = H.DataHubManifestDataset(train_rows, label_map=train_label_map)
    test_dataset = H.DataHubManifestDataset(test_rows)
    targets = H.load_targets(train_dataset)
    norm_params = compute_teacher_norm_params()
    requested = {item.strip() for item in args.groups.split(",") if item.strip()}
    reports: list[dict[str, Any]] = []
    for group in default_groups():
        if requested and str(group["name"]) not in requested:
            continue
        reports.append(run_group(group, train_dataset=train_dataset, test_dataset=test_dataset, targets=targets, norm_params=norm_params, args=args))
    rows = [row for report in reports for row in report["eval_rows"]]
    write_csv(RESULTS_DIR / "summary_eval_rows.csv", rows)
    best = min(rows, key=lambda row: float(row["final_d4_eer"])) if rows else None
    if best:
        write_json(RESULTS_DIR / "best_candidate.json", best)
        print(f"[best] {best}", flush=True)
    write_json(RESULTS_DIR / "run_report.json", {"norm_params": norm_params, "target_meta": targets["target_meta"], "reports": reports})


if __name__ == "__main__":
    main()
