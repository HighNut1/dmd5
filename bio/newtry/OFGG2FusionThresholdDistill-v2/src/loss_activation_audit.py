from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import BIO_ROOT, RESULTS_DIR, write_csv, write_json
from .distill_dataset import image_to_tensor
from .distill_trainer import resolve_device
from .h1_model_loader import configure_trainable, freeze_batchnorm, load_h1_model, prebinary_z
from .student_score_probe import CALIBRATION_THRESHOLD, load_distance_metrics


PHASE0B_DIR = RESULTS_DIR / "phase0b"
DEV_PAIR_CSV = PHASE0B_DIR / "student_teacher_dev_pairs.csv"
HARD_K128 = PHASE0B_DIR / "hard_pairs_k128.csv"
H1_TRAIN_EMBEDDINGS = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz"
NOBIN_CONFIG = BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json"


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in (
            "label",
            "left_index",
            "right_index",
            "hard_rank",
        ):
            if key in row and row[key] != "":
                row[key] = int(row[key])
        for key in (
            "teacher_fusion_score",
            "student_soft_selected_score",
            "student_hard_selected_score",
            "teacher_tail_percentile",
            "student_tail_percentile",
        ):
            if key in row and row[key] != "":
                row[key] = float(row[key])
    return rows


def score_alignment_from_dev(rows: list[dict[str, Any]]) -> dict[str, float]:
    teacher = np.asarray([float(row["teacher_fusion_score"]) for row in rows], dtype=np.float64)
    student = np.asarray([float(row["student_soft_selected_score"]) for row in rows], dtype=np.float64)
    return {
        "teacher_median": float(np.median(teacher)),
        "teacher_iqr": max(float(np.percentile(teacher, 75) - np.percentile(teacher, 25)), 1e-8),
        "student_median": float(np.median(student)),
        "student_iqr": max(float(np.percentile(student, 75) - np.percentile(student, 25)), 1e-8),
    }


def align_student_score_torch(score: torch.Tensor, params: dict[str, float]) -> torch.Tensor:
    return (score - float(params["student_median"])) / float(params["student_iqr"]) * float(params["teacher_iqr"]) + float(params["teacher_median"])


def align_student_score_np(score: np.ndarray, params: dict[str, float]) -> np.ndarray:
    return ((score - float(params["student_median"])) / float(params["student_iqr"]) * float(params["teacher_iqr"]) + float(params["teacher_median"])).astype(np.float32)


def percentile_boundaries(dev_rows: list[dict[str, Any]], params: dict[str, float]) -> dict[str, float]:
    labels = np.asarray([int(row["label"]) for row in dev_rows], dtype=np.int8)
    student_raw = np.asarray([float(row["student_soft_selected_score"]) for row in dev_rows], dtype=np.float32)
    student_aligned = align_student_score_np(student_raw, params)
    return {
        "student_aligned_genuine_p95": float(np.percentile(student_aligned[labels == 1], 95)),
        "student_aligned_genuine_p99": float(np.percentile(student_aligned[labels == 1], 99)),
        "student_aligned_impostor_p1": float(np.percentile(student_aligned[labels == 0], 1)),
        "student_aligned_impostor_p5": float(np.percentile(student_aligned[labels == 0], 5)),
    }


def choose_hard_rows(rows: list[dict[str, Any]], max_pairs: int) -> list[dict[str, Any]]:
    genuine = [row for row in rows if int(row["label"]) == 1]
    impostor = [row for row in rows if int(row["label"]) == 0]
    half = max(1, int(max_pairs) // 2)
    return genuine[:half] + impostor[: max(1, int(max_pairs) - half)]


def load_h1_train_npz() -> dict[str, Any]:
    data = np.load(H1_TRAIN_EMBEDDINGS, allow_pickle=True)
    return {
        "z": np.asarray(data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"], dtype=np.float32),
        "user_ids": np.asarray(data["user_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str),
    }


def selected_by_user() -> dict[str, torch.Tensor]:
    dm = load_distance_metrics()
    h1 = load_h1_train_npz()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    selected_np, _info = dm.selected_indices_by_user(h1["user_ids"], config, int(h1["z"].shape[1]))
    return {str(user): torch.as_tensor(indices, dtype=torch.long) for user, indices in selected_np.items()}


def selected_pair_scores(z: torch.Tensor, users: list[str], left_pos: torch.Tensor, right_pos: torch.Tensor, selected: dict[str, torch.Tensor]) -> torch.Tensor:
    soft = torch.tanh(z)
    scores: list[torch.Tensor] = []
    for left, right in zip(left_pos.tolist(), right_pos.tolist()):
        sel = selected[str(users[int(left)])].to(z.device)
        a = soft[int(left)].index_select(0, sel)
        b = soft[int(right)].index_select(0, sel)
        scores.append(torch.mean((1.0 - a * b) * 0.5))
    return torch.stack(scores)


def boundary_threshold_loss(score: torch.Tensor, labels: torch.Tensor, threshold: float, margin: float = 0.05) -> torch.Tensor:
    genuine = labels == 1
    impostor = labels == 0
    losses: list[torch.Tensor] = []
    if bool(genuine.any()):
        losses.append(F.relu(score[genuine] - (float(threshold) - float(margin))).mean())
    if bool(impostor.any()):
        losses.append(F.relu((float(threshold) + float(margin)) - score[impostor]).mean())
    if not losses:
        return score.sum() * 0.0
    return sum(losses) / float(len(losses))


def boundary_percentile_loss(score: torch.Tensor, labels: torch.Tensor, boundaries: dict[str, float]) -> torch.Tensor:
    genuine = labels == 1
    impostor = labels == 0
    losses: list[torch.Tensor] = []
    if bool(genuine.any()):
        losses.append(F.relu(score[genuine] - float(boundaries["student_aligned_genuine_p95"])).mean())
    if bool(impostor.any()):
        losses.append(F.relu(float(boundaries["student_aligned_impostor_p5"]) - score[impostor]).mean())
    if not losses:
        return score.sum() * 0.0
    return sum(losses) / float(len(losses))


def preservation_loss(
    z: torch.Tensor,
    baseline: torch.Tensor,
    users: list[str],
    selected: dict[str, torch.Tensor],
    *,
    selected_multiplier: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss_all = F.smooth_l1_loss(z, baseline)
    selected_losses: list[torch.Tensor] = []
    flip_rates: list[torch.Tensor] = []
    for idx, user in enumerate(users):
        sel = selected[str(user)].to(z.device)
        selected_losses.append(F.smooth_l1_loss(z[idx].index_select(0, sel), baseline[idx].index_select(0, sel)))
        flip_rates.append(((z[idx].index_select(0, sel) >= 0.0) != (baseline[idx].index_select(0, sel) >= 0.0)).to(torch.float32).mean())
    loss_selected = torch.stack(selected_losses).mean()
    confident = torch.abs(baseline) >= 0.02
    sign_proxy = F.relu(0.02 - z * torch.sign(baseline).clamp(min=-1.0, max=1.0))[confident].mean() if bool(confident.any()) else z.sum() * 0.0
    loss = loss_all + float(selected_multiplier) * loss_selected + sign_proxy
    return loss, {
        "loss_preserve_all": float(loss_all.detach().cpu().item()),
        "loss_preserve_selected": float(loss_selected.detach().cpu().item()),
        "loss_sign_preserve_proxy": float(sign_proxy.detach().cpu().item()),
        "selected_bit_flip_proxy": float(torch.stack(flip_rates).mean().detach().cpu().item()),
    }


def grad_norms(model: torch.nn.Module) -> dict[str, float]:
    head_sq = 0.0
    layer4_sq = 0.0
    total_sq = 0.0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = float(torch.sum(parameter.grad.detach() ** 2).cpu().item())
        total_sq += value
        if name.startswith("hash_layer") or name.startswith("classifier"):
            head_sq += value
        if name.startswith("backbone.7."):
            layer4_sq += value
    return {
        "grad_norm_head": head_sq ** 0.5,
        "grad_norm_layer4": layer4_sq ** 0.5,
        "grad_norm_total": total_sq ** 0.5,
    }


def run_loss_activation_audit(
    *,
    device: str = "cuda",
    allow_cpu: bool = False,
    max_pairs: int = 64,
    lambda_reg: float = 1.0,
    lambda_boundary: float = 0.1,
    lambda_hard: float = 0.2,
    lambda_preserve: float = 5.0,
    selected_preserve_multiplier: float = 2.0,
) -> dict[str, Any]:
    PHASE0B_DIR.mkdir(parents=True, exist_ok=True)
    dev_rows = read_csv_rows(DEV_PAIR_CSV)
    hard_rows = choose_hard_rows(read_csv_rows(HARD_K128), int(max_pairs))
    params = score_alignment_from_dev(dev_rows)
    boundaries = percentile_boundaries(dev_rows, params)
    h1 = load_h1_train_npz()
    selected = selected_by_user()
    unique_indices = sorted({int(row["left_index"]) for row in hard_rows} | {int(row["right_index"]) for row in hard_rows})
    pos_by_index = {idx: pos for pos, idx in enumerate(unique_indices)}
    images = torch.stack([image_to_tensor(str(h1["image_paths"][idx])) for idx in unique_indices], dim=0)
    baseline_z = torch.from_numpy(h1["z"][unique_indices])
    users = [str(h1["user_ids"][idx]) for idx in unique_indices]
    left_pos = torch.as_tensor([pos_by_index[int(row["left_index"])] for row in hard_rows], dtype=torch.long)
    right_pos = torch.as_tensor([pos_by_index[int(row["right_index"])] for row in hard_rows], dtype=torch.long)
    labels = torch.as_tensor([int(row["label"]) for row in hard_rows], dtype=torch.long)
    teacher = torch.as_tensor([float(row["teacher_fusion_score"]) for row in hard_rows], dtype=torch.float32)

    actual_device = resolve_device(device, allow_cpu=allow_cpu)
    model, _meta = load_h1_model(device=actual_device)
    configure_trainable(model, "layer4_head")
    model.train()
    freeze_batchnorm(model, affine_trainable=False)
    images = images.to(actual_device)
    baseline_z = baseline_z.to(actual_device)
    labels = labels.to(actual_device)
    teacher = teacher.to(actual_device)
    left_pos = left_pos.to(actual_device)
    right_pos = right_pos.to(actual_device)

    model.zero_grad(set_to_none=True)
    z = prebinary_z(model, images)
    student_raw = selected_pair_scores(z, users, left_pos, right_pos, selected)
    student_aligned = align_student_score_torch(student_raw, params)
    loss_reg = F.smooth_l1_loss(student_aligned, teacher)
    loss_boundary_threshold = boundary_threshold_loss(student_aligned, labels, CALIBRATION_THRESHOLD)
    loss_boundary_percentile = boundary_percentile_loss(student_aligned, labels, boundaries)
    loss_hard = loss_reg + loss_boundary_percentile
    loss_preserve, preserve_meta = preservation_loss(z, baseline_z, users, selected, selected_multiplier=float(selected_preserve_multiplier))
    total = (
        float(lambda_reg) * loss_reg
        + float(lambda_boundary) * (loss_boundary_threshold + loss_boundary_percentile)
        + float(lambda_hard) * loss_hard
        + float(lambda_preserve) * loss_preserve
    )
    total.backward()
    norms = grad_norms(model)
    finite = bool(torch.isfinite(total).detach().cpu().item())
    nonzero_grad = bool(norms["grad_norm_head"] > 0.0)
    report = {
        "loss_reg": float(loss_reg.detach().cpu().item()),
        "loss_boundary_threshold": float(loss_boundary_threshold.detach().cpu().item()),
        "loss_boundary_percentile": float(loss_boundary_percentile.detach().cpu().item()),
        "loss_hard": float(loss_hard.detach().cpu().item()),
        "loss_preserve": float(loss_preserve.detach().cpu().item()),
        "total_loss": float(total.detach().cpu().item()),
        **norms,
        **preserve_meta,
        "num_pairs_used": int(labels.numel()),
        "num_hard_pairs_used": int(labels.numel()),
        "num_hard_genuine_used": int((labels == 1).sum().detach().cpu().item()),
        "num_hard_impostor_used": int((labels == 0).sum().detach().cpu().item()),
        "finite": finite,
        "nonzero_grad": nonzero_grad,
        "loss_activation_pass": bool(
            finite
            and float(loss_reg.detach().cpu().item()) > 0.0
            and float(loss_hard.detach().cpu().item()) > 0.0
            and float(loss_boundary_percentile.detach().cpu().item()) > 0.0
            and norms["grad_norm_head"] > 0.0
        ),
        "threshold_mode_note": "threshold mode may be inactive on the easy development split"
        if float(loss_boundary_threshold.detach().cpu().item()) == 0.0
        else "threshold mode active",
        "score_alignment": params,
        "percentile_boundaries": boundaries,
        "lambda_reg": float(lambda_reg),
        "lambda_boundary": float(lambda_boundary),
        "lambda_hard": float(lambda_hard),
        "lambda_preserve": float(lambda_preserve),
        "selected_preserve_multiplier": float(selected_preserve_multiplier),
        "final_test_used": False,
    }
    write_json(PHASE0B_DIR / "loss_activation_report.json", report)
    write_csv(PHASE0B_DIR / "loss_activation_debug.csv", [report])
    return report

