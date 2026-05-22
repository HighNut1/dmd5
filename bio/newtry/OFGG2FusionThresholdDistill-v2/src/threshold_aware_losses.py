from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import CACHE_DIR, RESULTS_DIR, write_json


def teacher_score_regression_loss(student_pair_score: torch.Tensor, teacher_fusion_score: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(student_pair_score, teacher_fusion_score)


def teacher_boundary_margin_loss(
    student_pair_score: torch.Tensor,
    labels: torch.Tensor,
    teacher_dev_threshold: float,
    *,
    margin_g: float = 0.05,
    margin_i: float = 0.05,
) -> torch.Tensor:
    labels = labels.to(dtype=torch.long, device=student_pair_score.device)
    genuine_mask = labels == 1
    impostor_mask = labels == 0
    losses: list[torch.Tensor] = []
    if bool(genuine_mask.any()):
        losses.append(F.relu(student_pair_score[genuine_mask] - (float(teacher_dev_threshold) - float(margin_g))).mean())
    if bool(impostor_mask.any()):
        losses.append(F.relu((float(teacher_dev_threshold) + float(margin_i)) - student_pair_score[impostor_mask]).mean())
    if not losses:
        return student_pair_score.sum() * 0.0
    return sum(losses) / float(len(losses))


def teacher_percentile_boundary_loss(
    student_pair_score: torch.Tensor,
    labels: torch.Tensor,
    *,
    genuine_upper: float,
    impostor_lower: float,
) -> torch.Tensor:
    labels = labels.to(dtype=torch.long, device=student_pair_score.device)
    genuine_mask = labels == 1
    impostor_mask = labels == 0
    losses: list[torch.Tensor] = []
    if bool(genuine_mask.any()):
        losses.append(F.relu(student_pair_score[genuine_mask] - float(genuine_upper)).mean())
    if bool(impostor_mask.any()):
        losses.append(F.relu(float(impostor_lower) - student_pair_score[impostor_mask]).mean())
    if not losses:
        return student_pair_score.sum() * 0.0
    return sum(losses) / float(len(losses))


def hard_pair_weighted_loss(
    student_pair_score: torch.Tensor,
    teacher_fusion_score: torch.Tensor,
    labels: torch.Tensor,
    teacher_dev_threshold: float,
    *,
    hard_window: float = 3.0,
    margin_g: float = 0.05,
    margin_i: float = 0.05,
) -> tuple[torch.Tensor, dict[str, int]]:
    labels = labels.to(dtype=torch.long, device=student_pair_score.device)
    teacher_fusion_score = teacher_fusion_score.to(device=student_pair_score.device)
    genuine_hard = (labels == 1) & (teacher_fusion_score >= float(teacher_dev_threshold) - float(hard_window))
    impostor_hard = (labels == 0) & (teacher_fusion_score <= float(teacher_dev_threshold) + float(hard_window))
    hard_mask = genuine_hard | impostor_hard
    if not bool(hard_mask.any()):
        zero = student_pair_score.sum() * 0.0
        return zero, {"num_hard_genuine": 0, "num_hard_impostor": 0}
    hard_loss = teacher_boundary_margin_loss(
        student_pair_score[hard_mask],
        labels[hard_mask],
        teacher_dev_threshold,
        margin_g=margin_g,
        margin_i=margin_i,
    )
    return hard_loss, {
        "num_hard_genuine": int(genuine_hard.sum().detach().cpu().item()),
        "num_hard_impostor": int(impostor_hard.sum().detach().cpu().item()),
    }


def threshold_aware_total_loss(
    student_pair_score: torch.Tensor,
    teacher_fusion_score: torch.Tensor,
    labels: torch.Tensor,
    teacher_dev_threshold: float,
    *,
    lambda_reg: float = 1.0,
    lambda_boundary: float = 0.1,
    lambda_hard: float = 0.2,
    margin_g: float = 0.05,
    margin_i: float = 0.05,
    hard_window: float = 3.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    loss_reg = teacher_score_regression_loss(student_pair_score, teacher_fusion_score)
    loss_boundary = teacher_boundary_margin_loss(
        student_pair_score,
        labels,
        teacher_dev_threshold,
        margin_g=margin_g,
        margin_i=margin_i,
    )
    loss_hard, hard_meta = hard_pair_weighted_loss(
        student_pair_score,
        teacher_fusion_score,
        labels,
        teacher_dev_threshold,
        hard_window=hard_window,
        margin_g=margin_g,
        margin_i=margin_i,
    )
    total = float(lambda_reg) * loss_reg + float(lambda_boundary) * loss_boundary + float(lambda_hard) * loss_hard
    debug = {
        "num_pairs": int(labels.numel()),
        **hard_meta,
        "loss_reg": float(loss_reg.detach().cpu().item()),
        "loss_boundary": float(loss_boundary.detach().cpu().item()),
        "loss_hard": float(loss_hard.detach().cpu().item()),
        "total_loss": float(total.detach().cpu().item()),
    }
    return total, debug


def read_development_scores(max_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    for split in ("calibration", "validation"):
        path = CACHE_DIR / f"teacher_scores_{split}.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                labels.append(int(row["label"]))
                scores.append(float(row["fusion_score"]))
                if len(labels) >= int(max_pairs):
                    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int64)
    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def run_loss_smoke(
    *,
    teacher_dev_threshold: float,
    max_smoke_pairs: int = 512,
    lambda_reg: float = 1.0,
    lambda_boundary: float = 0.1,
    lambda_hard: float = 0.2,
    margin_g: float = 0.05,
    margin_i: float = 0.05,
    hard_window: float = 3.0,
) -> dict[str, Any]:
    teacher_scores_np, labels_np = read_development_scores(int(max_smoke_pairs))
    if teacher_scores_np.size == 0:
        raise RuntimeError("no development teacher scores available for loss smoke")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260521)
    teacher_scores = torch.from_numpy(teacher_scores_np)
    labels = torch.from_numpy(labels_np)
    student_scores = (teacher_scores + 0.01 * torch.randn(teacher_scores.shape, generator=generator)).clone().requires_grad_(True)
    total, debug = threshold_aware_total_loss(
        student_scores,
        teacher_scores,
        labels,
        teacher_dev_threshold,
        lambda_reg=lambda_reg,
        lambda_boundary=lambda_boundary,
        lambda_hard=lambda_hard,
        margin_g=margin_g,
        margin_i=margin_i,
        hard_window=hard_window,
    )
    total.backward()
    finite = bool(torch.isfinite(total).detach().cpu().item()) and bool(torch.isfinite(student_scores.grad).all().detach().cpu().item())
    report = {
        **debug,
        "teacher_score_regression_loss": "SmoothL1(student_pair_score, teacher_fusion_score)",
        "boundary_margin_loss": "development threshold hinge: genuine <= threshold-margin_g, impostor >= threshold+margin_i",
        "hard_pair_loss": "development-only hard genuine/impostor selected from calibration/validation teacher scores",
        "finite": finite,
        "development_only": True,
        "final_test_used_for_loss": False,
    }
    write_json(RESULTS_DIR / "loss_smoke_report.json", report)
    return report
