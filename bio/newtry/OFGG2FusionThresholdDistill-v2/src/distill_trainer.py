from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import BIO_ROOT, CHECKPOINTS_DIR, EMBEDDINGS_DIR, REPORTS_DIR, RESULTS_DIR, write_csv, write_json
from .distill_dataset import build_smoke_batch, image_to_tensor
from .h1_model_loader import H1_CHECKPOINT, configure_trainable, freeze_batchnorm, load_h1_model, prebinary_z, student_pair_distance
from .threshold_aware_losses import threshold_aware_total_loss


def resolve_device(requested: str, *, allow_cpu: bool) -> torch.device:
    requested = str(requested or "cuda")
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    if requested.startswith("cuda") and not allow_cpu:
        raise RuntimeError("CUDA requested but unavailable; pass --allow-cpu for smoke fallback")
    return torch.device("cpu")


def count_trainable_params(checkpoint_path: Path, device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    model, _meta = load_h1_model(checkpoint_path, device)
    head_info = configure_trainable(model, "head_only")
    layer4_info = configure_trainable(model, "layer4_head")
    del model
    return head_info, layer4_info


def run_trainer_scaffold_smoke(
    *,
    checkpoint_path: Path | None = None,
    device: str = "cuda",
    allow_cpu: bool = False,
    teacher_dev_threshold: float = -3.942713499069214,
    max_smoke_pairs: int = 512,
    trainable_scope: str = "head_only",
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path or H1_CHECKPOINT)
    actual_device = resolve_device(device, allow_cpu=allow_cpu)
    head_info, layer4_info = count_trainable_params(checkpoint_path, actual_device)
    model, model_meta = load_h1_model(checkpoint_path, actual_device)
    trainable_info = configure_trainable(model, trainable_scope)
    model.train()
    batch = build_smoke_batch(users=2, samples_per_user=2)
    images = batch["images"].to(actual_device)
    pair_left = batch["pair_left"][: int(max_smoke_pairs)].to(actual_device)
    pair_right = batch["pair_right"][: int(max_smoke_pairs)].to(actual_device)
    pair_labels = batch["pair_labels"][: int(max_smoke_pairs)].to(actual_device)
    teacher_targets = torch.where(
        pair_labels == 1,
        torch.full_like(pair_labels, float(teacher_dev_threshold) - 0.10, dtype=torch.float32),
        torch.full_like(pair_labels, float(teacher_dev_threshold) + 0.10, dtype=torch.float32),
    ).to(actual_device)

    model.zero_grad(set_to_none=True)
    z = prebinary_z(model, images)
    student_scores = student_pair_distance(z, pair_left, pair_right)
    total_loss, loss_debug = threshold_aware_total_loss(
        student_scores,
        teacher_targets,
        pair_labels,
        teacher_dev_threshold,
        lambda_reg=1.0,
        lambda_boundary=0.1,
        lambda_hard=0.2,
        hard_window=3.0,
    )
    one_batch_forward_ok = bool(student_scores.numel() > 0)
    one_batch_loss_finite = bool(torch.isfinite(total_loss).detach().cpu().item())
    total_loss.backward()
    grad_finite = True
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            grad_finite = grad_finite and bool(torch.isfinite(parameter.grad).all().detach().cpu().item())
    report = {
        "model_loaded": bool(model_meta["model_loaded"]),
        "checkpoint_path": str(checkpoint_path),
        "device": str(actual_device),
        "trainable_param_count_head_only": int(head_info["num_trainable_params"]),
        "trainable_param_count_layer4_head": int(layer4_info["num_trainable_params"]),
        "active_trainable_info": trainable_info,
        "one_batch_forward_ok": one_batch_forward_ok,
        "one_batch_loss_finite": one_batch_loss_finite,
        "one_batch_grad_finite": grad_finite,
        "one_batch_loss": float(total_loss.detach().cpu().item()),
        "loss_debug": loss_debug,
        "num_images": int(batch["num_rows"]),
        "num_pairs": int(pair_labels.numel()),
        "optimizer_step_run": False,
        "no_checkpoint_saved": True,
        "checkpoint_saved": False,
        "training_started": False,
        "final_test_used_for_training": False,
    }
    write_json(RESULTS_DIR / "trainer_scaffold_smoke.json", report)
    return report


PHASE0B_DIR = RESULTS_DIR / "phase0b"
MICRO_DIR = RESULTS_DIR / "micro_matrix"
TRAIN_MANIFEST = BIO_ROOT / "DataHub/v1/manifests/splits/fvc2004_current_finetune_train.csv"
TEST_MANIFEST = BIO_ROOT / "DataHub/v1/manifests/splits/fvc2004_current_final_test.csv"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_hard_manifest(k: int) -> list[dict[str, Any]]:
    path = PHASE0B_DIR / f"hard_pairs_k{int(k)}.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["label"] = int(row["label"])
        row["left_index"] = int(row["left_index"])
        row["right_index"] = int(row["right_index"])
        row["teacher_fusion_score"] = float(row["teacher_fusion_score"])
    return rows


def balanced_sample(rows: list[dict[str, Any]], *, batch_pairs: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(int(seed))
    genuine = [row for row in rows if int(row["label"]) == 1]
    impostor = [row for row in rows if int(row["label"]) == 0]
    half = max(1, int(batch_pairs) // 2)
    out = rng.sample(genuine, k=min(half, len(genuine))) + rng.sample(impostor, k=min(int(batch_pairs) - half, len(impostor)))
    rng.shuffle(out)
    return out


def load_h1_train_npz() -> dict[str, Any]:
    path = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz"
    data = np.load(path, allow_pickle=True)
    return {
        "z": np.asarray(data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"], dtype=np.float32),
        "user_ids": np.asarray(data["user_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str),
    }


def load_phase0b_loss_params() -> dict[str, Any]:
    report = __import__("json").loads((PHASE0B_DIR / "loss_activation_report.json").read_text(encoding="utf-8"))
    return {
        "score_alignment": report["score_alignment"],
        "percentile_boundaries": report["percentile_boundaries"],
        "selected_preserve_multiplier": float(report.get("selected_preserve_multiplier", 2.0)),
    }


def selected_by_user() -> dict[str, torch.Tensor]:
    from .loss_activation_audit import selected_by_user as _selected_by_user

    return _selected_by_user()


def align_student_score(score: torch.Tensor, params: dict[str, float]) -> torch.Tensor:
    return (score - float(params["student_median"])) / float(params["student_iqr"]) * float(params["teacher_iqr"]) + float(params["teacher_median"])


def selected_scores(z: torch.Tensor, users: list[str], left_pos: torch.Tensor, right_pos: torch.Tensor, selected: dict[str, torch.Tensor]) -> torch.Tensor:
    soft = torch.tanh(z)
    out: list[torch.Tensor] = []
    for left, right in zip(left_pos.tolist(), right_pos.tolist()):
        sel = selected[str(users[int(left)])].to(z.device)
        a = soft[int(left)].index_select(0, sel)
        b = soft[int(right)].index_select(0, sel)
        out.append(torch.mean((1.0 - a * b) * 0.5))
    return torch.stack(out)


def boundary_threshold_loss(score: torch.Tensor, labels: torch.Tensor, threshold: float = -3.942713499069214) -> torch.Tensor:
    genuine = labels == 1
    impostor = labels == 0
    losses: list[torch.Tensor] = []
    if bool(genuine.any()):
        losses.append(F.relu(score[genuine] - (float(threshold) - 0.05)).mean())
    if bool(impostor.any()):
        losses.append(F.relu((float(threshold) + 0.05) - score[impostor]).mean())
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
    return {"grad_norm_head": head_sq**0.5, "grad_norm_layer4": layer4_sq**0.5, "grad_norm_total": total_sq**0.5}


def batch_from_pair_rows(pair_rows: list[dict[str, Any]], h1: dict[str, Any]) -> dict[str, Any]:
    unique_indices = sorted({int(row["left_index"]) for row in pair_rows} | {int(row["right_index"]) for row in pair_rows})
    pos_by_index = {idx: pos for pos, idx in enumerate(unique_indices)}
    return {
        "unique_indices": unique_indices,
        "images": torch.stack([image_to_tensor(str(h1["image_paths"][idx])) for idx in unique_indices], dim=0),
        "baseline_z": torch.from_numpy(h1["z"][unique_indices]),
        "users": [str(h1["user_ids"][idx]) for idx in unique_indices],
        "left_pos": torch.as_tensor([pos_by_index[int(row["left_index"])] for row in pair_rows], dtype=torch.long),
        "right_pos": torch.as_tensor([pos_by_index[int(row["right_index"])] for row in pair_rows], dtype=torch.long),
        "labels": torch.as_tensor([int(row["label"]) for row in pair_rows], dtype=torch.long),
        "teacher": torch.as_tensor([float(row["teacher_fusion_score"]) for row in pair_rows], dtype=torch.float32),
    }


def state_delta_norm(model: torch.nn.Module, initial: dict[str, torch.Tensor]) -> dict[str, float]:
    total_sq = 0.0
    selected_sq = 0.0
    selected_rows = None
    if "hash_layer.fc.weight" in initial:
        selected_rows = torch.arange(initial["hash_layer.fc.weight"].shape[0], dtype=torch.long)
    for name, parameter in model.state_dict().items():
        if name not in initial or not torch.is_floating_point(parameter):
            continue
        delta = parameter.detach().cpu() - initial[name]
        total_sq += float(torch.sum(delta**2).item())
        if name == "hash_layer.fc.weight" and selected_rows is not None:
            selected_sq += float(torch.sum(delta.index_select(0, selected_rows) ** 2).item())
        if name == "hash_layer.fc.bias" and selected_rows is not None:
            selected_sq += float(torch.sum(delta.index_select(0, selected_rows) ** 2).item())
    return {"parameter_delta_norm": total_sq**0.5, "selected_dim_delta_norm": selected_sq**0.5}


def safe_checkpoint_path(candidate_name: str, *, phase_subdir: str | None = None) -> Path:
    root = CHECKPOINTS_DIR / str(phase_subdir) if phase_subdir else CHECKPOINTS_DIR
    path = root / str(candidate_name) / f"{candidate_name}_last.pth"
    resolved = path.resolve()
    if CHECKPOINTS_DIR.resolve() not in resolved.parents:
        raise RuntimeError(f"checkpoint path outside v2 dir: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def align_student_score_np(score: np.ndarray, params: dict[str, float]) -> np.ndarray:
    return ((score - float(params["student_median"])) / float(params["student_iqr"]) * float(params["teacher_iqr"]) + float(params["teacher_median"])).astype(np.float32)


def pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])


@torch.no_grad()
def hard_metrics_for_model(
    model: torch.nn.Module | None,
    *,
    h1: dict[str, Any],
    hard_rows: list[dict[str, Any]],
    selected: dict[str, torch.Tensor],
    loss_params: dict[str, Any],
    device: torch.device,
    max_pairs: int = 64,
) -> dict[str, float]:
    rows = balanced_sample(hard_rows, batch_pairs=int(max_pairs), seed=20260520)
    teacher_np = np.asarray([float(row["teacher_fusion_score"]) for row in rows], dtype=np.float32)
    if model is None:
        student_np = np.asarray([float(row["student_soft_selected_score"]) for row in rows], dtype=np.float32)
        aligned_np = align_student_score_np(student_np, loss_params["score_alignment"])
        labels_np = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
        boundaries = loss_params["percentile_boundaries"]
        loss_reg = float(np.mean(np.where(np.abs(aligned_np - teacher_np) < 1.0, 0.5 * (aligned_np - teacher_np) ** 2, np.abs(aligned_np - teacher_np) - 0.5)))
        genuine = labels_np == 1
        impostor = labels_np == 0
        loss_boundary = 0.0
        parts = []
        if np.any(genuine):
            parts.append(float(np.maximum(aligned_np[genuine] - float(boundaries["student_aligned_genuine_p95"]), 0.0).mean()))
        if np.any(impostor):
            parts.append(float(np.maximum(float(boundaries["student_aligned_impostor_p5"]) - aligned_np[impostor], 0.0).mean()))
        if parts:
            loss_boundary = float(sum(parts) / len(parts))
        return {
            "hard_pair_loss": loss_reg + loss_boundary,
            "dev_teacher_student_corr": pearson_np(teacher_np, aligned_np),
        }
    batch = batch_from_pair_rows(rows, h1)
    images = batch["images"].to(device)
    left_pos = batch["left_pos"].to(device)
    right_pos = batch["right_pos"].to(device)
    z = prebinary_z(model, images)
    student_raw = selected_scores(z, batch["users"], left_pos, right_pos, selected)
    student_aligned = align_student_score(student_raw, loss_params["score_alignment"])
    labels = batch["labels"].to(device)
    teacher = batch["teacher"].to(device)
    loss_reg = F.smooth_l1_loss(student_aligned, teacher)
    loss_boundary = boundary_percentile_loss(student_aligned, labels, loss_params["percentile_boundaries"])
    return {
        "hard_pair_loss": float((loss_reg + loss_boundary).detach().cpu().item()),
        "dev_teacher_student_corr": pearson_np(teacher.detach().cpu().numpy(), student_aligned.detach().cpu().numpy()),
    }


def train_micro_candidate(
    candidate: dict[str, Any],
    *,
    device: str = "cuda",
    allow_cpu: bool = False,
    batch_pairs: int = 32,
    phase_subdir: str | None = None,
    results_subdir: str = "micro_matrix",
    reports_subdir: str | None = None,
) -> dict[str, Any]:
    name = str(candidate["name"])
    actual_device = resolve_device(device, allow_cpu=allow_cpu)
    model, meta = load_h1_model(H1_CHECKPOINT, actual_device)
    trainable_info = configure_trainable(model, str(candidate["scope"]))
    initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items() if torch.is_floating_point(value)}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(candidate["lr"]), weight_decay=1e-5)
    h1 = load_h1_train_npz()
    selected = selected_by_user()
    loss_params = load_phase0b_loss_params()
    hard_rows = read_hard_manifest(int(candidate["hard_k"]))
    hard_before = hard_metrics_for_model(
        None,
        h1=h1,
        hard_rows=hard_rows,
        selected=selected,
        loss_params=loss_params,
        device=actual_device,
        max_pairs=min(64, int(batch_pairs) * 2),
    )
    curve_rows: list[dict[str, Any]] = []
    status = "trained"
    stop_reason = ""
    model.train()
    seed_base = int(candidate.get("seed", 20260521))
    for step in range(1, int(candidate["steps"]) + 1):
        freeze_batchnorm(model, affine_trainable=False)
        pair_rows = balanced_sample(hard_rows, batch_pairs=int(batch_pairs), seed=seed_base + int(step))
        batch = batch_from_pair_rows(pair_rows, h1)
        images = batch["images"].to(actual_device)
        baseline_z = batch["baseline_z"].to(actual_device)
        labels = batch["labels"].to(actual_device)
        teacher = batch["teacher"].to(actual_device)
        left_pos = batch["left_pos"].to(actual_device)
        right_pos = batch["right_pos"].to(actual_device)
        optimizer.zero_grad(set_to_none=True)
        z = prebinary_z(model, images)
        student_raw = selected_scores(z, batch["users"], left_pos, right_pos, selected)
        student_aligned = align_student_score(student_raw, loss_params["score_alignment"])
        loss_reg = F.smooth_l1_loss(student_aligned, teacher)
        loss_boundary_threshold = boundary_threshold_loss(student_aligned, labels)
        loss_boundary_percentile = boundary_percentile_loss(student_aligned, labels, loss_params["percentile_boundaries"])
        loss_hard = loss_reg + loss_boundary_percentile
        loss_preserve, preserve_meta = preservation_loss(
            z,
            baseline_z,
            batch["users"],
            selected,
            selected_multiplier=float(loss_params["selected_preserve_multiplier"]),
        )
        total = (
            float(candidate["lambda_reg"]) * loss_reg
            + float(candidate["lambda_boundary"]) * (loss_boundary_threshold + loss_boundary_percentile)
            + float(candidate["lambda_hard"]) * loss_hard
            + float(candidate["lambda_preserve"]) * loss_preserve
        )
        if not bool(torch.isfinite(total).detach().cpu().item()):
            status = "failed"
            stop_reason = "NaN or non-finite loss"
            break
        total.backward()
        norms = grad_norms(model)
        if norms["grad_norm_total"] <= 0.0:
            status = "failed"
            stop_reason = "no grad"
            break
        if norms["grad_norm_total"] > 100.0:
            status = "failed"
            stop_reason = "grad explosion"
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        curve_rows.append(
            {
                "candidate": name,
                "step": step,
                "loss_total": float(total.detach().cpu().item()),
                "loss_reg": float(loss_reg.detach().cpu().item()),
                "loss_boundary_threshold": float(loss_boundary_threshold.detach().cpu().item()),
                "loss_boundary_percentile": float(loss_boundary_percentile.detach().cpu().item()),
                "loss_hard": float(loss_hard.detach().cpu().item()),
                "loss_preserve": float(loss_preserve.detach().cpu().item()),
                **norms,
                **preserve_meta,
                "num_pairs": int(labels.numel()),
                "num_genuine": int((labels == 1).sum().detach().cpu().item()),
                "num_impostor": int((labels == 0).sum().detach().cpu().item()),
            }
        )
    delta_meta = state_delta_norm(model, initial_state)
    hard_after = hard_metrics_for_model(
        model if status == "trained" else None,
        h1=h1,
        hard_rows=hard_rows,
        selected=selected,
        loss_params=loss_params,
        device=actual_device,
        max_pairs=min(64, int(batch_pairs) * 2),
    )
    ckpt_path = safe_checkpoint_path(name, phase_subdir=phase_subdir)
    if status == "trained":
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "checkpoint_num_classes": int(meta["num_classes"]),
                "candidate": candidate,
                "trainable_info": trainable_info,
                "stage": "OFGG2FusionThresholdDistill-v2",
                "final_test_used_for_training": False,
            },
            ckpt_path,
        )
    else:
        ckpt_path = Path("")
    curve_dir = RESULTS_DIR / str(results_subdir)
    report_dir = REPORTS_DIR / str(reports_subdir) if reports_subdir else REPORTS_DIR
    curve_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_csv(curve_dir / f"{name}_train_curve.csv", curve_rows)
    report = {
        "candidate": candidate,
        "status": status,
        "stop_reason": stop_reason,
        "checkpoint_path": str(ckpt_path) if ckpt_path else "",
        "checkpoint_saved": bool(status == "trained"),
        "checkpoint_path_inside_v2": bool(status == "trained"),
        "trainable_info": trainable_info,
        "num_curve_rows": int(len(curve_rows)),
        "last_curve_row": curve_rows[-1] if curve_rows else {},
        **delta_meta,
        "hard_pair_loss_before": hard_before["hard_pair_loss"],
        "hard_pair_loss_after": hard_after["hard_pair_loss"],
        "dev_teacher_student_corr_before": hard_before["dev_teacher_student_corr"],
        "dev_teacher_student_corr_after": hard_after["dev_teacher_student_corr"],
        "final_test_used_for_training": False,
    }
    write_json(report_dir / f"{name}_train_report.json", report)
    return {"model": model, "report": report}


@torch.no_grad()
def export_embeddings_for_model(
    model: torch.nn.Module,
    *,
    candidate_name: str,
    device: torch.device,
    batch_size: int = 128,
    phase_subdir: str | None = None,
) -> dict[str, str]:
    root = EMBEDDINGS_DIR / str(phase_subdir) if phase_subdir else EMBEDDINGS_DIR
    out_dir = root / str(candidate_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    def export_one(manifest: Path, split: str) -> Path:
        rows = read_rows(manifest)
        labels = {user: idx for idx, user in enumerate(sorted({str(row["local_finger_id"]) for row in rows}))}
        embeddings: list[np.ndarray] = []
        out_labels: list[int] = []
        users: list[str] = []
        paths: list[str] = []
        impressions: list[int] = []
        model.eval()
        for start in range(0, len(rows), int(batch_size)):
            batch_rows = rows[start : start + int(batch_size)]
            images = torch.stack([image_to_tensor(str(row["standard_image_path"])) for row in batch_rows], dim=0).to(device)
            z = prebinary_z(model, images).detach().cpu().numpy().astype(np.float32)
            embeddings.append(z)
            for row in batch_rows:
                user = str(row["local_finger_id"])
                users.append(user)
                paths.append(str(row["standard_image_path"]))
                impressions.append(int(float(row.get("impression_id") or 0)))
                out_labels.append(int(labels[user]))
        arr = np.concatenate(embeddings, axis=0)
        output = out_dir / f"{split}_embeddings.npz"
        np.savez_compressed(
            output,
            embeddings=arr,
            prebinary_z=arr,
            hard_binary=(arr >= 0.0).astype(np.uint8),
            labels=np.asarray(out_labels, dtype=np.int64),
            user_ids=np.asarray(users, dtype=np.str_),
            image_paths=np.asarray(paths, dtype=np.str_),
            impression_ids=np.asarray(impressions, dtype=np.int64),
        )
        return output

    train_npz = export_one(TRAIN_MANIFEST, "train")
    test_npz = export_one(TEST_MANIFEST, "test")
    return {"train_npz": str(train_npz), "test_npz": str(test_npz)}
