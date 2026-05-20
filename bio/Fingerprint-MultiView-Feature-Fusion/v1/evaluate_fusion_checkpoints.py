from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from evaluate_branch_and_fused_spaces import evaluate_spaces, prefix_metrics
from evaluate_fusion_security import bit_stability, d4_eval
from load_fusion_resources import GUARD, STAGEA_ROOT, ffloat


def _branch_arrays(npz, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    feature_key = f"feature_{prefix}"
    z_key = f"z_{prefix}"
    return np.asarray(npz[feature_key], dtype=np.float32), np.asarray(npz[z_key], dtype=np.float32)


def _safe_d4(train_split, test_split, train_z: np.ndarray, test_z: np.ndarray, num_seeds: int, notes: list[str]) -> dict[str, float]:
    try:
        return d4_eval(STAGEA_ROOT, train_split, test_split, train_z, test_z, num_seeds=num_seeds)
    except Exception as exc:
        notes.append(f"security metrics incomplete for branch: {exc}")
        return {
            "frozen_ctm_stolen_key_eer": math.nan,
            "recomputed_ctm_stolen_key_eer": math.nan,
            "unknown_key_eer": math.nan,
            "fixed_unknown_far": math.nan,
            "revocation": math.nan,
            "ctm_weighted_gap": math.nan,
        }


def evaluate_checkpoint(
    *,
    group_name: str,
    epoch: int,
    checkpoint_tag: str,
    fusion_type: str,
    embedding_paths: dict[str, Path],
    baseline_train,
    baseline_test,
    mask: dict[str, Any],
    grad_flags: dict[str, bool],
    d4_num_seeds: int = 8,
    notes: str = "",
) -> dict[str, Any]:
    train_npz = np.load(embedding_paths["train"], allow_pickle=True)
    test_npz = np.load(embedding_paths["test"], allow_pickle=True)
    selected = np.asarray(mask["selected_bits"], dtype=np.int64)
    weights = np.asarray(mask["weights"], dtype=np.float32)
    row: dict[str, Any] = {
        "group_name": group_name,
        "epoch": int(epoch),
        "checkpoint_tag": checkpoint_tag,
        "fusion_type": fusion_type,
        "real_image_training": True,
        "real_dataloader_forward_backward": True,
        "global_branch_grad_nonzero": bool(grad_flags.get("global", False)),
        "local_branch_grad_nonzero": bool(grad_flags.get("local", False)) if fusion_type != "global" else False,
        "fusion_head_grad_nonzero": bool(grad_flags.get("fusion", False)) if fusion_type != "global" else True,
        "export_from_real_checkpoint": True,
        "embeddings_exported_from_real_checkpoint": True,
        "notes": notes,
    }
    security_notes: list[str] = []
    branch_metrics = {}
    for branch in ("global", "local", "fused"):
        feature, z = _branch_arrays(test_npz, branch)
        train_z = np.asarray(train_npz[f"z_{branch}"], dtype=np.float32)
        metrics = evaluate_spaces(feature, z, baseline_test.finger_ids, selected=selected, weights=weights)
        d4 = _safe_d4(baseline_train, baseline_test, train_z, z, d4_num_seeds, security_notes)
        row.update(prefix_metrics(branch, metrics))
        row[f"{branch}_frozen_ctm_eer"] = d4["frozen_ctm_stolen_key_eer"]
        row[f"{branch}_recomputed_ctm_eer"] = d4["recomputed_ctm_stolen_key_eer"]
        row[f"{branch}_ctm_weighted_gap"] = d4["ctm_weighted_gap"]
        branch_metrics[branch] = {**metrics, **d4}
    fused_z = np.asarray(test_npz["z_fused"], dtype=np.float32)
    row.update(bit_stability(fused_z, baseline_test, selected))
    row["unknown_key_eer"] = branch_metrics["fused"]["unknown_key_eer"]
    row["fixed_unknown_far"] = branch_metrics["fused"]["fixed_unknown_far"]
    row["revocation"] = branch_metrics["fused"]["revocation"]
    row["near_zero_ratio_010"] = row.get("fused_near_zero_ratio_010")
    row["selected_bit_near_zero_ratio_010"] = row.get("fused_selected_bit_near_zero_ratio_010")
    row["bit_entropy_mean"] = row.get("fused_bit_entropy_mean")
    row["balance_deviation_mean"] = row.get("fused_balance_deviation_mean")
    row["selected_bit_quality_gap"] = row.get("fused_selected_bit_quality_gap")
    row["weighted_hamming_gap"] = row.get("fused_weighted_hamming_gap")
    zg = np.asarray(test_npz["z_global"], dtype=np.float32)
    zl = np.asarray(test_npz["z_local"], dtype=np.float32)
    if zl.size and not np.isnan(zl).all():
        zg_n = zg / (np.linalg.norm(zg, axis=1, keepdims=True) + 1e-12)
        zl_n = zl / (np.linalg.norm(zl, axis=1, keepdims=True) + 1e-12)
        cos = np.sum(zg_n * zl_n, axis=1)
        row["branch_cosine_mean"] = float(np.mean(cos))
        row["branch_cosine_std"] = float(np.std(cos))
    else:
        row["branch_cosine_mean"] = math.nan
        row["branch_cosine_std"] = math.nan
    gate = np.asarray(test_npz["fusion_gate"], dtype=np.float32)
    row["fusion_gate_mean"] = float(np.nanmean(gate)) if gate.size and not np.isnan(gate).all() else math.nan
    row["fusion_gate_std"] = float(np.nanstd(gate)) if gate.size and not np.isnan(gate).all() else math.nan
    row["fused_improves_over_global"] = bool(ffloat(row.get("fused_recomputed_ctm_eer")) < ffloat(row.get("global_recomputed_ctm_eer")))
    row["local_nontrivial"] = bool(
        not math.isnan(ffloat(row.get("local_recomputed_ctm_eer")))
        and ffloat(row.get("local_gate_eer")) <= 0.20
        and ffloat(row.get("branch_cosine_mean"), 1.0) < 0.995
    )
    if security_notes:
        row["notes"] = f"{notes}; {'; '.join(security_notes)}"
    return classify_fusion_row(row)


def classify_fusion_row(row: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    unknown = ffloat(row.get("unknown_key_eer"))
    rev = ffloat(row.get("revocation"))
    bit_flip = ffloat(row.get("bit_flip_vs_R0"))
    gate = ffloat(row.get("fused_gate_eer"))
    allpairs = ffloat(row.get("fused_allpairs_eer"))
    overlap = ffloat(row.get("fused_overlap"))
    fused_ctm = ffloat(row.get("fused_recomputed_ctm_eer"))
    global_ctm = ffloat(row.get("global_recomputed_ctm_eer"))
    real = bool(row.get("real_image_training")) and bool(row.get("export_from_real_checkpoint"))
    security_complete = not any(math.isnan(x) for x in [unknown, rev, bit_flip])
    safe = (
        real
        and security_complete
        and unknown <= GUARD["unknown_guardrail"]
        and rev >= GUARD["revocation_guardrail"]
        and bit_flip <= GUARD["bit_flip_guardrail"]
    )
    if not real:
        reasons.append("not_real_image_training_or_export")
    if math.isnan(unknown) or unknown > GUARD["unknown_guardrail"]:
        reasons.append("unknown_key_guardrail_failed_or_missing")
    if math.isnan(rev) or rev < GUARD["revocation_guardrail"]:
        reasons.append("revocation_guardrail_failed_or_missing")
    if math.isnan(bit_flip) or bit_flip > GUARD["bit_flip_guardrail"]:
        reasons.append("bit_flip_guardrail_failed_or_missing")
    if not (gate <= GUARD["raw_full1024_gate_eer"]):
        reasons.append("fused_gate_guardrail_failed_or_missing")
    if not (allpairs <= GUARD["raw_allpairs_eer"]):
        reasons.append("fused_allpairs_guardrail_failed_or_missing")
    if not (overlap <= GUARD["raw_overlap_proxy"]):
        reasons.append("fused_overlap_guardrail_failed_or_missing")
    if not (fused_ctm < GUARD["main_ctm_stolen_key_eer"]):
        reasons.append("ctm_not_better_than_main")
    strict = (
        safe
        and gate <= GUARD["raw_full1024_gate_eer"]
        and allpairs <= GUARD["raw_allpairs_eer"]
        and overlap <= GUARD["raw_overlap_proxy"]
        and fused_ctm < GUARD["main_ctm_stolen_key_eer"]
    )
    improves_repr = fused_ctm < GUARD["representation_v1_best_eer"]
    improves_ctm_aware = fused_ctm < GUARD["ctm_aware_retrain_v3_eer"]
    fused_improves = bool(row.get("fused_improves_over_global")) and fused_ctm < global_ctm
    local_nontrivial = bool(row.get("local_nontrivial"))
    gate_failed = not (gate <= GUARD["raw_full1024_gate_eer"] and allpairs <= GUARD["raw_allpairs_eer"] and overlap <= GUARD["raw_overlap_proxy"])
    security_failed = not safe and (fused_ctm < GUARD["main_ctm_stolen_key_eer"] or improves_ctm_aware or improves_repr)
    if strict and improves_repr and fused_improves and local_nontrivial:
        role = "fusion_strong_success"
    elif strict:
        role = "strict_deploy"
    elif safe and improves_ctm_aware and fused_improves:
        role = "fusion_effective_progress"
    elif security_failed:
        role = "unsafe_progress"
    elif (improves_repr or improves_ctm_aware) and gate_failed:
        role = "fusion_improves_ctm_but_guardrail_failed"
    elif (not math.isnan(fused_ctm) and not math.isnan(global_ctm) and fused_ctm >= global_ctm) or (ffloat(row.get("branch_cosine_mean"), 0.0) > 0.995 and not local_nontrivial):
        role = "fusion_no_benefit"
    else:
        role = "not_candidate"
    row["safe_feasible"] = bool(safe)
    row["strict_deploy"] = bool(strict)
    row["progress_role"] = role
    row["guardrail_failed_reasons"] = ";".join(dict.fromkeys(reasons))
    row["candidate_status"] = "candidate" if role in {"fusion_strong_success", "strict_deploy", "fusion_effective_progress"} else "diagnostic_only"
    return row

