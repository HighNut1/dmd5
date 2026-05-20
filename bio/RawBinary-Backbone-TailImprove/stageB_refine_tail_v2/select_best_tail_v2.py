from __future__ import annotations

import math
from typing import Any

from safety_utils import parse_float


def _is_nan(value: float) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _f(row: dict[str, Any], key: str) -> float:
    return parse_float(row.get(key))


def _passes_unknown_revocation_bitflip(row: dict[str, Any], guardrails: dict[str, float]) -> bool:
    unknown = _f(row, "unknown_key_eer")
    revocation = _f(row, "revocation")
    bit_flip = _f(row, "bit_flip_vs_R0")
    if _is_nan(unknown) or _is_nan(revocation) or _is_nan(bit_flip):
        return False
    return (
        unknown <= float(guardrails["unknown_guardrail"])
        and revocation >= float(guardrails["revocation_guardrail"])
        and bit_flip <= float(guardrails["bit_flip_guardrail"])
    )


def compute_structural_drift_status(row: dict[str, Any], guardrails: dict[str, float]) -> str:
    gate = _f(row, "full1024_gate_eer")
    allpairs = _f(row, "allpairs_eer")
    overlap = _f(row, "overlap_proxy")
    bit_flip = _f(row, "bit_flip_vs_R0")
    fail = False
    if not _is_nan(bit_flip) and bit_flip > 0.05:
        fail = True
    if not _is_nan(gate) and gate > float(guardrails["raw_full1024_gate_eer"]) + 0.002:
        fail = True
    if not _is_nan(allpairs) and allpairs > float(guardrails["raw_allpairs_eer"]) + 0.002:
        fail = True
    if not _is_nan(overlap) and overlap > float(guardrails["raw_overlap_proxy"]) + 0.003:
        fail = True
    if fail:
        return "fail"
    if any(_is_nan(value) for value in [gate, allpairs, overlap, bit_flip]):
        return "unknown"
    return "pass"


def compute_safe_feasible(row: dict[str, Any], guardrails: dict[str, float]) -> bool:
    unknown = _f(row, "unknown_key_eer")
    revocation = _f(row, "revocation")
    if _is_nan(unknown) or _is_nan(revocation):
        return False
    return (
        unknown <= float(guardrails["unknown_guardrail"])
        and revocation >= float(guardrails["revocation_guardrail"])
        and abs(unknown) <= 1e-12
    )


def compute_deploy_feasible(row: dict[str, Any], guardrails: dict[str, float]) -> bool:
    frozen_ctm = _f(row, "frozen_ctm_stolen_key_eer")
    gate = _f(row, "full1024_gate_eer")
    allpairs = _f(row, "allpairs_eer")
    overlap = _f(row, "overlap_proxy")
    if any(_is_nan(value) for value in [frozen_ctm, gate, allpairs, overlap]):
        return False
    return (
        _passes_unknown_revocation_bitflip(row, guardrails)
        and frozen_ctm <= float(guardrails["main_ctm_stolen_key_eer"])
        and gate <= float(guardrails["raw_full1024_gate_eer"])
        and allpairs <= float(guardrails["raw_allpairs_eer"])
        and overlap <= float(guardrails["raw_overlap_proxy"])
    )


def compute_near_deploy(row: dict[str, Any], guardrails: dict[str, float]) -> bool:
    if not _passes_unknown_revocation_bitflip(row, guardrails):
        return False
    gate = _f(row, "full1024_gate_eer")
    frozen_ctm = _f(row, "frozen_ctm_stolen_key_eer")
    allpairs = _f(row, "allpairs_eer")
    overlap = _f(row, "overlap_proxy")
    if any(_is_nan(value) for value in [gate, frozen_ctm, allpairs, overlap]):
        return False
    if gate > float(guardrails["raw_full1024_gate_eer"]):
        return False
    gap_ctm = max(0.0, frozen_ctm - float(guardrails["main_ctm_stolen_key_eer"]))
    gap_allpairs = max(0.0, allpairs - float(guardrails["raw_allpairs_eer"]))
    gap_overlap = max(0.0, overlap - float(guardrails["raw_overlap_proxy"]))
    conditions = [
        gap_ctm > 0.0 and gap_ctm <= 0.00005 and gap_allpairs <= 1e-12 and gap_overlap <= 1e-12,
        gap_overlap > 0.0 and gap_overlap <= 0.0002 and gap_ctm <= 1e-12 and gap_allpairs <= 1e-12,
        gap_allpairs > 0.0 and gap_allpairs <= 0.0002 and gap_ctm <= 1e-12 and gap_overlap <= 1e-12,
    ]
    return any(conditions)


def _safe_frontier_improvement(row: dict[str, Any], refs: dict[str, dict[str, Any]], guardrails: dict[str, float]) -> bool:
    if not compute_safe_feasible(row, guardrails):
        return False
    if compute_structural_drift_status(row, guardrails) == "fail":
        return False
    frozen_ctm = _f(row, "frozen_ctm_stolen_key_eer")
    overlap = _f(row, "overlap_proxy")
    allpairs = _f(row, "allpairs_eer")
    comparisons = [
        _f(refs.get("A_eval", {}), "frozen_ctm_stolen_key_eer"),
        _f(refs.get("B_eval", {}), "frozen_ctm_stolen_key_eer"),
        float(guardrails["main_ctm_stolen_key_eer"]),
    ]
    overlap_refs = [
        _f(refs.get("A_eval", {}), "overlap_proxy"),
        _f(refs.get("B_eval", {}), "overlap_proxy"),
        float(guardrails["raw_overlap_proxy"]),
    ]
    allpairs_refs = [
        _f(refs.get("A_eval", {}), "allpairs_eer"),
        _f(refs.get("B_eval", {}), "allpairs_eer"),
        float(guardrails["raw_allpairs_eer"]),
    ]
    improve_ctm = not _is_nan(frozen_ctm) and any(not _is_nan(ref) and frozen_ctm < ref - 1e-6 for ref in comparisons)
    improve_overlap = not _is_nan(overlap) and any(not _is_nan(ref) and overlap < ref - 1e-6 for ref in overlap_refs)
    improve_allpairs = not _is_nan(allpairs) and any(not _is_nan(ref) and allpairs < ref - 1e-6 for ref in allpairs_refs)
    return improve_ctm or improve_overlap or improve_allpairs


def annotate_candidate_rows(
    rows: list[dict[str, Any]],
    guardrails: dict[str, float],
) -> list[dict[str, Any]]:
    refs = {row["group_name"]: row for row in rows}
    annotated: list[dict[str, Any]] = []
    for raw_row in rows:
        row = dict(raw_row)
        row["unknown_risk_status"] = "safe" if _passes_unknown_revocation_bitflip(row, {**guardrails, "bit_flip_guardrail": 1.0}) else "risk_or_missing"
        row["structural_drift_status"] = compute_structural_drift_status(row, guardrails)
        row["safe_feasible"] = compute_safe_feasible(row, guardrails)
        row["deploy_feasible"] = compute_deploy_feasible(row, guardrails)
        row["near_deploy_candidate"] = compute_near_deploy(row, guardrails)
        row["safe_frontier_candidate"] = _safe_frontier_improvement(row, refs, guardrails)
        row["tradeoff_candidate"] = bool(
            row.get("source_kind") in {"interpolation", "microtrain"}
            and not row["deploy_feasible"]
            and not row["near_deploy_candidate"]
            and (
                (not _is_nan(_f(row, "full1024_gate_eer")) and _f(row, "full1024_gate_eer") <= float(guardrails["raw_full1024_gate_eer"]))
                or (not _is_nan(_f(row, "overlap_proxy")) and _f(row, "overlap_proxy") < float(guardrails["raw_overlap_proxy"]) + 0.001)
            )
        )
        if row["deploy_feasible"]:
            row["candidate_status"] = "deploy_candidate"
        elif row["near_deploy_candidate"]:
            row["candidate_status"] = "near_deploy_candidate"
        elif row["safe_frontier_candidate"]:
            row["candidate_status"] = "safe_frontier_candidate"
        elif row["tradeoff_candidate"]:
            row["candidate_status"] = "tradeoff_candidate"
        elif row.get("eval_failed"):
            row["candidate_status"] = "eval_failed"
        else:
            row["candidate_status"] = row.get("candidate_status", "other")
        annotated.append(row)
    return annotated


def _ranking_key(row: dict[str, Any]) -> tuple:
    rank = 0 if row["deploy_feasible"] else 1
    safe_rank = 0 if row["safe_feasible"] else 1
    return (
        rank,
        safe_rank,
        _f(row, "frozen_ctm_stolen_key_eer") if not _is_nan(_f(row, "frozen_ctm_stolen_key_eer")) else math.inf,
        _f(row, "overlap_proxy") if not _is_nan(_f(row, "overlap_proxy")) else math.inf,
        _f(row, "bit_flip_vs_R0") if not _is_nan(_f(row, "bit_flip_vs_R0")) else math.inf,
        _f(row, "allpairs_eer") if not _is_nan(_f(row, "allpairs_eer")) else math.inf,
    )


def choose_best_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    usable = [row for row in rows if row.get("source_kind") in {"interpolation", "microtrain", "A_eval", "B_eval"} and row.get("candidate_status") != "eval_failed"]
    return min(usable, key=_ranking_key) if usable else None


def build_decision_report(
    *,
    rows: list[dict[str, Any]],
    r0_reproduced: bool,
    a_eval_reproduced: bool,
    b_eval_reproduced: bool,
    interpolation_completed: bool,
    microtrain_completed: bool,
    interpolation_skipped_missing_B: bool,
    microtrain_skipped_reason: str,
) -> dict[str, Any]:
    candidate_rows = [row for row in rows if row.get("source_kind") in {"interpolation", "microtrain", "A_eval", "B_eval"}]
    best = choose_best_candidate(rows) or {}
    deploy_available = any(row.get("deploy_feasible", False) for row in candidate_rows)
    near_deploy_available = any(row.get("near_deploy_candidate", False) for row in candidate_rows)
    safe_frontier_available = any(row.get("safe_frontier_candidate", False) for row in candidate_rows)
    best_interpolation = min(
        [row for row in rows if row.get("source_kind") == "interpolation" and row.get("candidate_status") != "eval_failed"],
        key=_ranking_key,
        default=None,
    )
    recommend_stagec = bool(deploy_available)
    recommend_tail_v3 = bool((not deploy_available) and near_deploy_available)
    recommend_stop = bool((not deploy_available) and (not near_deploy_available))
    interpolation_text = (
        f"interpolation 没有找到优于现有 FreezeBN 点的 deploy/near-deploy 折中点，最佳 alpha 仍回到 {best_interpolation.get('alpha')}。"
        if interpolation_completed and best_interpolation is not None and float(best_interpolation.get("alpha", 0.0)) in {0.0, 1.0}
        else (
            "interpolation 找到了更靠近 deploy guardrail 的折中点，但仍需进一步验证。"
            if interpolation_completed and near_deploy_available
            else (
                "interpolation 已完成，但没有出现 deploy/near-deploy 候选。"
                if interpolation_completed
                else "interpolation 未完成或因输入缺失而跳过。"
            )
        )
    )
    microtrain_text = (
        "ultra-light microtrain 进一步产生了若干 safe-feasible 点，但仍未跨过 deploy guardrail。"
        if microtrain_completed and not deploy_available
        else (
            "ultra-light microtrain 带来了 deploy 候选。"
            if microtrain_completed and deploy_available
            else (
                f"ultra-light microtrain 已跳过，原因是 {microtrain_skipped_reason}。"
                if microtrain_skipped_reason
                else "ultra-light microtrain 未能完成。"
            )
        )
    )
    recommendation_text = " ".join(
        [
            interpolation_text,
            microtrain_text,
            "本次搜索已经出现 deploy candidate，可进入更小规模的 StageC full training 验证。"
            if deploy_available
            else "本次搜索没有出现 deploy candidate。",
            "存在 near-deploy 候选，说明还可以做极小范围 Tail-v3 微调。"
            if near_deploy_available and not deploy_available
            else "由于当前只看到 tradeoff/safe-frontier 改善而没有 near-deploy 候选，建议停止继续 Tail refine，并把结论写成 Pareto tradeoff。",
            "无论是否继续训练，本阶段产生的新点都应追加到 Pareto V1.1 表，再统一判断是否进入 safe feasible frontier。",
        ]
    )
    return {
        "stageB_refine_tail_v2_valid": bool(rows),
        "r0_reproduced": bool(r0_reproduced),
        "a_eval_reproduced": bool(a_eval_reproduced),
        "b_eval_reproduced": bool(b_eval_reproduced),
        "interpolation_completed": bool(interpolation_completed),
        "microtrain_completed": bool(microtrain_completed),
        "interpolation_skipped_missing_B": bool(interpolation_skipped_missing_B),
        "microtrain_skipped_reason": microtrain_skipped_reason,
        "deploy_candidate_available": bool(deploy_available),
        "near_deploy_candidate_available": bool(near_deploy_available),
        "safe_frontier_candidate_available": bool(safe_frontier_available),
        "best_group_name": best.get("group_name"),
        "best_checkpoint_tag": best.get("checkpoint_tag"),
        "best_alpha": best.get("alpha") if best.get("source_kind") == "interpolation" else (best_interpolation.get("alpha") if best_interpolation else None),
        "best_candidate_status": best.get("candidate_status"),
        "recommend_stageC_small_full_training": bool(recommend_stagec),
        "recommend_tail_v3": bool(recommend_tail_v3),
        "recommend_stop_tail_refine": bool(recommend_stop),
        "recommend_update_pareto_v1_1": any(row.get("source_kind") in {"interpolation", "microtrain"} for row in rows),
        "recommendation_text": recommendation_text,
    }
