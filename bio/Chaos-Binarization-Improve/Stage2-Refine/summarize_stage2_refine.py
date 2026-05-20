from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np


def make_summary_row(
    *,
    group_cfg: dict[str, Any],
    train_info: dict[str, Any] | None,
    eval_info: dict[str, Any] | None,
    final_d4_target: float,
    notes: str,
    candidate_status: str,
) -> dict[str, Any]:
    if eval_info is None:
        nan = math.nan
        summary_fields = {
            "full1024_gate_eer": nan,
            "full1024_allpairs_eer": nan,
            "full1024_genuine_mean": nan,
            "full1024_genuine_p95": nan,
            "full1024_impostor_mean": nan,
            "full1024_impostor_p5": nan,
            "full1024_overlap_proxy": nan,
            "frozen_d4_abs_z_stolen_key_eer": nan,
            "frozen_d4_abs_z_unknown_key_eer": nan,
            "frozen_d4_abs_z_revocation": nan,
            "frozen_d4_abs_q_stolen_key_eer": nan,
            "frozen_d4_abs_q_unknown_key_eer": nan,
            "frozen_d4_abs_q_revocation": nan,
            "recomputed_d4_stolen_key_eer": nan,
            "recomputed_d4_unknown_key_eer": nan,
            "recomputed_d4_revocation": nan,
            "max_unknown_key_eer": nan,
            "unknown_guardrail_passed": False,
            "bit_balance_mean": nan,
            "near_zero_ratio_010_after": nan,
            "genuine_flip_mean_after": nan,
            "impostor_diff_mean_after": nan,
            "bit_flip_rate_vs_identity": nan,
            "far_bit_flip_rate": nan,
            "near_bit_flip_rate": nan,
            "logit_shift_abs_mean": nan,
            "logit_shift_abs_p95": nan,
            "cosine_q_z_mean": nan,
            "delta_allpairs_eer_vs_R0": nan,
            "delta_overlap_proxy_vs_R0": nan,
            "delta_frozen_d4_abs_q_vs_final_d4": nan,
            "delta_recomputed_d4_vs_final_d4": nan,
            "guardrail_unknown_passed": False,
            "guardrail_revocation_passed": False,
        }
    else:
        summary_fields = dict(eval_info["summary_fields"])

    return {
        "group_name": str(group_cfg["group_name"]),
        "model_type": str(group_cfg["model_type"]),
        "residual_strength": float(group_cfg.get("residual_strength", 0.0)),
        "T": int(group_cfg.get("T", 0)),
        "alpha": float(group_cfg.get("alpha", 0.0)),
        "state_dim": int(train_info["state_dim_used"]) if train_info is not None and "state_dim_used" in train_info else int(group_cfg.get("state_dim", 1024)),
        "lambda_preserve": float(group_cfg.get("lambda_preserve", 0.0)),
        "lambda_far_sign": float(group_cfg.get("lambda_far_sign", 0.0)),
        "hard_negative": bool(group_cfg.get("hard_negative", False)),
        "hard_negative_topk": int(group_cfg.get("hard_negative_topk", 0)),
        "hard_negative_prob": float(group_cfg.get("hard_negative_prob", 0.0)),
        "loss_type": "rank+imp+genuine+quant+balance+preserve+far_sign+decor" if bool(group_cfg.get("trainable", True)) else "identity_baseline",
        "epochs": int(train_info["epochs_completed"]) if train_info is not None else 0,
        "lr": float(group_cfg.get("lr", 0.0)),
        "beta_start": float(group_cfg.get("beta_start", 1.0)),
        "beta_end": float(group_cfg.get("beta_end", 20.0)),
        "margin_rank": float(group_cfg.get("margin_rank", 0.15)),
        "margin_imp": float(train_info["margin_imp_used"]) if train_info is not None and "margin_imp_used" in train_info else float(group_cfg.get("margin_imp", 0.35)),
        **summary_fields,
        "frozen_d4_reference": float(final_d4_target),
        "candidate_status": str(candidate_status),
        "notes": str(notes),
    }


def _deployable_candidate(row: dict[str, Any], r0: dict[str, Any]) -> bool:
    return (
        float(row["max_unknown_key_eer"]) <= 0.001
        and bool(row["guardrail_revocation_passed"])
        and float(row["full1024_allpairs_eer"]) <= float(r0["full1024_allpairs_eer"])
        and float(row["full1024_overlap_proxy"]) <= float(r0["full1024_overlap_proxy"])
        and float(row["frozen_d4_abs_q_stolen_key_eer"]) <= float(r0["frozen_d4_reference"])
    )


def _diagnostic_candidate(row: dict[str, Any], r0: dict[str, Any]) -> bool:
    return (
        float(row["recomputed_d4_stolen_key_eer"]) <= 0.0715
        and float(row["max_unknown_key_eer"]) <= 0.001
        and bool(row["guardrail_revocation_passed"])
        and float(row["delta_allpairs_eer_vs_R0"]) <= 0.001
        and float(row["delta_overlap_proxy_vs_R0"]) <= 0.001
    )


def _strong_candidate(row: dict[str, Any], r0: dict[str, Any]) -> bool:
    return (
        float(row["recomputed_d4_stolen_key_eer"]) <= 0.0710
        and float(row["frozen_d4_abs_q_stolen_key_eer"]) <= 0.0725
        and float(row["max_unknown_key_eer"]) <= 0.001
        and bool(row["guardrail_revocation_passed"])
        and float(row["full1024_allpairs_eer"]) < float(r0["full1024_allpairs_eer"])
        and float(row["full1024_overlap_proxy"]) < float(r0["full1024_overlap_proxy"])
    )


def annotate_candidate_statuses(summary_rows: list[dict[str, Any]]) -> None:
    r0 = next((row for row in summary_rows if row["group_name"] == "R0"), None)
    if r0 is None:
        return
    for row in summary_rows:
        if row["group_name"] == "R0":
            row["candidate_status"] = "baseline"
            continue
        if str(row["candidate_status"]) != "ok":
            continue
        if _deployable_candidate(row, r0):
            row["candidate_status"] = "deployable_candidate"
            if _strong_candidate(row, r0):
                row["notes"] = f"{row['notes']}; strong_candidate=true"
        elif _diagnostic_candidate(row, r0):
            row["candidate_status"] = "diagnostic_candidate_not_final"
        else:
            row["candidate_status"] = "ok"


def _sort_key(row: dict[str, Any]) -> tuple[int, float, float, float, float, float, float]:
    category_rank = 0 if str(row["candidate_status"]) == "deployable_candidate" else 1
    return (
        int(category_rank),
        float(row["recomputed_d4_stolen_key_eer"]),
        float(row["frozen_d4_abs_q_stolen_key_eer"]),
        float(row["max_unknown_key_eer"]),
        float(row["full1024_allpairs_eer"]),
        float(row["full1024_overlap_proxy"]),
        float(row["far_bit_flip_rate"]),
    )


def select_best_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    r0 = next((row for row in summary_rows if row["group_name"] == "R0"), None)
    if r0 is None:
        return {"best_candidate_available": False, "diagnostic_candidate_available": False, "selected_group_name": None, "selection_reason": "missing R0 baseline row"}
    candidates = [
        row
        for row in summary_rows
        if row["group_name"] != "R0" and str(row["candidate_status"]) in {"deployable_candidate", "diagnostic_candidate_not_final"}
    ]
    if not candidates:
        return {
            "best_candidate_available": False,
            "diagnostic_candidate_available": False,
            "selected_group_name": None,
            "selection_reason": "no candidate satisfied either deployable or diagnostic criteria",
        }
    ranked = sorted(candidates, key=_sort_key)
    best = dict(ranked[0])
    return {
        "best_candidate_available": True,
        "diagnostic_candidate_available": bool(any(str(row["candidate_status"]) == "diagnostic_candidate_not_final" for row in candidates)),
        "selected_group_name": best["group_name"],
        "selected_candidate_status": best["candidate_status"],
        "strong_candidate": bool(_strong_candidate(best, r0)) if str(best["candidate_status"]) == "deployable_candidate" else False,
        "selection_reason": "deployable candidates are preferred over diagnostic candidates, then sorted by recomputed D4, frozen D4 abs_q, unknown, full1024 all-pairs, overlap, and far-bit flip",
        "metrics": {
            "recomputed_d4_stolen_key_eer": best["recomputed_d4_stolen_key_eer"],
            "frozen_d4_abs_q_stolen_key_eer": best["frozen_d4_abs_q_stolen_key_eer"],
            "max_unknown_key_eer": best["max_unknown_key_eer"],
            "full1024_allpairs_eer": best["full1024_allpairs_eer"],
            "full1024_overlap_proxy": best["full1024_overlap_proxy"],
            "far_bit_flip_rate": best["far_bit_flip_rate"],
        },
    }


def _any(rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> bool:
    return any(predicate(row) for row in rows)


def _row_by_name(rows: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for row in rows:
        if row["group_name"] == name:
            return row
    return None


def _c2_base_reproduced(row: dict[str, Any] | None, stage2_c2_reference: dict[str, Any] | None) -> bool:
    if row is None or stage2_c2_reference is None:
        return False
    return (
        abs(float(row["recomputed_d4_stolen_key_eer"]) - float(stage2_c2_reference["recomputed_d4_stolen_key_eer"])) <= 0.005
        and abs(float(row["frozen_d4_abs_q_stolen_key_eer"]) - float(stage2_c2_reference["frozen_d4_abs_q_stolen_key_eer"])) <= 0.005
        and abs(float(row["full1024_allpairs_eer"]) - float(stage2_c2_reference["full1024_allpairs_eer"])) <= 0.005
        and abs(float(row["max_unknown_key_eer"]) - float(stage2_c2_reference["max_unknown_key_eer"])) <= 0.002
    )


def build_decision_report(
    *,
    summary_rows: list[dict[str, Any]],
    r0_reproduced: bool,
    r0_full1024_reproduced: bool,
    r0_d4_reproduced: bool,
    best_candidate: dict[str, Any],
    final_d4_target: float,
    stage2_c2_reference: dict[str, Any] | None,
) -> dict[str, Any]:
    r0 = next(row for row in summary_rows if row["group_name"] == "R0")
    non_r0 = [row for row in summary_rows if row["group_name"] != "R0" and str(row["candidate_status"]) not in {"failed_nan", "failed_no_triplets", "skipped_r0_gate"}]
    c2_base = _row_by_name(summary_rows, "C2_base_repro")
    c2_rho_rows = [row for row in non_r0 if row["group_name"] in {"C2_rho005", "C2_rho002"}]
    alpha_rows = [row for row in non_r0 if row["group_name"] in {"C2_alpha01", "C1_alpha01"}]
    preserve_row = _row_by_name(non_r0, "C2_preserve03")
    hardneg_row = _row_by_name(non_r0, "C2_hardneg")

    c2_base_close = _c2_base_reproduced(c2_base, stage2_c2_reference)
    any_rho_reduction_helped = bool(
        c2_base is not None
        and _any(
            c2_rho_rows,
            lambda row: float(row["max_unknown_key_eer"]) < float(c2_base["max_unknown_key_eer"])
            and (
                float(row["full1024_allpairs_eer"]) <= float(c2_base["full1024_allpairs_eer"])
                or float(row["full1024_overlap_proxy"]) <= float(c2_base["full1024_overlap_proxy"])
                or float(row["recomputed_d4_stolen_key_eer"]) <= float(c2_base["recomputed_d4_stolen_key_eer"]) + 0.002
            ),
        )
    )
    any_alpha_reduction_helped = bool(
        c2_base is not None
        and _any(
            alpha_rows,
            lambda row: float(row["max_unknown_key_eer"]) < float(c2_base["max_unknown_key_eer"])
            or float(row["full1024_overlap_proxy"]) <= float(c2_base["full1024_overlap_proxy"])
            or float(row["far_bit_flip_rate"]) < float(c2_base["far_bit_flip_rate"]),
        )
    )
    any_preserve_helped = bool(
        c2_base is not None
        and preserve_row is not None
        and (
            float(preserve_row["far_bit_flip_rate"]) < float(c2_base["far_bit_flip_rate"])
            or float(preserve_row["max_unknown_key_eer"]) < float(c2_base["max_unknown_key_eer"])
        )
    )
    any_hardneg_helped = bool(
        hardneg_row is not None
        and c2_base is not None
        and (
            float(hardneg_row["full1024_impostor_p5"]) > float(c2_base["full1024_impostor_p5"])
            or float(hardneg_row["full1024_impostor_mean"]) > float(c2_base["full1024_impostor_mean"])
        )
    )

    any_full1024_improvement = _any(non_r0, lambda row: float(row["full1024_allpairs_eer"]) < float(r0["full1024_allpairs_eer"]))
    any_overlap_improvement = _any(non_r0, lambda row: float(row["full1024_overlap_proxy"]) < float(r0["full1024_overlap_proxy"]))
    any_frozen_d4_improvement = _any(non_r0, lambda row: float(row["frozen_d4_abs_q_stolen_key_eer"]) < float(final_d4_target))
    any_recomputed_d4_improvement = _any(non_r0, lambda row: float(row["recomputed_d4_stolen_key_eer"]) < float(final_d4_target))
    any_unknown_guardrail_recovered = _any(non_r0, lambda row: float(row["max_unknown_key_eer"]) <= 0.001)
    diagnostic_candidate_available = bool(best_candidate.get("diagnostic_candidate_available", False)) or _any(non_r0, lambda row: str(row["candidate_status"]) == "diagnostic_candidate_not_final")
    deployable_candidate_available = _any(non_r0, lambda row: str(row["candidate_status"]) == "deployable_candidate")
    kept_c2_recomputed_advantage = _any(
        non_r0,
        lambda row: stage2_c2_reference is not None and float(row["recomputed_d4_stolen_key_eer"]) <= float(stage2_c2_reference["recomputed_d4_stolen_key_eer"]) + 0.0015,
    )

    stage2_refine_valid = bool(r0_reproduced)
    recommend_stage2_refine_stability = bool(deployable_candidate_available or diagnostic_candidate_available)
    recommend_unknown_guardrail_refine = bool(
        not deployable_candidate_available
        and _any(
            non_r0,
            lambda row: float(row["recomputed_d4_stolen_key_eer"]) <= 0.0715 and float(row["max_unknown_key_eer"]) > 0.001,
        )
    )
    recommend_rawbinary_backbone_tailimprove = bool(stage2_refine_valid and not any_full1024_improvement and not any_overlap_improvement)
    recommend_stage3_key_conditioned = bool(deployable_candidate_available)
    recommend_stop_binary_head_route = bool(
        stage2_refine_valid
        and not deployable_candidate_available
        and not diagnostic_candidate_available
        and not any_unknown_guardrail_recovered
        and not any_full1024_improvement
        and not any_overlap_improvement
    )

    if not any_unknown_guardrail_recovered and any_recomputed_d4_improvement:
        failure_mode_like = "D4 benefit conflicts with unknown guardrail"
    elif any_unknown_guardrail_recovered and not any_full1024_improvement and not any_overlap_improvement:
        failure_mode_like = "all-pairs tail cannot be fixed by head"
    elif not any_preserve_helped and c2_base is not None and float(c2_base["far_bit_flip_rate"]) > 0.05:
        failure_mode_like = "preservation too weak"
    elif not any_hardneg_helped:
        failure_mode_like = "hard negative insufficient"
    elif any_rho_reduction_helped or any_alpha_reduction_helped:
        failure_mode_like = "residual still too strong"
    else:
        failure_mode_like = "raw embedding-level post-processing insufficient"

    recommendation_lines = [
        "Stage2-Refine 已先完成 R0 full1024 与 frozen D4 门禁复现，因此本轮 conservative chaos head 结果具备可比性。" if r0_reproduced else "R0 门禁没有稳定复现，因此本轮 Stage2-Refine 结果不能作为下一阶段决策依据。",
        "C2_base_repro {}。".format("已经接近 Stage 2 的 C2 行为" if c2_base_close else "没有完全贴近 Stage 2 的 C2，但仍能提供有价值的对照"),
        "降低 rho {}，降低 alpha {}。".format("对 unknown 恢复或结构保守化有帮助" if any_rho_reduction_helped else "没有形成稳定帮助", "显示出一定帮助" if any_alpha_reduction_helped else "帮助有限"),
        "preserve 与 far-sign consistency {}，hard negative {}。".format("对 far-bit flip 约束更有效" if any_preserve_helped else "改善有限", "对 impostor low-tail 有一定帮助" if any_hardneg_helped else "没有形成稳定改善"),
        "从 full1024 all-pairs 与 overlap_proxy 看，当前 refine 路线{}。".format("已经出现明确改善" if any_full1024_improvement or any_overlap_improvement else "仍未超过 R0 基线"),
        "从 frozen D4 与 recomputed D4 看，当前方法{}。".format("至少保住了部分 D4 收益" if any_frozen_d4_improvement or any_recomputed_d4_improvement or kept_c2_recomputed_advantage else "没有稳定保住 Stage 2 C2 的优势"),
        "unknown-key 与 revocation guardrail {}。".format("至少有部分组恢复到可接受区间" if any_unknown_guardrail_recovered else "仍然是主要约束"),
        "综合来看，{}。".format(
            "建议继续做 Stage2-Refine-Stability 并评估是否进入 Stage3" if recommend_stage2_refine_stability and deployable_candidate_available else
            "建议继续做 unknown guardrail refine" if recommend_unknown_guardrail_refine else
            "更适合转向 RawBinary-Backbone-TailImprove" if recommend_rawbinary_backbone_tailimprove else
            "可以考虑停止 binary head route"
        ),
    ]

    return {
        "stage2_refine_valid": bool(stage2_refine_valid),
        "recommend_next": bool(recommend_stage2_refine_stability or recommend_unknown_guardrail_refine or recommend_stage3_key_conditioned),
        "answers": {
            "1_r0_reproduced": bool(r0_reproduced),
            "2_c2_base_reproduced_or_close": bool(c2_base_close),
            "3_rho_reduction_helped_unknown": bool(any_rho_reduction_helped),
            "4_alpha_reduction_helped_unknown_or_overlap": bool(any_alpha_reduction_helped),
            "5_preserve_far_sign_reduced_far_flip": bool(any_preserve_helped),
            "6_hard_negative_improved_impostor_p5": bool(any_hardneg_helped),
            "7_any_method_lowered_full1024_allpairs_eer": bool(any_full1024_improvement),
            "8_any_method_lowered_overlap_proxy": bool(any_overlap_improvement),
            "9_any_method_kept_or_improved_frozen_d4": bool(any_frozen_d4_improvement),
            "10_any_method_kept_c2_recomputed_d4_advantage": bool(kept_c2_recomputed_advantage or any_recomputed_d4_improvement),
            "11_unknown_revocation_guardrail_kept": bool(any_unknown_guardrail_recovered),
            "12_deployable_candidate_exists": bool(deployable_candidate_available),
            "13_diagnostic_candidate_exists": bool(diagnostic_candidate_available),
            "14_recommend_stage2_refine_stability": bool(recommend_stage2_refine_stability),
            "15_recommend_unknown_guardrail_refine": bool(recommend_unknown_guardrail_refine),
            "16_recommend_rawbinary_backbone_tailimprove": bool(recommend_rawbinary_backbone_tailimprove),
            "17_recommend_stage3_key_conditioned": bool(recommend_stage3_key_conditioned),
            "18_failure_mode_like": failure_mode_like,
        },
        "decision_flags": {
            "stage2_refine_valid": bool(stage2_refine_valid),
            "r0_reproduced": bool(r0_reproduced),
            "c2_base_reproduced": bool(c2_base_close),
            "any_rho_reduction_helped": bool(any_rho_reduction_helped),
            "any_alpha_reduction_helped": bool(any_alpha_reduction_helped),
            "any_preserve_helped": bool(any_preserve_helped),
            "any_hardneg_helped": bool(any_hardneg_helped),
            "any_full1024_improvement": bool(any_full1024_improvement),
            "any_overlap_improvement": bool(any_overlap_improvement),
            "any_frozen_d4_improvement": bool(any_frozen_d4_improvement),
            "any_recomputed_d4_improvement": bool(any_recomputed_d4_improvement),
            "any_unknown_guardrail_recovered": bool(any_unknown_guardrail_recovered),
            "best_candidate_available": bool(best_candidate.get("best_candidate_available", False)),
            "diagnostic_candidate_available": bool(diagnostic_candidate_available),
            "recommend_stage2_refine_stability": bool(recommend_stage2_refine_stability),
            "recommend_unknown_guardrail_refine": bool(recommend_unknown_guardrail_refine),
            "recommend_rawbinary_backbone_tailimprove": bool(recommend_rawbinary_backbone_tailimprove),
            "recommend_stage3_key_conditioned": bool(recommend_stage3_key_conditioned),
            "recommend_stop_binary_head_route": bool(recommend_stop_binary_head_route),
        },
        "best_candidate": best_candidate,
        "recommendation_text": " ".join(recommendation_lines),
    }


def build_stage2_refine_markdown_report(
    *,
    summary_rows: list[dict[str, Any]],
    decision_report: dict[str, Any],
    best_candidate: dict[str, Any],
    r0_full1024_reproduced: bool,
    r0_d4_reproduced: bool,
    stage2_c2_reference: dict[str, Any] | None,
) -> str:
    r0 = next(row for row in summary_rows if row["group_name"] == "R0")
    non_r0 = [row for row in summary_rows if row["group_name"] != "R0"]

    def fmt(value: Any) -> str:
        if value is None:
            return "NA"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, float):
            return "NA" if math.isnan(value) else f"{value:.6f}"
        return str(value)

    lines = [
        "# Stage2-Refine Report",
        "",
        "## 1. 目的",
        "",
        "本阶段围绕 Stage 2 的 C2 强 recomputed D4 信号继续做保守化 refine，重点检查 residual strength、chaos dynamics、preservation、far-sign consistency 与 hard negative sampling 是否能修复 unknown guardrail 和 raw full1024 tail 问题。",
        "",
        "## 2. 数据与基线复现",
        "",
        f"- train/test embedding 已读取；R0 full1024 reproduced = `{str(r0_full1024_reproduced).lower()}`。",
        f"- Final D4 large_100 stolen-key reproduced = `{str(r0_d4_reproduced).lower()}`。",
        f"- R0 gate full1024 EER = `{fmt(r0['full1024_gate_eer'])}`，R0 all-pairs full1024 EER = `{fmt(r0['full1024_allpairs_eer'])}`，R0 overlap_proxy = `{fmt(r0['full1024_overlap_proxy'])}`。",
        f"- R0 frozen D4 abs_z stolen-key EER = `{fmt(r0['frozen_d4_abs_z_stolen_key_eer'])}`。",
    ]
    if stage2_c2_reference is not None:
        lines.extend(
            [
                f"- Stage 2 C2 参考: recomputed D4 = `{fmt(stage2_c2_reference['recomputed_d4_stolen_key_eer'])}`，"
                f"frozen abs_q = `{fmt(stage2_c2_reference['frozen_d4_abs_q_stolen_key_eer'])}`，"
                f"max unknown = `{fmt(stage2_c2_reference['max_unknown_key_eer'])}`。",
            ]
        )
    lines.extend(
        [
            "",
            "## 3. 方法",
            "",
            "- C2_base_repro。",
            "- rho reduction。",
            "- alpha reduction。",
            "- stronger preservation。",
            "- far-sign consistency。",
            "- hard negative sampling。",
            "",
            "## 4. Full1024 / Tail 结果",
            "",
        ]
    )
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: all_pairs={fmt(row['full1024_allpairs_eer'])}, genuine_p95={fmt(row['full1024_genuine_p95'])}, "
            f"impostor_p5={fmt(row['full1024_impostor_p5'])}, overlap_proxy={fmt(row['full1024_overlap_proxy'])}."
        )
    lines.extend(["", "## 5. Frozen D4 / Recomputed D4 结果", ""])
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: frozen abs_q={fmt(row['frozen_d4_abs_q_stolen_key_eer'])}, "
            f"recomputed={fmt(row['recomputed_d4_stolen_key_eer'])}, max_unknown={fmt(row['max_unknown_key_eer'])}."
        )
    lines.extend(["", "## 6. Unknown Guardrail", ""])
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: max_unknown={fmt(row['max_unknown_key_eer'])}, "
            f"guardrail_passed={fmt(row['unknown_guardrail_passed'])}, candidate_status={row['candidate_status']}."
        )
    lines.append("- 即使 recomputed D4 很强，只要 unknown 超过 guardrail，也不能当作最终候选。")
    lines.extend(["", "## 7. Logit Shift 与 Far-bit Flip", ""])
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: shift_abs_mean={fmt(row['logit_shift_abs_mean'])}, far_flip={fmt(row['far_bit_flip_rate'])}, "
            f"near_flip={fmt(row['near_bit_flip_rate'])}, bit_flip={fmt(row['bit_flip_rate_vs_identity'])}."
        )
    lines.extend(["", "## 8. Hard Negative 效果", ""])
    hardneg = next((row for row in non_r0 if row["group_name"] == "C2_hardneg"), None)
    if hardneg is not None:
        lines.append(
            f"- C2_hardneg: impostor_p5={fmt(hardneg['full1024_impostor_p5'])}, overlap_proxy={fmt(hardneg['full1024_overlap_proxy'])}, "
            f"max_unknown={fmt(hardneg['max_unknown_key_eer'])}."
        )
    else:
        lines.append("- hard negative 组未成功完成，暂无结果。")
    lines.extend(["", "## 9. 最佳候选", ""])
    if best_candidate.get("best_candidate_available", False):
        lines.append(
            f"- 选择 `{best_candidate['selected_group_name']}`，状态 `{best_candidate.get('selected_candidate_status')}`。"
        )
        if best_candidate.get("selected_candidate_status") == "diagnostic_candidate_not_final":
            lines.append("- 它只能作为 diagnostic candidate，不能替代 Final D4。")
    else:
        lines.append(f"- 没有候选。原因: {best_candidate.get('selection_reason', 'NA')}.")
    lines.extend(["", "## 10. 下一步建议", ""])
    lines.append(f"- {decision_report['recommendation_text']}")
    lines.extend(["", "## 11. 结论", ""])
    lines.append("- Stage2-Refine {}。".format("形成了可继续推进的候选" if best_candidate.get("best_candidate_available", False) else "没有形成满足要求的候选"))
    lines.append("")
    return "\n".join(lines)


def build_readme_text(decision_report: dict[str, Any], best_candidate: dict[str, Any]) -> str:
    current_conclusion = (
        f"当前最佳候选为 {best_candidate['selected_group_name']}。"
        if best_candidate.get("best_candidate_available", False)
        else "当前没有满足最低标准的 Stage2-Refine 候选。"
    )
    return "\n".join(
        [
            "# README Stage2-Refine",
            "",
            "1. 本目录是 Chaos-Binarization-Improve 的 Stage2-Refine。",
            "2. 本阶段只 refine C2 类 chaos binary head，不训练 backbone。",
            "3. 输入来自 frozen iter2 embeddings、Stage2-BinaryHead 结果和 Final-D4-Freeze。",
            "4. `results/` 下保存 full1024、frozen D4、recomputed D4、unknown guardrail、hard negative 与最终决策文件。",
            "5. 运行方式:",
            "",
            "```bash",
            "cd /root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage2-Refine",
            "PYTHONDONTWRITEBYTECODE=1 python run_stage2_refine.py",
            "```",
            "",
            "6. 主要查看 `results/stage2_refine_summary.csv`、`results/stage2_refine_decision_report.json` 和 `reports/stage2_refine_report.md`。",
            "7. 如果存在 deployable candidate，可以考虑进一步做 stability；如果只存在 diagnostic candidate 或 unknown 仍不过线，优先继续 guardrail refine 或转向 RawBinary-Backbone-TailImprove。",
            f"8. 当前结论: {decision_report['recommendation_text']} {current_conclusion}",
            "",
        ]
    )
