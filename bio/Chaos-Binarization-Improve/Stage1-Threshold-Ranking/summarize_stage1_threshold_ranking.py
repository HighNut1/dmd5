from __future__ import annotations

import math
from typing import Any

import numpy as np


def make_summary_row(
    *,
    group_cfg: dict[str, Any],
    train_info: dict[str, Any] | None,
    eval_info: dict[str, Any] | None,
    threshold_shift_row: dict[str, Any] | None,
    final_d4_target: float,
    notes: str,
    candidate_status: str,
) -> dict[str, Any]:
    if eval_info is None:
        nan = math.nan
        summary_fields = {
            "full1024_eer": nan,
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
            "bit_balance_mean": nan,
            "near_zero_ratio_010_after": nan,
            "genuine_flip_mean_after": nan,
            "impostor_diff_mean_after": nan,
            "delta_full1024_eer_vs_R0": nan,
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
        "threshold_type": str(group_cfg["threshold_type"]),
        "delta": float(group_cfg.get("delta", 0.0)),
        "loss_type": "pair_ranking+impostor_floor+genuine+quant+balance+threshold_reg" if bool(group_cfg.get("trainable", True)) else "identity_baseline",
        "epochs": int(train_info["epochs_completed"]) if train_info is not None else 0,
        "lr": float(group_cfg.get("lr", 0.0)),
        "beta_start": float(group_cfg.get("beta_start", 1.0)),
        "beta_end": float(group_cfg.get("beta_end", 20.0)),
        "lambda_quant": float(group_cfg.get("lambda_quant", 0.0)),
        "margin_rank": float(group_cfg.get("margin_rank", 0.15)),
        "margin_imp": float(train_info["margin_imp_used"]) if train_info is not None and "margin_imp_used" in train_info else float(group_cfg.get("margin_imp", 0.35)),
        **summary_fields,
        "frozen_d4_reference": float(final_d4_target),
        "threshold_abs_mean": math.nan if threshold_shift_row is None else float(threshold_shift_row["threshold_abs_mean"]),
        "threshold_abs_p95": math.nan if threshold_shift_row is None else float(threshold_shift_row["threshold_abs_p95"]),
        "threshold_abs_max": math.nan if threshold_shift_row is None else float(threshold_shift_row["threshold_abs_max"]),
        "candidate_status": str(candidate_status),
        "notes": str(notes),
    }


def select_best_candidate(
    summary_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    candidates = [
        row
        for row in summary_rows
        if row["group_name"] != "R0"
        and str(row["candidate_status"]) == "ok"
        and bool(row["guardrail_unknown_passed"])
        and bool(row["guardrail_revocation_passed"])
        and float(row["delta_full1024_eer_vs_R0"]) < 0.0
        and float(row["delta_overlap_proxy_vs_R0"]) < 0.0
    ]
    if not candidates:
        return {
            "best_candidate_available": False,
            "selected_group_name": None,
            "selection_reason": "no candidate satisfied both guardrails and the minimum full1024/overlap improvements",
        }

    ranked = sorted(
        candidates,
        key=lambda row: (
            float(row["recomputed_d4_stolen_key_eer"]),
            float(row["frozen_d4_abs_q_stolen_key_eer"]),
            float(row["full1024_eer"]),
            float(row["full1024_overlap_proxy"]),
            float(row["threshold_abs_mean"]) if row["threshold_abs_mean"] is not None else math.inf,
        ),
    )
    best = dict(ranked[0])
    return {
        "best_candidate_available": True,
        "selected_group_name": best["group_name"],
        "selection_reason": "sorted by recomputed D4, then frozen D4 abs_q, then full1024 EER, overlap proxy, and threshold magnitude",
        "metrics": {
            "recomputed_d4_stolen_key_eer": best["recomputed_d4_stolen_key_eer"],
            "frozen_d4_abs_q_stolen_key_eer": best["frozen_d4_abs_q_stolen_key_eer"],
            "full1024_eer": best["full1024_eer"],
            "full1024_overlap_proxy": best["full1024_overlap_proxy"],
            "threshold_abs_mean": best["threshold_abs_mean"],
        },
    }


def build_decision_report(
    *,
    summary_rows: list[dict[str, Any]],
    r0_reproduced: bool,
    r0_full1024_reproduced: bool,
    r0_d4_reproduced: bool,
    best_candidate: dict[str, Any],
    final_d4_target: float,
) -> dict[str, Any]:
    non_r0 = [row for row in summary_rows if row["group_name"] != "R0" and str(row["candidate_status"]) == "ok"]

    def _any(predicate) -> bool:
        return any(predicate(row) for row in non_r0)

    any_full1024_improvement = _any(lambda row: float(row["delta_full1024_eer_vs_R0"]) < 0.0)
    any_overlap_improvement = _any(lambda row: float(row["delta_overlap_proxy_vs_R0"]) < 0.0)
    any_impostor_p5_improvement = _any(lambda row: float(row["full1024_impostor_p5"]) > float(summary_rows[0]["full1024_impostor_p5"]))
    any_genuine_p95_improvement = _any(lambda row: float(row["full1024_genuine_p95"]) < float(summary_rows[0]["full1024_genuine_p95"]))
    any_frozen_d4_improvement = _any(lambda row: float(row["frozen_d4_abs_q_stolen_key_eer"]) < float(final_d4_target))
    any_recomputed_d4_improvement = _any(lambda row: float(row["recomputed_d4_stolen_key_eer"]) < float(final_d4_target))
    any_guardrail_kept = _any(lambda row: bool(row["guardrail_unknown_passed"]) and bool(row["guardrail_revocation_passed"]))

    if not r0_reproduced:
        failure_mode = "R0 reproduction failed"
    elif not any_impostor_p5_improvement:
        failure_mode = "impostor tail not improved"
    elif not any_full1024_improvement and not any_overlap_improvement:
        failure_mode = "threshold insufficient"
    elif any_full1024_improvement and not any_frozen_d4_improvement and not any_recomputed_d4_improvement:
        failure_mode = "D4 not benefiting"
    else:
        failure_mode = "loss not enough" if non_r0 else "overfitting threshold"

    stage1_valid = bool(r0_reproduced)
    stage1_success = bool(stage1_valid and best_candidate.get("best_candidate_available", False))
    recommend_stage2 = bool(stage1_valid and not best_candidate.get("best_candidate_available", False))
    recommend_stage1_refine = bool(stage1_valid and best_candidate.get("best_candidate_available", False))
    recommend_stop_threshold_route = bool(stage1_valid and not any_full1024_improvement and not any_overlap_improvement)

    recommendation_text = " ".join(
        [
            "Stage 1 先完成了 R0 门禁复现，因此本轮结果可以作为后续判断的有效参考。"
            if r0_reproduced
            else "R0 基线没有稳定复现，所以本轮 Stage 1 不能作为后续阶段的可靠依据。",
            "从 full1024 角度看，当前阈值路线{}。".format("出现了可见改善" if any_full1024_improvement else "没有形成稳定改善"),
            "从 overlap_proxy 与 tail 指标看，当前方法{}。".format("对 tail overlap 有一定缓解" if any_overlap_improvement else "仍然主要受 impostor low-tail 约束"),
            "Frozen D4 和 recomputed D4 {}。".format("至少有一条口径出现提升" if any_frozen_d4_improvement or any_recomputed_d4_improvement else "整体没有稳定受益"),
            "unknown-key 与 revocation guardrail {}。".format("总体保持" if any_guardrail_kept else "存在需要警惕的退化"),
            "综合来看，{}。".format("建议先围绕最佳阈值候选继续做 Stage1 refine" if recommend_stage1_refine else "更适合转向 Stage 2 Chaos Binary Head 继续推进"),
        ]
    )

    return {
        "answers": {
            "1_r0_reproduced": bool(r0_reproduced),
            "2_any_threshold_lowered_full1024_eer": bool(any_full1024_improvement),
            "3_any_threshold_lowered_overlap_proxy": bool(any_overlap_improvement),
            "4_any_method_improved_impostor_p5": bool(any_impostor_p5_improvement),
            "5_any_method_lowered_genuine_p95": bool(any_genuine_p95_improvement),
            "6_any_frozen_d4_improvement": bool(any_frozen_d4_improvement),
            "7_any_recomputed_d4_improvement": bool(any_recomputed_d4_improvement),
            "8_guardrail_kept": bool(any_guardrail_kept),
            "9_stage1_success": bool(stage1_success),
            "10_recommend_stage2_chaos_binary_head": bool(recommend_stage2),
            "11_failure_mode": failure_mode,
            "12_next_step": "threshold refine first" if recommend_stage1_refine else "move to Stage2 Chaos Binary Head",
        },
        "decision_flags": {
            "stage1_valid": bool(stage1_valid),
            "r0_reproduced": bool(r0_reproduced),
            "r0_full1024_reproduced": bool(r0_full1024_reproduced),
            "r0_d4_reproduced": bool(r0_d4_reproduced),
            "any_full1024_improvement": bool(any_full1024_improvement),
            "any_overlap_improvement": bool(any_overlap_improvement),
            "any_impostor_p5_improvement": bool(any_impostor_p5_improvement),
            "any_frozen_d4_improvement": bool(any_frozen_d4_improvement),
            "any_recomputed_d4_improvement": bool(any_recomputed_d4_improvement),
            "best_candidate_available": bool(best_candidate.get("best_candidate_available", False)),
            "recommend_stage2_chaos_binary_head": bool(recommend_stage2),
            "recommend_stage1_refine": bool(recommend_stage1_refine),
            "recommend_stop_threshold_route": bool(recommend_stop_threshold_route),
        },
        "best_candidate": best_candidate,
        "recommendation_text": recommendation_text,
    }


def build_stage1_markdown_report(
    *,
    summary_rows: list[dict[str, Any]],
    decision_report: dict[str, Any],
    best_candidate: dict[str, Any],
    r0_full1024_reproduced: bool,
    r0_d4_reproduced: bool,
    r0_gate_full1024_observed: float | None = None,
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
        "# Stage1 Threshold-Ranking Report",
        "",
        "## 1. 目的",
        "",
        "本阶段基于 Stage 0 的 hard-binary 诊断结果，优先尝试缓解 near-zero、tail overlap 和 impostor low-tail，而不改 backbone、Final D4 或任何旧目录结果。",
        "",
        "## 2. 数据与基线复现",
        "",
        f"- train/test embedding 已读取；R0 full1024 reproduced = `{str(r0_full1024_reproduced).lower()}`。",
        f"- Final D4 large_100 stolen-key reproduced = `{str(r0_d4_reproduced).lower()}`。",
        f"- R0 gate full1024 EER(frozen protocol) = `{fmt(r0_gate_full1024_observed if r0_gate_full1024_observed is not None else r0['full1024_eer'])}`，"
        f"R0 all-pairs full1024 EER = `{fmt(r0['full1024_eer'])}`，R0 overlap_proxy = `{fmt(r0['full1024_overlap_proxy'])}`。",
        f"- R0 frozen D4 abs_z stolen-key EER = `{fmt(r0['frozen_d4_abs_z_stolen_key_eer'])}`。",
        "",
        "## 3. 方法",
        "",
        "- T1: global per-bit threshold。",
        "- T2: global per-bit threshold + stronger quantization。",
        "- T3: reliability-aware threshold。",
        "- T4: weak sample-adaptive threshold delta=0.05。",
        "- T5: weak sample-adaptive threshold delta=0.10。",
        "- 损失由 pair ranking、impostor floor、genuine、quantization、balance 和 threshold regularization 组成。",
        "",
        "## 4. Full1024 结果",
        "",
    ]
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: EER={fmt(row['full1024_eer'])}, genuine_p95={fmt(row['full1024_genuine_p95'])}, "
            f"impostor_p5={fmt(row['full1024_impostor_p5'])}, overlap_proxy={fmt(row['full1024_overlap_proxy'])}."
        )
    lines.extend(
        [
            "",
            "## 5. D4 结果",
            "",
        ]
    )
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: frozen abs_z={fmt(row['frozen_d4_abs_z_stolen_key_eer'])}, "
            f"frozen abs_q={fmt(row['frozen_d4_abs_q_stolen_key_eer'])}, "
            f"recomputed={fmt(row['recomputed_d4_stolen_key_eer'])}."
        )
    lines.extend(
        [
            "",
            "## 6. Tail 与 bit quality 分析",
            "",
        ]
    )
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: near_zero={fmt(row['near_zero_ratio_010_after'])}, "
            f"genuine_flip={fmt(row['genuine_flip_mean_after'])}, impostor_diff={fmt(row['impostor_diff_mean_after'])}."
        )
    lines.extend(
        [
            "",
            "## 7. Threshold 分析",
            "",
        ]
    )
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: abs_tau_mean={fmt(row['threshold_abs_mean'])}, "
            f"abs_tau_p95={fmt(row['threshold_abs_p95'])}, abs_tau_max={fmt(row['threshold_abs_max'])}."
        )
    lines.extend(
        [
            "",
            "## 8. 最佳候选",
            "",
        ]
    )
    if best_candidate.get("best_candidate_available", False):
        metrics = best_candidate["metrics"]
        lines.append(
            f"- 选择 `{best_candidate['selected_group_name']}`，因为它在 recomputed D4、frozen D4 abs_q、full1024 和 overlap 上的综合排序最优。"
        )
        lines.append(
            f"- 关键指标: recomputed D4={fmt(metrics['recomputed_d4_stolen_key_eer'])}, "
            f"frozen abs_q={fmt(metrics['frozen_d4_abs_q_stolen_key_eer'])}, "
            f"full1024 EER={fmt(metrics['full1024_eer'])}, overlap_proxy={fmt(metrics['full1024_overlap_proxy'])}."
        )
    else:
        lines.append(f"- 没有满足最低标准的候选。原因: {best_candidate.get('selection_reason', 'NA')}.")
    lines.extend(
        [
            "",
            "## 9. 下一步建议",
            "",
            f"- {decision_report['recommendation_text']}",
            "",
            "## 10. 结论",
            "",
            "- Stage 1 {}。".format("成立" if decision_report["decision_flags"]["best_candidate_available"] else "没有形成足够强的阈值路线候选"),
            "",
        ]
    )
    return "\n".join(lines)
