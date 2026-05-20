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
            "bit_balance_mean": nan,
            "near_zero_ratio_010_after": nan,
            "genuine_flip_mean_after": nan,
            "impostor_diff_mean_after": nan,
            "bit_flip_rate_vs_identity": nan,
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

    loss_type = (
        "pair_ranking+impostor_floor+genuine+quant+balance+preserve+decor"
        if str(group_cfg["model_type"]) == "chaos_binary_head" and bool(group_cfg.get("trainable", True))
        else "pair_ranking+impostor_floor+genuine+quant+balance+preserve"
        if bool(group_cfg.get("trainable", True))
        else "identity_baseline"
    )
    return {
        "group_name": str(group_cfg["group_name"]),
        "model_type": str(group_cfg["model_type"]),
        "residual_strength": float(group_cfg.get("residual_strength", 0.0)),
        "T": int(group_cfg.get("T", 0)),
        "alpha": float(group_cfg.get("alpha", 0.0)),
        "state_dim": int(train_info["state_dim_used"]) if train_info is not None and "state_dim_used" in train_info else int(group_cfg.get("state_dim", 1024)),
        "loss_type": loss_type,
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


def _candidate_sort_key(row: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    return (
        float(row["recomputed_d4_stolen_key_eer"]),
        float(row["frozen_d4_abs_q_stolen_key_eer"]),
        float(row["full1024_allpairs_eer"]),
        float(row["full1024_overlap_proxy"]),
        float(row["bit_flip_rate_vs_identity"]),
        float(row["logit_shift_abs_mean"]),
    )


def select_best_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    r0 = next((row for row in summary_rows if row["group_name"] == "R0"), None)
    if r0 is None:
        return {
            "best_candidate_available": False,
            "selected_group_name": None,
            "selection_reason": "missing R0 baseline row",
        }
    candidates = [
        row
        for row in summary_rows
        if row["group_name"] != "R0"
        and str(row["candidate_status"]) == "ok"
        and bool(row["guardrail_unknown_passed"])
        and bool(row["guardrail_revocation_passed"])
        and float(row["full1024_allpairs_eer"]) < float(r0["full1024_allpairs_eer"])
        and float(row["full1024_overlap_proxy"]) < float(r0["full1024_overlap_proxy"])
        and float(row["frozen_d4_abs_q_stolen_key_eer"]) <= float(r0["frozen_d4_reference"])
    ]
    if not candidates:
        return {
            "best_candidate_available": False,
            "selected_group_name": None,
            "selection_reason": "no candidate satisfied both guardrails and the minimum all-pairs/overlap/frozen-D4 criteria",
        }
    ranked = sorted(candidates, key=_candidate_sort_key)
    best = dict(ranked[0])
    return {
        "best_candidate_available": True,
        "selected_group_name": best["group_name"],
        "selection_reason": "sorted by recomputed D4, frozen D4 abs_q, full1024 all-pairs EER, overlap proxy, bit flip rate, and logit shift magnitude",
        "metrics": {
            "recomputed_d4_stolen_key_eer": best["recomputed_d4_stolen_key_eer"],
            "frozen_d4_abs_q_stolen_key_eer": best["frozen_d4_abs_q_stolen_key_eer"],
            "full1024_allpairs_eer": best["full1024_allpairs_eer"],
            "full1024_overlap_proxy": best["full1024_overlap_proxy"],
            "bit_flip_rate_vs_identity": best["bit_flip_rate_vs_identity"],
            "logit_shift_abs_mean": best["logit_shift_abs_mean"],
        },
    }


def _any(rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> bool:
    return any(predicate(row) for row in rows)


def _best_in_rows(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    ok_rows = [row for row in rows if str(row["candidate_status"]) == "ok"]
    if not ok_rows:
        return None
    return sorted(ok_rows, key=_candidate_sort_key)[0]


def build_decision_report(
    *,
    summary_rows: list[dict[str, Any]],
    r0_reproduced: bool,
    r0_full1024_reproduced: bool,
    r0_d4_reproduced: bool,
    best_candidate: dict[str, Any],
    final_d4_target: float,
) -> dict[str, Any]:
    r0 = next(row for row in summary_rows if row["group_name"] == "R0")
    non_r0 = [row for row in summary_rows if row["group_name"] != "R0" and str(row["candidate_status"]) == "ok"]
    linear_rows = [row for row in non_r0 if row["group_name"] == "B1"]
    mlp_rows = [row for row in non_r0 if row["group_name"] in {"B2", "B3"}]
    chaos_rows = [row for row in non_r0 if row["group_name"] in {"C1", "C2"}]

    any_full1024_improvement = _any(non_r0, lambda row: float(row["delta_allpairs_eer_vs_R0"]) < 0.0)
    any_overlap_improvement = _any(non_r0, lambda row: float(row["delta_overlap_proxy_vs_R0"]) < 0.0)
    any_impostor_p5_improvement = _any(non_r0, lambda row: float(row["full1024_impostor_p5"]) > float(r0["full1024_impostor_p5"]))
    any_genuine_p95_improvement = _any(non_r0, lambda row: float(row["full1024_genuine_p95"]) < float(r0["full1024_genuine_p95"]))
    any_frozen_d4_improvement = _any(non_r0, lambda row: float(row["frozen_d4_abs_q_stolen_key_eer"]) < float(final_d4_target))
    any_recomputed_d4_improvement = _any(non_r0, lambda row: float(row["recomputed_d4_stolen_key_eer"]) < float(final_d4_target))
    guardrail_kept = _any(non_r0, lambda row: bool(row["guardrail_unknown_passed"]) and bool(row["guardrail_revocation_passed"]))

    linear_effective = _any(linear_rows, lambda row: bool(row["guardrail_unknown_passed"]) and bool(row["guardrail_revocation_passed"]) and (float(row["delta_allpairs_eer_vs_R0"]) < 0.0 or float(row["delta_overlap_proxy_vs_R0"]) < 0.0))
    mlp_effective = _any(mlp_rows, lambda row: bool(row["guardrail_unknown_passed"]) and bool(row["guardrail_revocation_passed"]) and (float(row["delta_allpairs_eer_vs_R0"]) < 0.0 or float(row["delta_overlap_proxy_vs_R0"]) < 0.0))

    best_linear = _best_in_rows(linear_rows)
    best_mlp = _best_in_rows(mlp_rows)
    best_chaos = _best_in_rows(chaos_rows)
    mlp_better_than_linear = bool(best_mlp is not None and (best_linear is None or _candidate_sort_key(best_mlp) < _candidate_sort_key(best_linear)))
    chaos_better_than_mlp = bool(best_chaos is not None and (best_mlp is None or _candidate_sort_key(best_chaos) < _candidate_sort_key(best_mlp)))

    if not r0_reproduced:
        failure_mode_like = "residual head insufficient"
    elif not any_frozen_d4_improvement and not any_recomputed_d4_improvement and (any_full1024_improvement or any_overlap_improvement):
        failure_mode_like = "loss not aligned with D4"
    elif chaos_rows and not chaos_better_than_mlp and any(str(row["candidate_status"]) == "failed_nan" for row in summary_rows if row["group_name"] in {"C1", "C2"}):
        failure_mode_like = "chaos head unstable"
    elif any_full1024_improvement or any_overlap_improvement:
        failure_mode_like = "D4 not benefiting"
    else:
        failure_mode_like = "raw embedding-level post-processing insufficient"

    stage2_valid = bool(r0_reproduced)
    stage2_success = bool(stage2_valid and best_candidate.get("best_candidate_available", False))
    recommend_stage2_refine = bool(stage2_valid and not stage2_success and (any_full1024_improvement or any_overlap_improvement or any_frozen_d4_improvement or any_recomputed_d4_improvement))
    recommend_stage3_key_conditioned = bool(stage2_success)
    recommend_backbone_tail_training = bool(stage2_valid and not stage2_success and not any_frozen_d4_improvement and not any_recomputed_d4_improvement)
    recommend_stop_binary_head_route = bool(stage2_valid and not any_full1024_improvement and not any_overlap_improvement and not any_frozen_d4_improvement and not any_recomputed_d4_improvement)

    if stage2_success:
        next_step = "keep the best residual binary head as a candidate and prepare Stage3 key-conditioned protected binary"
    elif recommend_stage2_refine:
        next_step = "refine Stage2 loss weighting and residual regularization before moving to Stage3"
    elif recommend_backbone_tail_training:
        next_step = "switch to backbone-tail training because raw embedding post-processing is likely insufficient"
    else:
        next_step = "do not proceed to Stage3 yet"

    recommendation_lines = [
        "Stage 2 先完成了 R0 full1024 与 frozen D4 门禁复现，因此本轮 residual binary head 结果具备可比性。" if r0_reproduced else "R0 门禁没有稳定复现，因此本轮 Stage 2 结果不能作为进入后续 protected binary 的可靠依据。",
        "从 full1024 all-pairs 角度看，当前 residual head 路线{}。".format("出现了可见改善" if any_full1024_improvement else "没有形成稳定改善"),
        "从 overlap_proxy、impostor p5 和 genuine p95 看，当前方法{}。".format("对 tail overlap 有一定缓解" if any_overlap_improvement or any_impostor_p5_improvement or any_genuine_p95_improvement else "仍然主要受 tail overlap 与 low-tail 约束"),
        "Frozen D4 与 recomputed D4 {}。".format("至少有一条口径出现提升" if any_frozen_d4_improvement or any_recomputed_d4_improvement else "整体没有稳定受益"),
        "普通 MLP 相对 linear residual {}，Chaos Binary Head 相对普通 MLP {}。".format("更有希望" if mlp_better_than_linear else "没有明显更强", "更优" if chaos_better_than_mlp else "没有证明更优"),
        "unknown-key 与 revocation guardrail {}。".format("总体保持" if guardrail_kept else "存在退化风险"),
        "综合来看，{}。".format(
            "建议以最佳 Stage2 候选为基础进入 Stage 3 key-conditioned protected binary" if recommend_stage3_key_conditioned else
            "建议继续做 Stage2 refine" if recommend_stage2_refine else
            "更适合转向 backbone-tail training 或停止 binary head route"
        ),
    ]

    return {
        "answers": {
            "1_r0_reproduced": bool(r0_reproduced),
            "2_linear_residual_effective": bool(linear_effective),
            "3_mlp_residual_effective": bool(mlp_effective),
            "4_chaos_binary_head_better_than_mlp": bool(chaos_better_than_mlp),
            "5_any_method_lowered_full1024_allpairs_eer": bool(any_full1024_improvement),
            "6_any_method_lowered_overlap_proxy": bool(any_overlap_improvement),
            "7_any_method_improved_impostor_p5": bool(any_impostor_p5_improvement),
            "8_any_method_lowered_genuine_p95": bool(any_genuine_p95_improvement),
            "9_any_frozen_d4_improvement": bool(any_frozen_d4_improvement),
            "10_any_recomputed_d4_improvement": bool(any_recomputed_d4_improvement),
            "11_unknown_revocation_guardrail_kept": bool(guardrail_kept),
            "12_stage2_success": bool(stage2_success),
            "13_recommend_stage2_refine": bool(recommend_stage2_refine),
            "14_recommend_stage3_key_conditioned": bool(recommend_stage3_key_conditioned),
            "15_failure_mode_like": failure_mode_like,
            "16_next_step": next_step,
        },
        "decision_flags": {
            "stage2_valid": bool(stage2_valid),
            "r0_reproduced": bool(r0_reproduced),
            "r0_full1024_reproduced": bool(r0_full1024_reproduced),
            "r0_d4_reproduced": bool(r0_d4_reproduced),
            "any_full1024_improvement": bool(any_full1024_improvement),
            "any_overlap_improvement": bool(any_overlap_improvement),
            "any_impostor_p5_improvement": bool(any_impostor_p5_improvement),
            "any_frozen_d4_improvement": bool(any_frozen_d4_improvement),
            "any_recomputed_d4_improvement": bool(any_recomputed_d4_improvement),
            "mlp_better_than_linear": bool(mlp_better_than_linear),
            "chaos_better_than_mlp": bool(chaos_better_than_mlp),
            "best_candidate_available": bool(best_candidate.get("best_candidate_available", False)),
            "recommend_stage2_refine": bool(recommend_stage2_refine),
            "recommend_stage3_key_conditioned": bool(recommend_stage3_key_conditioned),
            "recommend_backbone_tail_training": bool(recommend_backbone_tail_training),
            "recommend_stop_binary_head_route": bool(recommend_stop_binary_head_route),
        },
        "best_candidate": best_candidate,
        "recommendation_text": " ".join(recommendation_lines),
    }


def build_stage2_markdown_report(
    *,
    summary_rows: list[dict[str, Any]],
    decision_report: dict[str, Any],
    best_candidate: dict[str, Any],
    r0_full1024_reproduced: bool,
    r0_d4_reproduced: bool,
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
        "# Stage2 Binary Head Report",
        "",
        "## 1. 目的",
        "",
        "本阶段基于 Stage 1 的失败结论，放弃单纯移动 threshold 的路线，转向 residual binary-logit correction：`q = z + rho * Delta(z)`。",
        "",
        "## 2. 数据与基线复现",
        "",
        f"- train/test embedding 已读取；R0 full1024 reproduced = `{str(r0_full1024_reproduced).lower()}`。",
        f"- Final D4 large_100 stolen-key reproduced = `{str(r0_d4_reproduced).lower()}`。",
        f"- R0 gate full1024 EER = `{fmt(r0['full1024_gate_eer'])}`，R0 all-pairs full1024 EER = `{fmt(r0['full1024_allpairs_eer'])}`，R0 overlap_proxy = `{fmt(r0['full1024_overlap_proxy'])}`。",
        f"- R0 frozen D4 abs_z stolen-key EER = `{fmt(r0['frozen_d4_abs_z_stolen_key_eer'])}`。",
        "",
        "## 3. 方法",
        "",
        "- B1: Linear residual head。",
        "- B2/B3: MLP residual head。",
        "- C1: Chaos Binary Head T=3。",
        "- C2: Chaos Binary Head T=5。",
        "- 统一 residual 形式为 `q = z + rho * Delta(z)`。",
        "- 损失由 pair ranking、impostor floor、genuine、quantization、balance、preservation 和 chaos decor 组成。",
        "",
        "## 4. Full1024 结果",
        "",
    ]
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: gate={fmt(row['full1024_gate_eer'])}, all_pairs={fmt(row['full1024_allpairs_eer'])}, "
            f"genuine_p95={fmt(row['full1024_genuine_p95'])}, impostor_p5={fmt(row['full1024_impostor_p5'])}, overlap_proxy={fmt(row['full1024_overlap_proxy'])}."
        )
    lines.extend(["", "## 5. D4 结果", ""])
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: frozen abs_z={fmt(row['frozen_d4_abs_z_stolen_key_eer'])}, "
            f"frozen abs_q={fmt(row['frozen_d4_abs_q_stolen_key_eer'])}, recomputed={fmt(row['recomputed_d4_stolen_key_eer'])}."
        )
    lines.extend(["", "## 6. Logit Shift 与 Bit Quality", ""])
    for row in non_r0:
        lines.append(
            f"- {row['group_name']}: shift_abs_mean={fmt(row['logit_shift_abs_mean'])}, bit_flip={fmt(row['bit_flip_rate_vs_identity'])}, "
            f"near_zero={fmt(row['near_zero_ratio_010_after'])}, genuine_flip={fmt(row['genuine_flip_mean_after'])}, impostor_diff={fmt(row['impostor_diff_mean_after'])}."
        )
    lines.extend(["", "## 7. MLP vs Chaos Head", ""])
    lines.append(
        f"- chaos head 是否优于普通 MLP: `{str(decision_report['decision_flags']['chaos_better_than_mlp']).lower()}`。"
    )
    if not decision_report["decision_flags"]["chaos_better_than_mlp"]:
        lines.append("- 当前结果没有证明 chaos head 比普通 MLP 更有效，因此不能夸大 chaos 作用。")
    lines.extend(["", "## 8. 最佳候选", ""])
    if best_candidate.get("best_candidate_available", False):
        metrics = best_candidate["metrics"]
        lines.append(
            f"- 选择 `{best_candidate['selected_group_name']}`，因为它在 recomputed D4、frozen D4 abs_q、all-pairs EER 与 overlap proxy 上的综合排序最优。"
        )
        lines.append(
            f"- 关键指标: recomputed D4={fmt(metrics['recomputed_d4_stolen_key_eer'])}, frozen abs_q={fmt(metrics['frozen_d4_abs_q_stolen_key_eer'])}, "
            f"all_pairs EER={fmt(metrics['full1024_allpairs_eer'])}, overlap_proxy={fmt(metrics['full1024_overlap_proxy'])}."
        )
    else:
        lines.append(f"- 没有满足最低标准的候选。原因: {best_candidate.get('selection_reason', 'NA')}.")
    lines.extend(["", "## 9. 下一步建议", ""])
    lines.append(f"- {decision_report['recommendation_text']}")
    lines.extend(["", "## 10. 结论", ""])
    lines.append("- Stage 2 {}。".format("成立并形成了可继续推进的候选" if best_candidate.get("best_candidate_available", False) else "没有形成足够强的 residual binary head 候选"))
    lines.append("")
    return "\n".join(lines)


def build_readme_text(decision_report: dict[str, Any], best_candidate: dict[str, Any]) -> str:
    current_conclusion = (
        f"当前最佳候选为 {best_candidate['selected_group_name']}。"
        if best_candidate.get("best_candidate_available", False)
        else "当前没有满足最低标准的 Stage 2 候选。"
    )
    return "\n".join(
        [
            "# README Stage2 Binary Head",
            "",
            "1. 本目录是 Chaos-Binarization-Improve 的 Stage 2。",
            "2. 本阶段只训练 residual binary head，不训练 backbone。",
            "3. 输入来自 frozen iter2 embeddings，以及 Stage 0 / Stage 1 diagnostics。",
            "4. `results/` 下保存 full1024、frozen D4、recomputed D4、bit quality、logit shift 与最终决策文件。",
            "5. 运行方式:",
            "",
            "```bash",
            "cd /root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage2-BinaryHead",
            "PYTHONDONTWRITEBYTECODE=1 python run_stage2_binary_head.py",
            "```",
            "",
            "6. 主要查看 `results/stage2_summary.csv`、`results/stage2_decision_report.json` 和 `reports/stage2_binary_head_report.md`。",
            "7. 如果 best candidate 同时满足 guardrail，并且 full1024 all-pairs、overlap 与 frozen D4 abs_q 优于基线，可以考虑进入 Stage 3；否则优先考虑 refine 或 backbone-tail training。",
            f"8. 当前结论: {decision_report['recommendation_text']} {current_conclusion}",
            "",
        ]
    )

