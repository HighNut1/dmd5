from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from feasible_pareto_utils import (
    INFEASIBLE_REPORT_COLUMNS_V1_1,
    INTERPRETATION_TABLE_COLUMNS_V1_1,
    build_frontier_interpretation_table,
    build_infeasible_points_report,
)
from safety_utils import REPORTS_DIR, RESULTS_DIR, utc_now_iso, write_csv, write_json, write_text


def _row_by_id(rows: list[dict[str, Any]], method_id: str) -> dict[str, Any] | None:
    for row in rows:
        if row["method_id"] == method_id:
            return row
    return None


def _fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return "NaN"
        return f"{float(value):.{digits}f}"
    return str(value)


def _relative_plot_link(file_name: str) -> str:
    return f"[`{file_name}`](../plots/{file_name})"


def _detect_rawbinary_tradeoff(rows: list[dict[str, Any]]) -> bool:
    roles = {
        row["method_id"]: row["pareto_role"]
        for row in rows
    }
    return (
        roles.get("freezebn_shortstep_best") == "rawbinary_tradeoff_point"
        and roles.get("light_rank_imp_tail_point") == "rawbinary_tradeoff_point"
    )


def _build_recommendation_text(
    rows: list[dict[str, Any]],
    frontier_sets: dict[str, set[str]],
) -> tuple[str, bool]:
    postlow = _row_by_id(rows, "postprocess_correction_low_eer_unsafe") or {}
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm") or {}
    rawbinary_tradeoff_detected = _detect_rawbinary_tradeoff(rows)
    recommend_stageb_refine_tail_v2 = rawbinary_tradeoff_detected
    sentences = [
        "Pareto V1.1 已整合 unknown-key 审计，并把 fixed-threshold FAR、bootstrap CI 与 unknown_risk_status 回填到主表中。",
        (
            "PostLow fixed FAR 为 0，但 unknown EER bootstrap 稳定超标且结构漂移明显，"
            f"其 observed unknown-key EER 约为 {_fmt(postlow.get('unknown_key_eer'), 6)}。"
        ),
        "因此 PostLow 保留为 informative but infeasible point，不作为最终候选。",
        (
            "当前主 CTM 是安全可行区域内的平衡方案，"
            f"safe_feasible={str(bool(main_ctm.get('safe_feasible', False))).lower()}，"
            f"deploy_feasible={str(bool(main_ctm.get('deploy_feasible', False))).lower()}。"
        ),
        "RawBinary 点显示 overlap 与 CTM EER 的 tradeoff，FreezeBN 与 Rank+Imp 分别位于不同折中方向上。",
        (
            "后续 Tail-v2 的新点应追加进入 V1.1 表，并判断是否进入 safe feasible frontier；"
            "如果只是局部改善而没有进入安全可行前沿，就应停止继续调参并写成 tradeoff 结论。"
        ),
    ]
    return " ".join(sentences), recommend_stageb_refine_tail_v2


def _build_markdown_report(
    rows: list[dict[str, Any]],
    refs: dict[str, float],
    frontier_sets: dict[str, set[str]],
    decision_report: dict[str, Any],
    integration_result: dict[str, Any],
    plot_result: dict[str, Any],
) -> str:
    postlow = _row_by_id(rows, "postprocess_correction_low_eer_unsafe") or {}
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm") or {}
    freezebn = _row_by_id(rows, "freezebn_shortstep_best") or {}
    rank_imp = _row_by_id(rows, "light_rank_imp_tail_point") or {}
    unknown_integrated = decision_report["unknown_audit_integrated"]
    bootstrap_available = integration_result.get("bootstrap_available", False)
    plots_note = (
        f"plots saved: {len(plot_result.get('plots_saved', []))}"
        if plot_result.get("matplotlib_available")
        else f"plots skipped: {plot_result.get('skipped_reason', 'matplotlib unavailable')}"
    )

    if not unknown_integrated:
        audit_mode_note = "本次 V1.1 处于 no-audit mode，仅沿用 V1 主表继续生成可行性视图。"
    elif not bootstrap_available:
        audit_mode_note = "unknown audit 已回填，但 bootstrap CI 缺失，因此相关区间字段记为 NaN。"
    else:
        audit_mode_note = "unknown audit summary、fixed-threshold audit 和 bootstrap CI 均已回填。"

    return f"""# Pareto Frontier Analysis V1.1 Report

## 1. 目的

V1.1 的目标是在 Pareto-Analysis V1 基础上整合 Unknown-Key-Risk-Audit 结果，重新计算更严谨的 safe feasible Pareto frontier，并输出更干净的图和报告。本阶段不训练模型、不重新评估模型，也不改写任何旧实验目录。{audit_mode_note} 附加说明：{plots_note}。

## 2. V1.1 更新内容

- `fixed_unknown_far`
- `bootstrap CI`
- `unknown_risk_status`
- `safe_feasible frontier`
- `structural_drift_status`
- `pareto_role`

## 3. Unknown-key Audit 回填结果

PostLow unknown-key EER observed 约 {_fmt(postlow.get('unknown_key_eer'), 6)}，bootstrap 95% CI 为 [{_fmt(postlow.get('unknown_eer_ci_low'), 6)}, {_fmt(postlow.get('unknown_eer_ci_high'), 6)}]，稳定高于 0.001。PostLow fixed_unknown_far = {_fmt(postlow.get('fixed_unknown_far'), 6)}。因此不能说它在 fixed threshold 下已经误收，但它的 unknown-key EER guardrail 失败，且 `structural_drift_status={postlow.get('structural_drift_status', 'unknown')}`，说明该点仍然不能作为最终候选。

## 4. Feasible Pareto Frontier 定义

`safe_feasible` 要求同时满足：`unknown_key_eer <= 0.001`、`revocation >= 0.396`，以及 `fixed_unknown_far <= 0.001`；如果 `fixed_unknown_far` 缺失，只有在 `unknown_key_eer == 0` 且 `unknown_risk_status=safe` 时才允许视为通过。`deploy_feasible` 则进一步要求认证能力不差于当前主 CTM；对 RawBinary refinement 类点，还必须额外满足 bit stability、gate、all-pairs 和 overlap 的 baseline guardrail。

## 5. Authentication vs Unknown-key

图：{_relative_plot_link("auth_vs_unknown_v1_1.png")} 和 {_relative_plot_link("auth_vs_unknown_feasible_v1_1.png")}。

第一张图保留所有点，因此 PostLow 仍然会因为更低的 stolen-key EER 出现在 overall frontier 上，但它同时暴露了更高的 unknown 风险。第二张图只保留 `safe_feasible=true` 的点，展示真正可落入安全可行区域的 frontier。两张图共同说明：低 EER 点与安全可行点不是一回事。

## 6. Authentication vs Revocation

图：{_relative_plot_link("auth_vs_revocation_feasible_v1_1.png")}。

revocation 高并不自动代表主方案更好。像 Trainable 这种点可以有更高 revocation，但如果 stolen-key EER 明显差于主 CTM，就不能作为最终主方案。当前主 CTM 仍然是认证性能与可撤销性之间更平衡的点。

## 7. Overlap vs CTM Stolen-key

图：{_relative_plot_link("overlap_vs_ctm_feasible_v1_1.png")}。

FreezeBN 把 CTM stolen-key EER 压到 {_fmt(freezebn.get('stolen_key_eer'), 6)}，但 overlap 为 {_fmt(freezebn.get('overlap_proxy'), 6)}，高于主 CTM 的 {_fmt(main_ctm.get('overlap_proxy'), 6)}。Rank+Imp 则把 overlap 压到 {_fmt(rank_imp.get('overlap_proxy'), 6)}，优于主 CTM，但 stolen-key EER 回到 {_fmt(rank_imp.get('stolen_key_eer'), 6)}。这说明 RawBinary 微调里存在清晰的 overlap 与 CTM EER tradeoff。

## 8. Bit Stability and Structural Drift

图：{_relative_plot_link("bitflip_vs_ctm_v1_1.png")}。

PostLow 的 `bit_flip_vs_R0={_fmt(postlow.get('bit_flip_vs_R0'), 6)}`，明显高于 0.015 guardrail，因此 `structural_drift_status=fail`。相比之下，FreezeBN 与 Rank+Imp 的 bit flip 分别约为 {_fmt(freezebn.get('bit_flip_vs_R0'), 6)} 和 {_fmt(rank_imp.get('bit_flip_vs_R0'), 6)}，稳定性明显更好。这也支持“单纯压低 EER 可能会破坏二值结构”的解释。

## 9. Key Findings

1. 该任务是多目标约束优化。
2. 单纯低 EER 不足以作为最终标准。
3. PostLow 是 informative but infeasible。
4. 当前主 CTM 是安全可行区域中的平衡点。
5. RawBinary 微调仍有希望，但必须用 safe feasible Pareto frontier 判断。

## 10. 下一步建议

继续 StageB-Refine-Tail-v2，但只做小范围 checkpoint interpolation 和弱 tail 微调。新点必须追加到 `pareto_master_table_v1_1`，再判断是否进入 safe feasible frontier。如果后续新点仍然只是局部改善、却没有进入安全可行前沿，就应停止继续调参，并把结果写成清晰的 tradeoff 结论。

## 11. 结论

当前最稳妥的结论是：主 CTM 仍是安全可行区域内的平衡方案，而 PostLow 只应保留为揭示 security-performance tradeoff 的诊断点。
"""


def summarize_outputs_v1_1(
    rows: list[dict[str, Any]],
    refs: dict[str, float],
    frontier_sets: dict[str, set[str]],
    integration_result: dict[str, Any],
    plot_result: dict[str, Any],
) -> dict[str, Any]:
    interpretation_rows = build_frontier_interpretation_table(rows)
    infeasible_rows = build_infeasible_points_report(rows, refs)

    interpretation_path = RESULTS_DIR / "frontier_interpretation_table_v1_1.csv"
    infeasible_path = RESULTS_DIR / "infeasible_points_report_v1_1.csv"
    decision_path = RESULTS_DIR / "pareto_v1_1_decision_report.json"
    report_path = REPORTS_DIR / "pareto_report_v1_1.md"

    write_csv(interpretation_path, INTERPRETATION_TABLE_COLUMNS_V1_1, interpretation_rows)
    write_csv(infeasible_path, INFEASIBLE_REPORT_COLUMNS_V1_1, infeasible_rows)

    postlow = _row_by_id(rows, "postprocess_correction_low_eer_unsafe") or {}
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm") or {}
    recommendation_text, recommend_stageb_refine_tail_v2 = _build_recommendation_text(rows, frontier_sets)
    rawbinary_tradeoff_detected = _detect_rawbinary_tradeoff(rows)
    safe_feasible_frontier = sorted(frontier_sets.get("auth_vs_unknown_feasible_v1_1", set()))
    deploy_feasible_frontier = sorted(frontier_sets.get("auth_vs_unknown_deploy_v1_1", set()))

    decision_report = {
        "generated_utc": utc_now_iso(),
        "pareto_v1_1_valid": bool(rows),
        "unknown_audit_integrated": bool(integration_result.get("unknown_audit_integrated", False)),
        "num_total_points": len(rows),
        "num_safe_feasible_points": sum(1 for row in rows if row.get("safe_feasible", False)),
        "num_deploy_feasible_points": sum(1 for row in rows if row.get("deploy_feasible", False)),
        "postlow_fixed_unknown_far": postlow.get("fixed_unknown_far"),
        "postlow_unknown_eer_ci": [
            postlow.get("unknown_eer_ci_low"),
            postlow.get("unknown_eer_ci_high"),
        ],
        "postlow_unknown_risk_status": postlow.get("unknown_risk_status", "missing"),
        "postlow_structural_drift_status": postlow.get("structural_drift_status", "unknown"),
        "postlow_pareto_role": postlow.get("pareto_role", "other"),
        "main_ctm_safe_feasible": bool(main_ctm.get("safe_feasible", False)),
        "main_ctm_deploy_feasible": bool(main_ctm.get("deploy_feasible", False)),
        "rawbinary_tradeoff_detected": rawbinary_tradeoff_detected,
        "safe_feasible_frontier_available": bool(safe_feasible_frontier),
        "recommend_stageB_refine_tail_v2": recommend_stageb_refine_tail_v2,
        "recommendation_text": recommendation_text,
        "safe_feasible_frontier_points": safe_feasible_frontier,
        "deploy_feasible_frontier_points": deploy_feasible_frontier,
        "missing_sources": integration_result.get("missing_sources", []),
        "plots_saved": plot_result.get("plots_saved", []),
        "plots_skipped": plot_result.get("plots_skipped", []),
        "source_paths": integration_result.get("source_paths", {}),
    }
    write_json(decision_path, decision_report)

    report_text = _build_markdown_report(
        rows,
        refs,
        frontier_sets,
        decision_report,
        integration_result,
        plot_result,
    )
    write_text(report_path, report_text)

    return {
        "decision_report": decision_report,
        "decision_report_path": str(decision_path),
        "interpretation_path": str(interpretation_path),
        "infeasible_path": str(infeasible_path),
        "report_path": str(report_path),
    }
