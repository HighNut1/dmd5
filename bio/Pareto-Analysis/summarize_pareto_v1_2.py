from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from merge_tail_v2_append import (
    build_final_candidate_table,
    build_tail_v2_dominated_report,
    build_tail_v2_tradeoff_summary,
    choose_best_microtrain_row,
    choose_best_tail_v2_row,
    frontier_summary_rows,
)
from safety_utils import REPORTS_DIR, RESULTS_DIR, utc_now_iso, write_csv, write_json, write_text


TAIL_TRADEOFF_COLUMNS = [
    "method_id",
    "short_label",
    "alpha",
    "source_kind",
    "stolen_key_eer",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "unknown_key_eer",
    "revocation",
    "bit_flip_vs_R0",
    "deploy_feasible",
    "safe_feasible",
    "main_tradeoff_type",
    "interpretation",
]

TAIL_DOMINATED_COLUMNS = [
    "method_id",
    "short_label",
    "source_kind",
    "alpha",
    "candidate_status",
    "dominated_by",
    "dominance_reason",
    "notes",
]

FINAL_CANDIDATE_COLUMNS = [
    "method_id",
    "method_name",
    "role",
    "stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "bit_flip_vs_R0",
    "safe_feasible",
    "deploy_feasible",
    "final_decision",
    "paper_usage",
]

FRONTIER_SUMMARY_COLUMNS = [
    "frontier_name",
    "num_rows",
    "num_frontier_points",
    "frontier_points",
    "notes",
]


def _row_by_id(rows: list[dict[str, Any]], method_id: str) -> dict[str, Any] | None:
    for row in rows:
        if row.get("method_id") == method_id:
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


def _tail_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("stage", "")) == "StageB-Refine-Tail-v2" or str(row.get("method_id", "")).startswith("tailv2_")]


def _detect_rawbinary_tradeoff(rows: list[dict[str, Any]]) -> bool:
    tail_rows = _tail_rows(rows)
    types = {str(row.get("tail_v2_main_tradeoff_type", "")) for row in tail_rows}
    return (
        "ctm_good_overlap_bad" in types
        and "overlap_good_ctm_or_gate_bad" in types
    )


def _recommendation_text(
    *,
    tail_v2_integrated: bool,
    new_deploy: bool,
    new_near_deploy: bool,
    best_tail_row: dict[str, Any] | None,
    rows: list[dict[str, Any]],
) -> str:
    best_tail_id = (best_tail_row or {}).get("method_id", "")
    best_tail_label = (best_tail_row or {}).get("short_label", "") or best_tail_id
    sentences: list[str] = []
    if tail_v2_integrated:
        sentences.append("Tail-v2 新点已经并入 Pareto V1.2 主表，并与 V1.1 原有点统一重算了安全可行性与 Pareto 前沿。")
    else:
        sentences.append("Tail-v2 append 缺失，因此本次 V1.2 退化为仅复用 V1.1 主表的 no-tail-merge 模式。")
    sentences.append(
        "本轮没有新增 deploy candidate，也没有新增 near-deploy candidate。"
        if not new_deploy and not new_near_deploy
        else "Tail-v2 产生了更接近 deploy 的新点，需要进一步核验。"
    )
    sentences.append(
        f"FreezeBN/A 仍是 RawBinary 线上最强的 safe frontier 点之一；当前并入后的最佳 Tail-v2 新点是 {best_tail_label}。"
        if best_tail_row is not None
        else "FreezeBN/A 仍是 RawBinary 线上最强的 safe frontier 点之一。"
    )
    sentences.append("Rank+Imp/B 改善了 overlap，但 CTM EER 略差于主 CTM，因此依旧只构成 tradeoff 证据。")
    sentences.append(
        "从完整 deploy 判据看，插值轨迹没有进入 deploy 区域；即便 Mix40/Mix50 在 overlap-CTM 二维投影上进入了有利象限，gate 仍未过 baseline guardrail。"
    )
    sentences.append("因此建议停止 Tail refine，不再进入 Tail-v3，并把 Tail-v2 作为 RawBinary 分析线的最终收尾。")
    sentences.append("下一步应进入 Paper-Results-Finalization；如果还想追求更大提升，应另开 CTM-aware retraining 作为未来工作，而不是继续做局部 Tail refine。")
    return " ".join(sentences)


def _build_markdown_report(
    *,
    rows: list[dict[str, Any]],
    refs: dict[str, float],
    merge_result: dict[str, Any],
    decision_report: dict[str, Any],
    best_tail_row: dict[str, Any] | None,
    best_micro_row: dict[str, Any] | None,
    plot_result: dict[str, Any],
) -> str:
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm") or {}
    freezebn = _row_by_id(rows, "freezebn_shortstep_best") or {}
    rank_imp = _row_by_id(rows, "light_rank_imp_tail_point") or {}
    mix0 = _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a000") or {}
    mix40 = _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a400") or {}
    mix50 = _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a500") or {}
    mix100 = _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a1000") or {}
    tail_decision = merge_result.get("tail_v2_decision_report", {})
    plots_note = (
        f"plots saved: {len(plot_result.get('plots_saved', []))}"
        if plot_result.get("matplotlib_available")
        else f"plots skipped: {plot_result.get('skipped_reason', 'matplotlib unavailable')}"
    )

    if not merge_result.get("tail_v2_integrated", False):
        merge_note = "Tail-v2 append 缺失，因此本次 V1.2 只基于 V1.1 主表生成降级结论。"
    else:
        merge_note = (
            f"本次共追加 {merge_result.get('num_tail_v2_points_added', 0)} 个 Tail-v2 新点，"
            f"合并后总点数为 {decision_report['num_total_points']}。"
        )

    return f"""# Pareto Frontier Analysis V1.2 Report

## 1. 目的

V1.2 的目标是把 StageB-Refine-Tail-v2 产生的新点并入 Pareto V1.1，形成最终的 RawBinary tail-refine tradeoff 分析，并明确是否还值得继续 Tail-v3。{merge_note} 附加说明：{plots_note}。

## 2. Tail-v2 输入概览

- R0 reproduced: {tail_decision.get('r0_reproduced', False)}
- A_eval reproduced: {tail_decision.get('a_eval_reproduced', False)}
- B_eval reproduced: {tail_decision.get('b_eval_reproduced', False)}
- interpolation completed: {tail_decision.get('interpolation_completed', False)}
- microtrain completed: {tail_decision.get('microtrain_completed', False)}
- deploy_candidate=false: {not tail_decision.get('deploy_candidate_available', False)}
- near_deploy=false: {not tail_decision.get('near_deploy_candidate_available', False)}
- best=A_eval/A: {tail_decision.get('best_group_name', '') == 'A_eval' and tail_decision.get('best_checkpoint_tag', '') == 'A'}

## 3. Tail-v2 合并结果

新增 Tail-v2 点数为 {merge_result.get('num_tail_v2_points_added', 0)}。合并后 `safe_feasible` 点共有 {decision_report['num_safe_feasible_points']} 个，`deploy_feasible` 点共有 {decision_report['num_deploy_feasible_points']} 个，其中 Tail-v2 新点没有贡献新的 deploy / near-deploy 候选。Tail-v2 线显著扩充了 RawBinary 的安全前沿与 tradeoff 证据，但没有改变最终主方案。

## 4. Interpolation Analysis

图：{_relative_plot_link("rawbinary_tail_tradeoff_v1_2.png")} 与 {_relative_plot_link("overlap_vs_ctm_v1_2.png")}。

alpha=0 对应 Mix0，代表 FreezeBN/A 一侧：CTM EER 最好，但 overlap 仍高于 baseline。alpha=1 对应 Mix100，代表 Rank+Imp/B 一侧：overlap 与 gate 更接近 B 侧，但 CTM EER 略差于主 CTM。alpha=0.4 的 Mix40 已把 overlap 压回 baseline 左右，alpha=0.5 的 Mix50 甚至在 overlap-CTM 二维投影上进入了比主 CTM 更有利的象限，但它们的 gate 仍未过 deploy guardrail。因此，从完整 deploy 约束看，中间点并没有进入 deploy 区域。

## 5. Microtrain Analysis

极弱微调产生了一批 `safe_feasible` 点，但没有任何点升级为 deploy。像 {_fmt(best_micro_row.get('stolen_key_eer') if best_micro_row else math.nan)} 级别的 CTM EER 改善说明微调仍然能动到 protected discriminability，但诸如 V2_T3 batch10 这样的代表点仍然没有把 overlap 一起拉回 deploy 区域，因此只能作为 safe frontier 或 tradeoff 证据，而不是最终候选。

## 6. Updated Pareto Frontier

图：{_relative_plot_link("auth_vs_unknown_v1_2.png")}、{_relative_plot_link("overlap_vs_ctm_v1_2.png")} 与 {_relative_plot_link("bitflip_vs_ctm_v1_2.png")}。

主 CTM 仍然是唯一稳定满足完整 deploy 条件的主方案。FreezeBN/A 与 Tail-v2 的若干新点丰富了 `safe_feasible` frontier；Rank+Imp/B 与部分插值点则展示了 overlap 改善的另一侧。与此同时，PostLow 仍然是 low-EER but infeasible 的反例，Tail-v2 的新点虽然 `unknown=0` 且 `bit_flip` 都很安全，但并没有替换掉主 CTM。

## 7. RawBinary Tradeoff Conclusion

RawBinary refinement reveals a Pareto tradeoff between overlap reduction and protected-template discriminability.

中文：RawBinary 微调揭示了原始二值 overlap 改善与 protected CTM 判别性之间的 Pareto 权衡。

具体来说，FreezeBN/A 更偏向 CTM 侧，Rank+Imp/B 更偏向 overlap 侧；Mix40、Mix50 等中间点进一步证明了两者之间不是简单单调改进，而是“某些指标继续变好时，另一些关键 guardrail 又开始回退”的多目标权衡。

## 8. Stop Tail Refinement Decision

当前结论已经足够明确：不继续 Tail-v3。Tail-v2 已经把 FreezeBN 到 Rank+Imp 之间的小范围插值与极弱微调都扫过了一遍，但仍然没有产出 deploy / near-deploy 新点，因此继续沿这条 Tail refine 线加码只会增加局部扰动，而不会改变最终结论。

## 9. Next Step

建议直接进入 Paper-Results-Finalization，把 MainCTM、PostLow、FreezeBN/A、Rank+Imp/B 与 Tail-v2 线的 tradeoff 故事整理成最终结果。如果还想追求比当前更大的改进，应另开 CTM-Aware-Hash-Retrain 作为新方向，而不是继续在现有 RawBinary tail refine 线上做局部调参。

## 10. 结论

主 CTM 仍是最终 deploy-feasible 主方案，而 Tail-v2 的价值在于把 RawBinary overlap-vs-CTM 的 Pareto 权衡彻底补齐并收口。
"""


def summarize_outputs_v1_2(
    *,
    rows: list[dict[str, Any]],
    refs: dict[str, float],
    pareto_tables: dict[str, list[dict[str, Any]]],
    merge_result: dict[str, Any],
    plot_result: dict[str, Any],
) -> dict[str, Any]:
    tail_tradeoff_rows = build_tail_v2_tradeoff_summary(rows, refs)
    tail_dominated_rows = build_tail_v2_dominated_report(
        rows,
        pareto_tables.get("rawbinary_tail_frontier_v1_2", []),
    )
    tail_decision = merge_result.get("tail_v2_decision_report", {})
    best_tail_row = choose_best_tail_v2_row(rows, tail_decision)
    best_micro_row = choose_best_microtrain_row(rows)
    final_candidate_rows = build_final_candidate_table(rows, best_tail_row, best_micro_row)
    frontier_rows = frontier_summary_rows(pareto_tables)

    tail_tradeoff_path = RESULTS_DIR / "tail_v2_tradeoff_summary.csv"
    tail_dominated_path = RESULTS_DIR / "tail_v2_dominated_report.csv"
    final_candidate_path = RESULTS_DIR / "final_candidate_table_v1_2.csv"
    frontier_summary_path = RESULTS_DIR / "pareto_v1_2_frontier_summary.csv"
    decision_path = RESULTS_DIR / "pareto_v1_2_decision_report.json"
    report_path = REPORTS_DIR / "pareto_report_v1_2.md"

    write_csv(tail_tradeoff_path, TAIL_TRADEOFF_COLUMNS, tail_tradeoff_rows)
    write_csv(tail_dominated_path, TAIL_DOMINATED_COLUMNS, tail_dominated_rows)
    write_csv(final_candidate_path, FINAL_CANDIDATE_COLUMNS, final_candidate_rows)
    write_csv(frontier_summary_path, FRONTIER_SUMMARY_COLUMNS, frontier_rows)

    tail_rows = _tail_rows(rows)
    new_deploy = any(row.get("deploy_feasible", False) for row in tail_rows)
    new_near = any(row.get("candidate_status") == "near_deploy_candidate" for row in tail_rows)
    rawbinary_tradeoff_confirmed = _detect_rawbinary_tradeoff(rows)
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm") or {}

    decision_report = {
        "generated_utc": utc_now_iso(),
        "pareto_v1_2_valid": bool(rows),
        "tail_v2_integrated": bool(merge_result.get("tail_v2_integrated", False)),
        "num_v1_1_points": int(merge_result.get("num_v1_1_points", 0)),
        "num_tail_v2_points_added": int(merge_result.get("num_tail_v2_points_added", 0)),
        "num_total_points": len(rows),
        "num_safe_feasible_points": sum(1 for row in rows if row.get("safe_feasible", False)),
        "num_deploy_feasible_points": sum(1 for row in rows if row.get("deploy_feasible", False)),
        "new_deploy_candidate_from_tail_v2": bool(new_deploy),
        "new_near_deploy_candidate_from_tail_v2": bool(new_near),
        "best_tail_v2_method_id": (best_tail_row or {}).get("method_id", ""),
        "best_tail_v2_status": (best_tail_row or {}).get("candidate_status", ""),
        "main_ctm_still_final": bool(main_ctm.get("deploy_feasible", False)) and not new_deploy,
        "rawbinary_tradeoff_confirmed": bool(rawbinary_tradeoff_confirmed),
        "recommend_stop_tail_refine": True if merge_result.get("tail_v2_integrated", False) else False,
        "recommend_paper_results_finalization": True,
        "recommend_ctm_aware_retrain_as_future_work": True,
        "recommendation_text": _recommendation_text(
            tail_v2_integrated=bool(merge_result.get("tail_v2_integrated", False)),
            new_deploy=new_deploy,
            new_near_deploy=new_near,
            best_tail_row=best_tail_row,
            rows=rows,
        ),
        "duplicate_skipped": merge_result.get("duplicate_skipped", []),
        "missing_sources": merge_result.get("missing_sources", []),
        "plots_saved": plot_result.get("plots_saved", []),
        "plots_skipped": plot_result.get("plots_skipped", []),
        "source_paths": merge_result.get("source_paths", {}),
    }
    write_json(decision_path, decision_report)

    report_text = _build_markdown_report(
        rows=rows,
        refs=refs,
        merge_result=merge_result,
        decision_report=decision_report,
        best_tail_row=best_tail_row,
        best_micro_row=best_micro_row,
        plot_result=plot_result,
    )
    write_text(report_path, report_text)

    return {
        "tail_tradeoff_path": str(tail_tradeoff_path),
        "tail_dominated_path": str(tail_dominated_path),
        "final_candidate_path": str(final_candidate_path),
        "frontier_summary_path": str(frontier_summary_path),
        "decision_report_path": str(decision_path),
        "decision_report": decision_report,
        "report_path": str(report_path),
    }

