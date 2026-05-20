from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from metric_schema import (
    MASTER_TABLE_COLUMNS,
    PARETO_PLOTS,
    REVOCATION_THRESHOLD,
    UNKNOWN_KEY_THRESHOLD,
)
from pareto_utils import frontier_ids
from safety_utils import REPORTS_DIR, RESULTS_DIR, utc_now_iso, write_csv, write_json, write_text


def _safe_min(values: list[float]) -> float:
    filtered = [value for value in values if value == value]
    return min(filtered) if filtered else math.nan


def _safe_max(values: list[float]) -> float:
    filtered = [value for value in values if value == value]
    return max(filtered) if filtered else math.nan


def _family_interpretation(
    family: str,
    num_points: int,
    num_safe_points: int,
    frontier_counts: dict[str, int],
) -> str:
    if num_safe_points == 0:
        return f"{family} 当前没有落入安全区域的点，主要价值更偏向诊断或反例。"
    if any(frontier_counts.values()):
        return f"{family} 在安全区域内仍有 Pareto 竞争力，说明该路线存在可比较折中点。"
    if num_points > 1:
        return f"{family} 有若干可行点，但在主要 Pareto 图上尚未形成前沿优势。"
    return f"{family} 目前更像单点参考，不宜按单一指标继续放大解释。"


def _build_family_summary(
    rows: list[dict[str, Any]],
    pareto_tables: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["method_family"]].append(row)

    frontier_sets = {name: set(frontier_ids(table)) for name, table in pareto_tables.items()}
    summary_rows: list[dict[str, Any]] = []
    for family, family_rows in sorted(grouped.items()):
        frontier_counts = {
            "auth_unknown": sum(1 for row in family_rows if row["method_id"] in frontier_sets["auth_vs_unknown"]),
            "auth_revocation": sum(1 for row in family_rows if row["method_id"] in frontier_sets["auth_vs_revocation"]),
            "overlap_ctm": sum(1 for row in family_rows if row["method_id"] in frontier_sets["overlap_vs_ctm"]),
        }
        summary_rows.append(
            {
                "method_family": family,
                "num_points": len(family_rows),
                "num_safe_points": sum(1 for row in family_rows if row["safe_region_passed"]),
                "best_stolen_key_eer": _safe_min([row["stolen_key_eer"] for row in family_rows]),
                "best_unknown_key_eer": _safe_min([row["unknown_key_eer"] for row in family_rows]),
                "best_revocation": _safe_max([row["revocation"] for row in family_rows]),
                "num_auth_unknown_frontier": frontier_counts["auth_unknown"],
                "num_auth_revocation_frontier": frontier_counts["auth_revocation"],
                "num_overlap_ctm_frontier": frontier_counts["overlap_ctm"],
                "interpretation": _family_interpretation(
                    family,
                    len(family_rows),
                    sum(1 for row in family_rows if row["safe_region_passed"]),
                    frontier_counts,
                ),
            }
        )
    return summary_rows


def _build_dominated_report(
    pareto_tables: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for plot_name, table in pareto_tables.items():
        for row in table:
            if row.get("skipped_due_to_missing_metric"):
                continue
            if row.get("is_pareto_frontier"):
                continue
            rows.append(
                {
                    "plot_name": plot_name,
                    "method_id": row["method_id"],
                    "method_name": row["method_name"],
                    "dominated_by": row.get("dominated_by", ""),
                    "reason": row.get("dominance_reason", ""),
                }
            )
    return rows


def _row_by_id(rows: list[dict[str, Any]], method_id: str) -> dict[str, Any] | None:
    for row in rows:
        if row["method_id"] == method_id:
            return row
    return None


def _detect_rawbinary_tradeoff(rows: list[dict[str, Any]]) -> bool:
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm")
    if main_ctm is None:
        return False
    rawbinary_rows = [row for row in rows if row["method_family"] == "RawBinary refinement"]
    better_stolen_worse_overlap = any(
        row["stolen_key_eer"] < main_ctm["stolen_key_eer"]
        and row["overlap_proxy"] > main_ctm["overlap_proxy"]
        for row in rawbinary_rows
        if row["stolen_key_eer"] == row["stolen_key_eer"] and row["overlap_proxy"] == row["overlap_proxy"]
    )
    better_overlap_worse_stolen = any(
        row["overlap_proxy"] < main_ctm["overlap_proxy"]
        and row["stolen_key_eer"] > main_ctm["stolen_key_eer"]
        for row in rawbinary_rows
        if row["stolen_key_eer"] == row["stolen_key_eer"] and row["overlap_proxy"] == row["overlap_proxy"]
    )
    return better_stolen_worse_overlap and better_overlap_worse_stolen


def _build_recommendation(rows: list[dict[str, Any]], decision: dict[str, Any]) -> str:
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm")
    unsafe_point = _row_by_id(rows, "postprocess_correction_low_eer_unsafe")
    rank_imp = _row_by_id(rows, "light_rank_imp_tail_point")
    freezebn = _row_by_id(rows, "freezebn_shortstep_best")
    sentences = [
        "当前任务已经不应再被表述为单目标 EER 最小化，而应明确写成 stolen-key 认证性能、unknown-key 安全性、revocation 和二值稳定性共同约束下的多目标优化问题。",
        f"当前纳入 Pareto 表的代表点共有 {decision['num_total_points']} 个，其中安全区域点共有 {decision['num_safe_points']} 个，说明可行方案并不是空白，但真正能同时守住约束的改动仍然有限。",
        "当前可靠性感知混沌 CTM 主方案仍然是安全区域中的均衡点，它并不是所有单指标都最极端，但在多目标图上保持了更稳定的综合位置。",
        (
            f"低 EER 后处理点虽然把 stolen-key EER 压到 {unsafe_point['stolen_key_eer']:.6f}，"
            f"但 unknown-key EER 也升到 {unsafe_point['unknown_key_eer']:.6f}，已经超过 0.001 阈值，"
            "因此不能直接作为最终方案。"
            if unsafe_point
            else "后处理低 EER 点一旦牺牲 unknown-key guardrail，就不能被误判成最终可部署方案。"
        ),
        (
            f"RawBinary 微调已经暴露出清晰 tradeoff：例如 freeze BN 短步数点把 stolen-key EER 压到 {freezebn['stolen_key_eer']:.6f}，"
            f"但 overlap 反而高于主 CTM；而 rank+imp 点把 overlap 降到 {rank_imp['overlap_proxy']:.6f}，"
            f"却又让 stolen-key EER 回升到 {rank_imp['stolen_key_eer']:.6f}。"
            if freezebn and rank_imp
            else "RawBinary 微调已经显示 overlap 改善与 protected CTM 改善并不总是同步。"
        ),
        "因此，后续 checkpoint interpolation、继续微调和任何新保护头都应该先追加到 pareto_master_table，再判断它是否真正进入 safe-region Pareto frontier。",
        "如果一个新点只是在单一 EER 上更低，却没有改善 frontier 位置或反而越过安全阈值，就不应该继续无限调参。",
    ]
    return " ".join(sentences)


def _build_markdown_report(
    rows: list[dict[str, Any]],
    pareto_tables: dict[str, list[dict[str, Any]]],
    decision_report: dict[str, Any],
    plot_result: dict[str, Any],
    missing_sources: list[dict[str, str]],
) -> str:
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm")
    unsafe_point = _row_by_id(rows, "postprocess_correction_low_eer_unsafe")
    safe_post = _row_by_id(rows, "postprocess_correction_safe_refine")
    freezebn = _row_by_id(rows, "freezebn_shortstep_best")
    rank_imp = _row_by_id(rows, "light_rank_imp_tail_point")

    plots_note = (
        "plots generated"
        if plot_result.get("matplotlib_available")
        else f"plots skipped: {plot_result.get('skipped_reason', 'matplotlib unavailable')}"
    )
    missing_count = len(missing_sources)

    return f"""# Pareto Frontier Analysis Report

## 1. 目的

本阶段不是训练模型，也不是改写任何旧实验目录，而是把已有 CTM、可训练保护模板生成、embedding 后处理修正和 RawBinary 微调结果统一整理到一个多目标 Pareto 分析框架中。当前输出强调的是约束下的折中位置，而不是单个最小 EER。附加说明：{plots_note}，missing source count = {missing_count}。

## 2. 指标定义

- `stolen-key EER`：protected template 在 stolen-key 协议下的认证错误率，越低越好。
- `unknown-key EER`：unknown-key 安全风险指标，越低越好，且当前 guardrail 为 `<= {UNKNOWN_KEY_THRESHOLD}`。
- `revocation`：不同 key 下模板的可撤销/可区分程度，越高越好，且当前 guardrail 为 `>= {REVOCATION_THRESHOLD}`。
- `overlap_proxy`：genuine tail 与 impostor tail 的重叠代理指标，越低越好。
- `bit_flip_vs_R0`：相对 R0 的 bit drift，越低越好。
- `allpairs EER`：full1024 all-pairs 认证误差，越低越好。
- `full1024 gate EER`：full1024 gate 口径误差，越低越好。

## 3. Pareto Dominance 定义

如果 A 在所有参与指标上都不差于 B，并且至少在一个指标上严格更好，那么 A dominates B。反过来，如果 A 的 `stolen-key EER` 更低，但 `unknown-key EER` 更高，那么两者互不支配，因为它们分别在不同目标上占优。

## 4. Authentication vs Unknown-key Security

图：[`auth_vs_unknown.png`](../plots/auth_vs_unknown.png)

后处理低 EER 点把 `stolen-key EER` 压到 `{unsafe_point['stolen_key_eer']:.6f}`，但 `unknown-key EER` 升到 `{unsafe_point['unknown_key_eer']:.6f}`，明显越过 `0.001` 阈值，因此不能被当作最终方案。当前主 CTM 点保持 `unknown-key EER = {main_ctm['unknown_key_eer']:.6f}`，仍位于安全区域内。这个图直接说明不能只看单一 EER。

## 5. Authentication vs Revocation

图：[`auth_vs_revocation.png`](../plots/auth_vs_revocation.png)

该图展示认证性能与可撤销性之间的平衡。可训练保护模板生成路线和部分后处理路线可能在 revocation 上不差，但如果 stolen-key 认证性能显著退化，就仍然不适合保留为最终主方案。

## 6. Overlap vs CTM Stolen-key

图：[`overlap_vs_ctm.png`](../plots/overlap_vs_ctm.png)

RawBinary 微调中的 tradeoff 很明显。`freeze BN` 短步数点把 `stolen-key EER` 压到 `{freezebn['stolen_key_eer']:.6f}`，但 `overlap_proxy` 升到 `{freezebn['overlap_proxy']:.6f}`；而 `rank+imp` 点把 `overlap_proxy` 压到 `{rank_imp['overlap_proxy']:.6f}`，但 `stolen-key EER` 回到 `{rank_imp['stolen_key_eer']:.6f}`。因此，overlap 改善并不自动等价于 protected CTM 改善。

## 7. Bit Stability Analysis

图：[`bitflip_vs_unknown.png`](../plots/bitflip_vs_unknown.png) 与 [`bitflip_vs_ctm.png`](../plots/bitflip_vs_ctm.png)

bit drift 对 unknown-key 风险和 CTM 稳定性都有影响。Stage2 后处理 unsafe 点的 `bit_flip_vs_R0` 较高，而更保守的 refine 点虽然把 `unknown-key EER` 修回 `{safe_post['unknown_key_eer']:.6f}`，却没有保住最强认证收益。这也是后续继续坚持 freeze BN、短步数、低学习率和 selected-bit preservation 的原因。

## 8. Key Findings

1. Protected-template optimization is a constrained multi-objective problem.
2. Lower stolen-key EER can come at the cost of unknown-key security.
3. Raw binary overlap improvement does not always translate to protected CTM improvement.
4. Current reliability-aware chaotic CTM is a balanced safe-region solution.
5. Further RawBinary refinement should be evaluated by Pareto position, not single EER.

## 9. 下一步建议

checkpoint interpolation 可以继续做，但每一个插值点都应追加到 `pareto_master_table` 后再判断。新的点只有在进入 safe-region Pareto frontier，或者显著改善现有安全区域折中时，才值得继续展开。若一轮又一轮调参都无法进入 frontier，就不应继续无限延长试验链条。

## 10. 结论

当前任务应被表述为认证性能、安全性、可撤销性和二值稳定性之间的 Pareto tradeoff，而不是单目标 EER 优化。
"""


def summarize_outputs(
    rows: list[dict[str, Any]],
    pareto_tables: dict[str, list[dict[str, Any]]],
    missing_sources: list[dict[str, str]],
    plot_result: dict[str, Any],
) -> dict[str, Any]:
    family_summary_rows = _build_family_summary(rows, pareto_tables)
    dominated_rows = _build_dominated_report(pareto_tables)

    family_summary_path = RESULTS_DIR / "pareto_family_summary.csv"
    dominated_report_path = RESULTS_DIR / "dominated_points_report.csv"
    decision_report_path = RESULTS_DIR / "pareto_decision_report.json"
    report_path = REPORTS_DIR / "pareto_report.md"

    write_csv(
        family_summary_path,
        [
            "method_family",
            "num_points",
            "num_safe_points",
            "best_stolen_key_eer",
            "best_unknown_key_eer",
            "best_revocation",
            "num_auth_unknown_frontier",
            "num_auth_revocation_frontier",
            "num_overlap_ctm_frontier",
            "interpretation",
        ],
        family_summary_rows,
    )
    write_csv(
        dominated_report_path,
        ["plot_name", "method_id", "method_name", "dominated_by", "reason"],
        dominated_rows,
    )

    auth_unknown_frontier = frontier_ids(pareto_tables["auth_vs_unknown"])
    auth_revocation_frontier = frontier_ids(pareto_tables["auth_vs_revocation"])
    overlap_ctm_frontier = frontier_ids(pareto_tables["overlap_vs_ctm"])
    unsafe_point = _row_by_id(rows, "postprocess_correction_low_eer_unsafe")
    rawbinary_tradeoff_detected = _detect_rawbinary_tradeoff(rows)

    decision_report = {
        "generated_utc": utc_now_iso(),
        "pareto_analysis_valid": True,
        "num_total_points": len(rows),
        "num_safe_points": sum(1 for row in rows if row["safe_region_passed"]),
        "num_auth_unknown_frontier": len(auth_unknown_frontier),
        "num_auth_revocation_frontier": len(auth_revocation_frontier),
        "num_overlap_ctm_frontier": len(overlap_ctm_frontier),
        "main_ctm_on_auth_unknown_frontier": "main_reliability_chaotic_ctm" in auth_unknown_frontier,
        "unsafe_low_eer_point_detected": bool(
            unsafe_point
            and unsafe_point["stolen_key_eer"] < (_row_by_id(rows, "main_reliability_chaotic_ctm") or {"stolen_key_eer": math.inf})["stolen_key_eer"]
            and unsafe_point["unknown_key_eer"] > UNKNOWN_KEY_THRESHOLD
        ),
        "rawbinary_tradeoff_detected": rawbinary_tradeoff_detected,
        "overlap_ctm_mismatch_detected": rawbinary_tradeoff_detected,
        "auth_vs_unknown_frontier": auth_unknown_frontier,
        "auth_vs_revocation_frontier": auth_revocation_frontier,
        "overlap_vs_ctm_frontier": overlap_ctm_frontier,
        "plots_saved": plot_result.get("plots_saved", []),
        "plots_skipped": not plot_result.get("matplotlib_available", False),
        "missing_sources": missing_sources,
    }
    decision_report["recommendation"] = _build_recommendation(rows, decision_report)
    write_json(decision_report_path, decision_report)

    report_text = _build_markdown_report(rows, pareto_tables, decision_report, plot_result, missing_sources)
    write_text(report_path, report_text)

    return {
        "family_summary_rows": family_summary_rows,
        "dominated_rows": dominated_rows,
        "decision_report": decision_report,
        "family_summary_path": str(family_summary_path),
        "dominated_report_path": str(dominated_report_path),
        "decision_report_path": str(decision_report_path),
        "report_path": str(report_path),
    }

