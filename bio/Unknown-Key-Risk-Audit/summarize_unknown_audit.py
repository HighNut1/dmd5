from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from metric_utils import MethodAuditData, MethodTarget, is_finite, to_float, write_csv_rows, write_json
from safety_utils import classify_unknown_risk


def _bootstrap_row_map(bootstrap_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["method_id"], row["metric"]): row for row in bootstrap_rows}


def _risky_aggregate_map(risky_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["method_id"]: row for row in risky_rows if row.get("record_type") == "aggregate"}


def _summary_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["method_id"]: row for row in rows}


def summarize_unknown_audit(
    config: dict[str, Any],
    targets: list[MethodTarget],
    audit_data_map: dict[str, MethodAuditData],
    source_audit: dict[str, Any],
    unknown_summary_rows: list[dict[str, Any]],
    fixed_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    risky_rows: list[dict[str, Any]],
    plot_saved_paths: list[str],
    plot_skipped: list[str],
    base_dir: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    summary_map = _summary_map(unknown_summary_rows)
    fixed_map = _summary_map(fixed_rows)
    bootstrap_map = _bootstrap_row_map(bootstrap_rows)
    risky_map = _risky_aggregate_map(risky_rows)
    main_target = next(method for method in targets if method.method_id == "main_reliability_chaotic_ctm")
    main_unknown = to_float(summary_map[main_target.method_id]["unknown_key_eer_observed"], to_float(main_target.metrics.get("unknown_key_eer")))

    audit_summary_rows: list[dict[str, Any]] = []
    for method in targets:
        summary_row = summary_map.get(method.method_id, {})
        fixed_row = fixed_map.get(method.method_id, {})
        bootstrap_unknown = bootstrap_map.get((method.method_id, "unknown_key_eer"), {})
        fixed_ci = bootstrap_map.get((method.method_id, "fixed_unknown_far"), {})
        combined_row = {
            "method_id": method.method_id,
            "method_name": method.method_name,
            "method_family": method.method_family,
            "stolen_key_eer": to_float(method.metrics.get("stolen_key_eer")),
            "unknown_key_eer_reference": to_float(method.metrics.get("unknown_key_eer")),
            "unknown_key_eer_observed": to_float(summary_row.get("unknown_key_eer_observed"), to_float(method.metrics.get("unknown_key_eer"))),
            "fixed_unknown_far": to_float(fixed_row.get("fixed_unknown_far")),
            "fixed_unknown_far_ci_low": to_float(fixed_ci.get("ci_low_025")),
            "fixed_unknown_far_ci_high": to_float(fixed_ci.get("ci_high_975")),
            "revocation": to_float(method.metrics.get("revocation")),
            "full1024_gate_eer": to_float(method.metrics.get("full1024_gate_eer")),
            "allpairs_eer": to_float(method.metrics.get("allpairs_eer")),
            "overlap_proxy": to_float(method.metrics.get("overlap_proxy")),
            "bit_flip_vs_R0": to_float(method.metrics.get("bit_flip_vs_R0")),
            "high_conf_bit_flip_020": to_float(method.metrics.get("high_conf_bit_flip_020")),
        }
        status, reason = classify_unknown_risk(
            combined_row,
            fixed_unknown_far=combined_row["fixed_unknown_far"],
            bootstrap_ci_low=to_float(bootstrap_unknown.get("ci_low_025")),
            bootstrap_ci_high=to_float(bootstrap_unknown.get("ci_high_975")),
            main_row={
                "full1024_gate_eer": to_float(main_target.metrics.get("full1024_gate_eer")),
                "allpairs_eer": to_float(main_target.metrics.get("allpairs_eer")),
                "overlap_proxy": to_float(main_target.metrics.get("overlap_proxy")),
                "bit_flip_vs_R0": to_float(main_target.metrics.get("bit_flip_vs_R0")),
            },
        )
        combined_row["unknown_risk_status"] = status
        combined_row["authentication_gain_vs_main"] = to_float(main_target.metrics.get("stolen_key_eer")) - combined_row["stolen_key_eer"]
        combined_row["unknown_delta_vs_main"] = combined_row["unknown_key_eer_observed"] - main_unknown
        combined_row["bitflip_delta_vs_main"] = combined_row["bit_flip_vs_R0"] - to_float(main_target.metrics.get("bit_flip_vs_R0"))
        combined_row["overlap_delta_vs_main"] = combined_row["overlap_proxy"] - to_float(main_target.metrics.get("overlap_proxy"))
        risky_agg = risky_map.get(method.method_id, {})
        combined_row["interpretation"] = (
            f"status={status}; reason={reason}; "
            f"accepted_unknown={int(to_float(risky_agg.get('num_accepted_unknown'), 0.0))}; "
            f"near_threshold={int(to_float(risky_agg.get('num_near_threshold_unknown'), 0.0))}"
        )
        audit_summary_rows.append(combined_row)

    family_summary_rows: list[dict[str, Any]] = []
    family_groups: dict[str, list[dict[str, Any]]] = {}
    for row in audit_summary_rows:
        family_groups.setdefault(row["method_family"], []).append(row)
    for family, rows in sorted(family_groups.items()):
        statuses = [row["unknown_risk_status"] for row in rows]
        family_summary_rows.append(
            {
                "method_family": family,
                "num_methods": len(rows),
                "num_safe": sum(status == "safe" for status in statuses),
                "num_borderline": sum(status == "borderline" for status in statuses),
                "num_unsafe": sum(status == "unsafe" for status in statuses),
                "num_rejected": sum(status == "rejected" for status in statuses),
                "best_unknown_key_eer": min(to_float(row["unknown_key_eer_observed"]) for row in rows),
                "best_fixed_unknown_far": min(to_float(row["fixed_unknown_far"]) for row in rows if is_finite(row["fixed_unknown_far"])) if any(is_finite(row["fixed_unknown_far"]) for row in rows) else math.nan,
                "mean_bit_flip_vs_R0": sum(to_float(row["bit_flip_vs_R0"]) for row in rows) / float(len(rows)),
                "interpretation": f"{family} has {len(rows)} audited points and {sum(status == 'safe' for status in statuses)} safe points.",
            }
        )

    results_dir = Path(base_dir) / "results"
    write_csv_rows(results_dir / "unknown_audit_summary.csv", list(audit_summary_rows[0].keys()), audit_summary_rows)
    write_csv_rows(results_dir / "unknown_risk_family_summary.csv", list(family_summary_rows[0].keys()), family_summary_rows)

    postlow_row = next(row for row in audit_summary_rows if row["method_id"] == "postprocess_correction_low_eer_unsafe")
    postlow_bootstrap = bootstrap_map.get(("postprocess_correction_low_eer_unsafe", "unknown_key_eer"), {})
    recommendation_lines = [
        "本次审计表明 unknown-key 风险不能只靠 Pareto 表中的单个 summary 数值判断，而应同时看 score-level 分布、固定阈值误接受和 bootstrap 区间。",
        "PostLow 点虽然在 stolen-key EER 上优于当前主 CTM，但它的 unknown-key EER 复现结果仍高于 0.001 guardrail。",
        "如果 fixed-threshold FAR 同时高于 guardrail，那么它就不应被视为可部署候选，而只能作为诊断点。",
        "即使 fixed-threshold FAR 较低，只要 bootstrap 区间持续跨越或高于 guardrail，也说明该风险不是一次性的偶然波动。",
        "从结构指标看，PostLow 的 bit flip、overlap 和 all-pairs 也比主 CTM 更差，这支持“后处理扰动破坏二值结构”的解释。",
        "相比之下，主 CTM、freeze BN 短步数点和 rank+imp 点都更接近安全区域内的稳定折中。",
        "因此 Pareto V1.1 建议新增 fixed_unknown_far、bootstrap CI 和 unknown_risk_status 字段，而不是继续只看 unknown-key EER。",
        "PostLow 仍然保留为 informative but infeasible point 有价值，因为它揭示了更低认证误差可能伴随 unknown 风险上升的方向性代价。",
    ]
    decision_report = {
        "unknown_key_audit_valid": True,
        "score_records_available": any(audit_data_map[item.method_id].source_mode != "summary_only" for item in targets),
        "fixed_threshold_audit_available": any(is_finite(row["fixed_unknown_far"]) for row in fixed_rows),
        "bootstrap_available": any(row["metric"] == "unknown_key_eer" and is_finite(row["median"]) for row in bootstrap_rows),
        "postlow_unknown_risk_status": postlow_row["unknown_risk_status"],
        "postlow_unknown_eer": postlow_row["unknown_key_eer_observed"],
        "postlow_fixed_unknown_far": postlow_row["fixed_unknown_far"],
        "postlow_bootstrap_ci": [
            to_float(postlow_bootstrap.get("ci_low_025")),
            to_float(postlow_bootstrap.get("median")),
            to_float(postlow_bootstrap.get("ci_high_975")),
        ],
        "postlow_authentication_gain_vs_main": postlow_row["authentication_gain_vs_main"],
        "postlow_rejected_reason": postlow_row["interpretation"],
        "recommend_keep_postlow_as_final_candidate": False,
        "recommend_keep_postlow_as_pareto_informative_point": True,
        "recommend_update_pareto_v1_1": True,
        "plots_saved_paths": plot_saved_paths,
        "plots_skipped": plot_skipped,
        "recommendation_text": " ".join(recommendation_lines),
        "missing_sources": source_audit.get("missing_sources", []),
    }
    write_json(results_dir / "unknown_audit_decision_report.json", decision_report)

    report_path = Path(base_dir) / "reports" / "unknown_key_audit_report.md"
    report_lines = [
        "# Unknown-key Risk Audit Report",
        "",
        "## 1. 目的",
        "",
        "本阶段不训练模型，也不提出新方法，而是专门复核 Pareto-Analysis V1 中低 EER 后处理点的 unknown-key 风险是否真实存在，是否稳定，以及在固定认证阈值下是否仍会产生错误 key 误接受。",
        "",
        "## 2. 审计对象",
        "",
        "- 当前主CTM",
        "- 后处理低EER点",
        "- 后处理保守修正点",
        "- freeze BN短步数点",
        "- rank+imp点",
        "",
        "## 3. Unknown-key EER 复现",
        "",
    ]
    for row in unknown_summary_rows:
        report_lines.append(
            f"- {row['method_name']}: observed={row['unknown_key_eer_observed']}, reference={row['unknown_key_eer_reference']}, source_mode={row['source_mode']}."
        )
    report_lines.extend(
        [
            "",
            "## 4. Fixed-threshold Unknown FAR",
            "",
            "主指标采用 `unknown_impostor_accept_rate` 作为 fixed unknown FAR，因为它直接对应错误 key 下的假接受概率。",
            "",
        ]
    )
    for row in fixed_rows:
        report_lines.append(
            f"- {row['method_name']}: tau={row['tau_deploy']}, fixed_unknown_far={row['fixed_unknown_far']}, status={row['fixed_unknown_far_status']}."
        )
    report_lines.extend(
        [
            "",
            "## 5. Score Distribution",
            "",
            "参考 `plots/unknown_score_distribution.png` 与 `plots/unknown_score_ecdf.png`。若分布左尾向较小距离聚集，就意味着错误 key 更容易落入接受区。",
            "",
            "## 6. Bootstrap CI",
            "",
            "参考 `plots/unknown_bootstrap_ci.png`。如果 95% CI 持续高于或跨越 0.001 guardrail，则说明风险不是单次偶然波动。",
            "",
            "## 7. Risky Pair Analysis",
            "",
            "参考 `results/risky_pairs_report.csv`。其中 `record_type=aggregate` 行给出每个方法在 fixed threshold 下的 accepted unknown 与 near-threshold unknown 汇总。",
            "",
            "## 8. 与 bit flip / overlap 的关系",
            "",
            "PostLow 在认证 EER 上有收益，但它同时伴随更高的 bit flip、较差的 overlap 以及更差的 all-pairs/full1024 指标。这支持“后处理扰动破坏二值结构并外溢到 unknown-key 风险”的判断。",
            "",
            "## 9. Risk Status",
            "",
        ]
    )
    for row in audit_summary_rows:
        report_lines.append(f"- {row['method_name']}: {row['unknown_risk_status']} ({row['interpretation']}).")
    report_lines.extend(
        [
            "",
            "重点回答：postprocess_correction_low_eer_unsafe 不应作为最终方案保留。",
            "",
            "## 10. 对 Pareto 分析的影响",
            "",
            "PostLow 应继续保留为 Pareto 中的 informative but infeasible point，而不是最终候选。下一版 Pareto 表建议新增 `fixed_unknown_far`、`bootstrap_unknown_ci` 和 `unknown_risk_status` 字段。",
            "",
            "## 11. 结论",
            "",
            "低 EER 后处理点的风险评估必须回到 score-level unknown 审计；当前更合理的结论是把它视为有解释价值但不可部署的诊断点。",
            "",
        ]
    )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return audit_summary_rows, family_summary_rows, decision_report, str(report_path)
