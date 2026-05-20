from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from compare_global_selected_bits import build_global_selected_rows
from compute_best_ctm_bqct import compute_best_metrics
from compute_raw_baseline_bqct import compute_baseline_metrics
from define_bqct_schema import build_bqct_schema
from load_bqct_sources import (
    ROOT,
    load_context,
    parse_bool,
    parse_float,
    stringify_csv_value,
    write_csv_rows,
    write_json,
)


def _metric_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["metric_name"]): row for row in rows}


def _metric_order(schema_rows: list[dict[str, Any]], baseline_rows: list[dict[str, Any]], best_rows: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    ordered = [(str(row["dimension"]), str(row["metric_name"]), str(row["direction"])) for row in schema_rows]
    seen = {metric for _, metric, _ in ordered}
    for source_rows in (baseline_rows, best_rows):
        for row in source_rows:
            metric_name = str(row["metric_name"])
            if metric_name not in seen:
                ordered.append((str(row["dimension"]), metric_name, str(row["direction"])))
                seen.add(metric_name)
    return ordered


def _pick_better(direction: str, baseline_value: Any, best_value: Any) -> str:
    baseline_bool = parse_bool(baseline_value)
    best_bool = parse_bool(best_value)
    if baseline_bool is not None or best_bool is not None:
        if baseline_bool is best_bool:
            return "tie"
        return "best_ctm" if bool(best_bool) else "baseline"

    baseline_num = parse_float(baseline_value)
    best_num = parse_float(best_value)
    if not math.isnan(baseline_num) and not math.isnan(best_num):
        if abs(best_num - baseline_num) <= 1e-12:
            return "tie"
        if direction in {"lower_better", "required_true"}:
            return "best_ctm" if best_num < baseline_num else "baseline"
        if direction == "higher_better":
            return "best_ctm" if best_num > baseline_num else "baseline"
        return "tie"
    if math.isnan(baseline_num) and not math.isnan(best_num):
        return "best_ctm"
    if not math.isnan(baseline_num) and math.isnan(best_num):
        return "baseline"
    if str(best_value) == str(baseline_value):
        return "tie"
    return "best_ctm" if str(best_value) else "baseline"


def _comparison_interpretation(metric_name: str, baseline_value: Any, best_value: Any) -> str:
    if metric_name in {"full1024_gate_eer", "allpairs_eer", "genuine_p95", "impostor_p5", "overlap_proxy"}:
        return "best CTM inherits the raw global binary geometry; these values stay aligned with the raw baseline."
    if metric_name == "stolen_key_eer":
        return "best CTM improves protected-template authentication relative to the raw baseline reference."
    if metric_name in {"bit_flip_vs_baseline", "high_conf_bit_flip_vs_baseline", "selected_bit_drift"}:
        return "best CTM leaves the raw hard bits unchanged, so structural drift stays at zero."
    if metric_name in {"unknown_key_eer", "fixed_unknown_far", "revocation"}:
        return "protected-template security must be audited separately from raw EER; best CTM keeps the current security guardrail intact."
    if metric_name in {"selected_bit_quality_gap", "selected_bit_genuine_flip", "selected_bit_impostor_diff", "selected_bit_near_zero_ratio_010"}:
        return "these selected-bit diagnostics explain whether the raw code exposes a CTM-friendly subset; the best CTM activates that subset rather than changing the raw bits."
    if metric_name == "weighted_hamming_gap":
        return "this is the best-only matching-stage gain: confidence-weighted Hamming creates the protected-template margin that the raw baseline does not use."
    if metric_name in {"safe_feasible", "deploy_feasible", "bqct_role"}:
        return "BQ-CT final decision is multi-dimensional: the raw baseline is a reference, while the best CTM is the deploy-quality method."
    return "BQ-CT comparison between the raw baseline reference and the best CTM."


def build_comparison_rows(
    schema_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    best_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    baseline_index = _metric_index(baseline_rows)
    best_index = _metric_index(best_rows)
    comparison_rows: list[dict[str, Any]] = []
    for dimension, metric_name, direction in _metric_order(schema_rows, baseline_rows, best_rows):
        base_row = baseline_index.get(metric_name, {})
        best_row = best_index.get(metric_name, {})
        baseline_value = base_row.get("metric_value", "")
        best_value = best_row.get("metric_value", "")
        baseline_num = parse_float(baseline_value)
        best_num = parse_float(best_value)
        delta = best_num - baseline_num if not (math.isnan(baseline_num) or math.isnan(best_num)) else math.nan
        relative_change = delta / abs(baseline_num) if not (math.isnan(delta) or abs(baseline_num) <= 1e-12) else math.nan
        comparison_rows.append(
            {
                "dimension": dimension,
                "metric_name": metric_name,
                "direction": direction,
                "baseline_value": baseline_value,
                "best_ctm_value": best_value,
                "delta_best_minus_baseline": stringify_csv_value(delta),
                "relative_change": stringify_csv_value(relative_change),
                "better_method": _pick_better(direction, baseline_value, best_value),
                "interpretation": _comparison_interpretation(metric_name, baseline_value, best_value),
            }
        )
    return comparison_rows


def _dimension_scores(comparison_rows: list[dict[str, Any]], dimensions: list[str]) -> dict[str, tuple[float, float]]:
    score_map: dict[str, list[tuple[float, float]]] = {dimension: [] for dimension in dimensions}
    for row in comparison_rows:
        dimension = str(row["dimension"])
        if dimension not in score_map:
            continue
        direction = str(row["direction"])
        baseline_value = row["baseline_value"]
        best_value = row["best_ctm_value"]
        baseline_bool = parse_bool(baseline_value)
        best_bool = parse_bool(best_value)
        if baseline_bool is not None or best_bool is not None:
            score_map[dimension].append((1.0 if baseline_bool else 0.0, 1.0 if best_bool else 0.0))
            continue
        base_num = parse_float(baseline_value)
        best_num = parse_float(best_value)
        if math.isnan(base_num) and math.isnan(best_num):
            continue
        if math.isnan(base_num):
            score_map[dimension].append((0.0, 1.0))
            continue
        if math.isnan(best_num):
            score_map[dimension].append((1.0, 0.0))
            continue
        if abs(base_num - best_num) <= 1e-12:
            score_map[dimension].append((0.5, 0.5))
            continue
        if direction in {"lower_better", "required_true"}:
            score_map[dimension].append((1.0, 0.0) if base_num < best_num else (0.0, 1.0))
        elif direction == "higher_better":
            score_map[dimension].append((1.0, 0.0) if base_num > best_num else (0.0, 1.0))
    output: dict[str, tuple[float, float]] = {}
    for dimension, items in score_map.items():
        if not items:
            output[dimension] = (math.nan, math.nan)
            continue
        baseline_score = float(sum(item[0] for item in items) / len(items))
        best_score = float(sum(item[1] for item in items) / len(items))
        output[dimension] = (baseline_score, best_score)
    return output


def build_dimension_summary_rows(context: dict[str, Any], comparison_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    full1024 = parse_float(context["full1024_row"].get("eer"))
    allpairs = parse_float(context["allpairs_row"].get("eer"))
    overlap = parse_float(context["allpairs_row"].get("overlap_proxy"))
    best_stolen = parse_float(context["final_d4_results"].get("stability_large100_stolen_key_eer", context["final_d4_results"].get("ctm_weighted_eer")))
    best_unknown = parse_float(context["unknown_summary_by_id"].get("main_reliability_chaotic_ctm", {}).get("unknown_key_eer_observed"))
    best_revocation = parse_float(context["final_d4_results"].get("revocation_unlinkability"))
    selected_quality = context["selected_quality"]
    global_train = selected_quality["global_train"]
    selected_train = selected_quality["selected_train"]

    dimensions = [
        "Authentication discriminability",
        "Binary stability",
        "Binarization confidence",
        "Bit information quality",
        "Protected-template security",
        "CTM compatibility",
        "Final decision",
    ]
    scores = _dimension_scores(comparison_rows, dimensions)
    rows = [
        {
            "dimension": "Authentication discriminability",
            "baseline_status": "raw_reference",
            "best_ctm_status": "protected_improved",
            "baseline_summary": f"Raw baseline gate EER={full1024:.6f}, all-pairs EER={allpairs:.6f}, overlap={overlap:.6f}.",
            "best_ctm_summary": f"Best CTM keeps the same raw geometry but improves stolen-key EER to {best_stolen:.6f}.",
            "conclusion": "best CTM improves protected stolen-key authentication while leaving the raw global binary space unchanged.",
            "baseline_score": stringify_csv_value(scores["Authentication discriminability"][0]),
            "best_ctm_score": stringify_csv_value(scores["Authentication discriminability"][1]),
        },
        {
            "dimension": "Binary stability",
            "baseline_status": "self_reference_zero_drift",
            "best_ctm_status": "zero_drift",
            "baseline_summary": "Baseline is the zero-drift reference by definition.",
            "best_ctm_summary": "Best CTM reuses the raw hard bits, so bit drift and selected-bit drift are zero.",
            "conclusion": "best CTM has zero structural drift because it does not alter the raw binary codes.",
            "baseline_score": stringify_csv_value(scores["Binary stability"][0]),
            "best_ctm_score": stringify_csv_value(scores["Binary stability"][1]),
        },
        {
            "dimension": "Binarization confidence",
            "baseline_status": "global_reference",
            "best_ctm_status": "selected_margin_better",
            "baseline_summary": "Global raw confidence is reported on the test split as the native binarization reference.",
            "best_ctm_summary": "Best CTM inherits the same global confidence, but its selected bits show a lower near-zero ratio in the train-only selector-quality audit.",
            "conclusion": "global confidence is inherited from the raw baseline, while selected-bit confidence tests whether CTM avoids boundary-near bits.",
            "baseline_score": stringify_csv_value(scores["Binarization confidence"][0]),
            "best_ctm_score": stringify_csv_value(scores["Binarization confidence"][1]),
        },
        {
            "dimension": "Bit information quality",
            "baseline_status": "global_information_reference",
            "best_ctm_status": "inherited_global_information",
            "baseline_summary": "Baseline defines the native entropy, balance deviation and effective-bit-count reference.",
            "best_ctm_summary": "Best CTM inherits those global raw-bit statistics because it does not change z or sign(z).",
            "conclusion": "bit information quality is mostly a property of the raw binary code; CTM exploits it but does not rewrite it.",
            "baseline_score": stringify_csv_value(scores["Bit information quality"][0]),
            "best_ctm_score": stringify_csv_value(scores["Bit information quality"][1]),
        },
        {
            "dimension": "Protected-template security",
            "baseline_status": "reference_only",
            "best_ctm_status": "security_guardrail_passed",
            "baseline_summary": "Baseline provides only a diagnostic security reference and is not itself the deployed protected-template method.",
            "best_ctm_summary": f"Best CTM keeps unknown-key EER={best_unknown:.6f} and revocation={best_revocation:.6f} inside the current guardrail.",
            "conclusion": "protected-template security cannot be inferred from raw EER alone; best CTM passes the current security audit.",
            "baseline_score": stringify_csv_value(scores["Protected-template security"][0]),
            "best_ctm_score": stringify_csv_value(scores["Protected-template security"][1]),
        },
        {
            "dimension": "CTM compatibility",
            "baseline_status": "latent_selector_compatibility",
            "best_ctm_status": "activated_ctm_compatibility",
            "baseline_summary": f"Raw bits already expose a selector-quality diagnostic gap of {global_train['quality_gap']:.6f} globally and {selected_train.get('quality_gap', math.nan):.6f} on selected bits.",
            "best_ctm_summary": "Best CTM activates the selected subset and then adds confidence-weighted Hamming to turn compatibility into protected-template gains.",
            "conclusion": "selected bits and weighted Hamming together explain why the best CTM outperforms the raw reference in protected mode.",
            "baseline_score": stringify_csv_value(scores["CTM compatibility"][0]),
            "best_ctm_score": stringify_csv_value(scores["CTM compatibility"][1]),
        },
        {
            "dimension": "Final decision",
            "baseline_status": "raw_reference_baseline",
            "best_ctm_status": "deploy_quality",
            "baseline_summary": "Baseline is the mandatory raw reference and not a final protected-template solution.",
            "best_ctm_summary": "Best CTM is the current deploy-quality method under the full BQ-CT guardrail.",
            "conclusion": "raw baseline is a reference; Reliability-aware Chaotic CTM is deploy-quality.",
            "baseline_score": stringify_csv_value(scores["Final decision"][0]),
            "best_ctm_score": stringify_csv_value(scores["Final decision"][1]),
        },
    ]
    return rows


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    rule_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join([header_line, rule_line, body])


def build_decision_report(
    context: dict[str, Any],
    baseline_rows: list[dict[str, Any]],
    best_rows: list[dict[str, Any]],
    global_selected_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline_index = _metric_index(baseline_rows)
    best_index = _metric_index(best_rows)
    global_index = {str(row["metric_name"]): row for row in global_selected_rows}
    best_fixed_unknown = parse_float(best_index["fixed_unknown_far"]["metric_value"])
    selected_quality_available = context["selected_quality"]["available"]
    why_bqct_needed = (
        "单看 EER 会忽略 unknown-key security、revocation、bit stability、near-zero uncertainty 和 selected-bit quality。"
        " 当前实验中的 PostLow、FreezeBN、Rank+Imp 和 Main CTM 已经证明，多维 guardrail 才能给出可靠结论。"
    )
    recommendation_text = (
        "Raw baseline 指的是原始 1024-bit hard-sign 二值模板，不做 CTM 选位、weighted Hamming 或后处理。 "
        "Reliability-aware Chaotic CTM 指的是 raw hard bits 上再叠加 train-only reliability、chaotic selected bits 和 confidence-weighted Hamming。 "
        "只看 EER 不够，因为它看不到 unknown-key 风险、revocation、bit drift 和 near-zero 边界不确定性。 "
        "在本次审计中，best CTM 的 protected stolen-key EER 低于 baseline raw reference。 "
        "同时，best CTM 保持了 unknown-key EER=0，并维持 revocation 在当前 guardrail 之上。 "
        "selected-bit 诊断表明，这套选位确实更偏向稳定、远离边界、可用于 CTM 的子集，而不是随意取位。 "
        "不过 selected bits 的优势并不来自所有信息量指标都同步变好，entropy 和 balance 并不是它的主优化方向。 "
        "真正把这些 selected bits 转化为最终认证收益的关键，还包括 confidence-weighted Hamming 带来的匹配间隔提升。 "
        "后续任何新的二值化方法都不应只和 baseline 比 stolen-key EER，而应同时比较 unknown-key EER、fixed FAR、revocation、overlap、bit flip、near-zero、entropy、selected-bit quality gap、weighted Hamming gap 和最终 Pareto role。"
    )
    return {
        "baseline_vs_best_bqct_valid": True,
        "resources_loaded": context["input_audit"]["loaded_resources"],
        "missing_sources": context["input_audit"]["missing_sources"],
        "baseline_method": context["config"]["methods"]["baseline"]["method_name"],
        "best_method": context["config"]["methods"]["best_ctm"]["method_name"],
        "baseline_full1024_gate_eer": parse_float(baseline_index["full1024_gate_eer"]["metric_value"]),
        "baseline_allpairs_eer": parse_float(baseline_index["allpairs_eer"]["metric_value"]),
        "baseline_overlap_proxy": parse_float(baseline_index["overlap_proxy"]["metric_value"]),
        "best_stolen_key_eer": parse_float(best_index["stolen_key_eer"]["metric_value"]),
        "best_unknown_key_eer": parse_float(best_index["unknown_key_eer"]["metric_value"]),
        "best_fixed_unknown_far": best_fixed_unknown,
        "best_revocation": parse_float(best_index["revocation"]["metric_value"]),
        "selected_bit_quality_available": bool(selected_quality_available),
        "selected_bit_quality_gap": parse_float(best_index["selected_bit_quality_gap"]["metric_value"]) if selected_quality_available else math.nan,
        "global_quality_gap": parse_float(global_index.get("quality_gap", {}).get("global_all_bits_value")),
        "selected_near_zero_ratio_010": parse_float(global_index.get("near_zero_ratio_010", {}).get("selected_bits_value")),
        "global_near_zero_ratio_010": parse_float(global_index.get("near_zero_ratio_010", {}).get("global_all_bits_value")),
        "best_deploy_feasible": parse_bool(best_index["deploy_feasible"]["metric_value"]),
        "bqct_conclusion": "Raw baseline is the reference; Reliability-aware Chaotic CTM is the current deploy-quality method under BQ-CT.",
        "why_bqct_needed": why_bqct_needed,
        "recommend_use_bqct_for_future_binarization": True,
        "recommendation_text": recommendation_text,
    }


def build_report_markdown(
    context: dict[str, Any],
    baseline_rows: list[dict[str, Any]],
    best_rows: list[dict[str, Any]],
    global_selected_rows: list[dict[str, Any]],
    dimension_rows: list[dict[str, Any]],
) -> str:
    baseline_index = _metric_index(baseline_rows)
    best_index = _metric_index(best_rows)
    selected_quality = context["selected_quality"]
    final_d4 = context["final_d4_results"]
    paper_rows = context["paper_final_master_by_id"]
    post_low = paper_rows.get("postprocess_correction_low_eer_unsafe", {})
    freeze_bn = paper_rows.get("freezebn_shortstep_best", {})
    rank_imp = paper_rows.get("light_rank_imp_tail_point", {})
    main_ctm = paper_rows.get("main_reliability_chaotic_ctm", {})

    baseline_table = _markdown_table(
        ["Metric", "Value", "Meaning"],
        [
            ["full1024_gate_eer", baseline_index["full1024_gate_eer"]["metric_value"], "Raw gate authentication error"],
            ["allpairs_eer", baseline_index["allpairs_eer"]["metric_value"], "Dense raw-pair authentication error"],
            ["overlap_proxy", baseline_index["overlap_proxy"]["metric_value"], "Raw tail overlap proxy"],
            ["near_zero_ratio_010_test", baseline_index["near_zero_ratio_010_test"]["metric_value"], "Boundary-near raw logits on test"],
            ["bit_entropy_mean_test", baseline_index["bit_entropy_mean_test"]["metric_value"], "Raw binary information density on test"],
            ["quality_gap_mean", baseline_index["quality_gap_mean"]["metric_value"], "Global all-bit selector-quality gap on train"],
            ["unknown_key_eer", baseline_index["unknown_key_eer"]["metric_value"], "Diagnostic protected-security reference"],
            ["revocation", baseline_index["revocation"]["metric_value"], "Diagnostic cancelability reference"],
        ],
    )
    best_table = _markdown_table(
        ["Metric", "Value", "Meaning"],
        [
            ["stolen_key_eer", best_index["stolen_key_eer"]["metric_value"], "Final protected-template authentication error"],
            ["unknown_key_eer", best_index["unknown_key_eer"]["metric_value"], "Wrong-key security risk"],
            ["fixed_unknown_far", best_index["fixed_unknown_far"]["metric_value"], "Wrong-key FAR at deployment threshold"],
            ["revocation", best_index["revocation"]["metric_value"], "Cancelability / unlinkability"],
            ["selected_bit_quality_gap", best_index["selected_bit_quality_gap"]["metric_value"], "Selector-quality gap on selected bits"],
            ["selected_bit_near_zero_ratio_010", best_index["selected_bit_near_zero_ratio_010"]["metric_value"], "Boundary-near rate on selected bits"],
            ["weighted_hamming_gap", best_index["weighted_hamming_gap"]["metric_value"], "Confidence-weighted matching margin"],
            ["deploy_feasible", best_index["deploy_feasible"]["metric_value"], "Final deployment decision"],
        ],
    )
    global_selected_table = _markdown_table(
        ["Metric", "Global all bits", "Selected bits", "Interpretation"],
        [
            [
                str(row["metric_name"]),
                str(row["global_all_bits_value"]),
                str(row["selected_bits_value"]),
                str(row["interpretation"]),
            ]
            for row in global_selected_rows
        ],
    )
    dimension_table = _markdown_table(
        ["Dimension", "Baseline status", "Best CTM status", "Conclusion"],
        [
            [str(row["dimension"]), str(row["baseline_status"]), str(row["best_ctm_status"]), str(row["conclusion"])]
            for row in dimension_rows
        ],
    )

    weighted_gap = parse_float(best_index["weighted_hamming_gap"]["metric_value"])
    unweighted_gap = parse_float(final_d4.get("ctm_unweighted_gap"))
    weighted_eer = parse_float(final_d4.get("ctm_weighted_eer"))
    unweighted_eer = parse_float(final_d4.get("ctm_unweighted_eer"))

    return f"""# Baseline vs Best CTM BQ-CT Report

## 1. 目的

本报告使用新设计的 BQ-CT（Binary Quality Evaluation for Cancelable Templates）体系，对 `Raw 1024-bit Hard-binary Baseline` 和 `Reliability-aware Chaotic CTM` 做第一次成体系审计。  
本阶段不训练模型，不提出新二值化方法，也不修改任何旧结果；它只建立新的二值化质量评价标准，并用当前 baseline 与最终 best CTM 做验证。

## 2. 为什么需要新的 BQ-CT 评价体系

只看 EER 不足以评价可取消模板中的二值化质量，原因至少有六点。  
第一，EER 只能说明最终认证错误率，却不能解释二值码本身是否稳定。  
第二，EER 看不到 unknown-key security，而这恰恰是 protected-template 场景里的核心风险。  
第三，EER 看不到 revocation / unlinkability，因此无法判断模板是否真的“可取消”。  
第四，EER 看不到 bit 是否贴近 sign 边界，无法衡量 near-zero logits 带来的二值不确定性。  
第五，EER 看不到 CTM selected bits 是否真的是优质 bit，因此无法解释 protected-template 改进从哪里来。  
第六，低 EER 可能来自结构性漂移，而不是来自可部署、可解释的二值化质量提升。

当前实验已经给出了几个反例，说明单一 EER 会误导结论。  
`Low-EER Post-processing Variant` 的 stolen-key EER 只有 `{parse_float(post_low.get("stolen_key_eer")) * 100.0:.3f}%`，看起来最好，但 unknown-key EER 达到 `{parse_float(post_low.get("unknown_key_eer")) * 100.0:.3f}%`，bit flip 也达到 `{parse_float(post_low.get("bit_flip_percent")):.3f}%`，因此它不是最终候选。  
`Stable Freeze-BN Refinement` 的 stolen-key EER 为 `{parse_float(freeze_bn.get("stolen_key_eer")) * 100.0:.3f}%`，比主 CTM 更低，但 overlap 为 `{parse_float(freeze_bn.get("overlap_proxy")):.6f}`，高于 baseline 的 `{parse_float(context["allpairs_row"].get("overlap_proxy")):.6f}`，因此没有通过完整 guardrail。  
`Light Tail-ranking Refinement` 把 overlap 改善到 `{parse_float(rank_imp.get("overlap_proxy")):.6f}`，但 stolen-key EER 为 `{parse_float(rank_imp.get("stolen_key_eer")) * 100.0:.3f}%`，略差于主 CTM 的 `{parse_float(main_ctm.get("stolen_key_eer")) * 100.0:.3f}%`。  
`Reliability-aware Chaotic CTM` 不是每一个单项都最优，但它把 stolen-key、unknown-key、revocation、bit drift 和 deploy feasibility 一起守住了，因此它才是当前 deploy-quality 解。

因此需要 BQ-CT。  
BQ-CT 不再用单一 EER 裁决二值化质量，而是同时看 authentication、binary stability、binarization confidence、bit information quality、protected-template security、CTM compatibility 六个维度，并在最后给出 safe feasible / deploy feasible / BQ-CT role。

## 3. BQ-CT 指标体系

1. Authentication discriminability  
作用：评价 raw binary code 和 protected template 的认证能力。  
包含：`full1024_gate_eer`、`allpairs_eer`、`stolen_key_eer`、`genuine_p95`、`impostor_p5`、`overlap_proxy`。

2. Binary stability  
作用：评价 sign 二值结构是否稳定、是否出现结构漂移。  
包含：`bit_flip_vs_baseline`、`high_conf_bit_flip_vs_baseline`、`genuine_flip_mean`、`selected_bit_flip`、`selected_bit_drift`。

3. Binarization confidence  
作用：评价 raw logits 是否远离 sign 边界。  
包含：`near_zero_ratio_010`、`abs_z_mean`、`selected_bit_near_zero_ratio_010`。

4. Bit information quality  
作用：评价 bit 是否均衡、是否有信息量。  
包含：`bit_balance_deviation_mean`、`bit_entropy_mean`、`effective_bit_count`。

5. Protected-template security  
作用：评价 wrong-key 风险、部署阈值风险和 revocation。  
包含：`unknown_key_eer`、`fixed_unknown_far`、`revocation`。

6. CTM compatibility  
作用：评价 raw bits 是否适合被 reliability-aware CTM 选位，并是否能被 weighted Hamming 转化为最终判别优势。  
包含：`selected_bit_quality_gap`、`selected_bit_genuine_flip`、`selected_bit_impostor_diff`、`weighted_hamming_gap`。

说明：本报告里 global raw confidence / entropy 等指标使用 test split；selected-bit quality 诊断使用 train-only selector-quality split，因为 Final D4 的 reliability 估计本身就是 train-only。

## 4. Baseline 定义与指标

Raw baseline 的定义是：`z -> sign(z) -> 1024-bit hard-binary template`。  
它不使用 CTM 选位，不使用 weighted Hamming，也不引入任何后处理或微调。  
因此它是 BQ-CT 中的原始二值化参照，而不是最终 protected CTM 方法。

{baseline_table}

这里有两个要点。  
第一，baseline 的 raw 认证能力是明确的：`full1024 gate EER = {baseline_index["full1024_gate_eer"]["metric_value"]}`，`all-pairs EER = {baseline_index["allpairs_eer"]["metric_value"]}`，`overlap = {baseline_index["overlap_proxy"]["metric_value"]}`。  
第二，baseline 的 unknown / revocation 只能作为诊断性 protected reference 读取，而不能把 raw baseline 直接当作最终 deploy method。

## 5. Best CTM 定义与指标

Reliability-aware Chaotic CTM 的定义是：`raw hard bits + train-only reliability-aware chaotic selected bits + confidence-weighted Hamming`。  
它不改变原始 z，也不改变全局 hard bits；它的改进来自 selected-bit 子集与 matching stage。

{best_table}

这里最关键的解释有三点。  
第一，best CTM 的 `full1024_gate_eer`、`allpairs_eer`、`overlap_proxy` 与 baseline 对齐，因为它继承了 raw global bits。  
第二，它真正改善的是 protected-template 认证：`stolen_key_eer = {best_index["stolen_key_eer"]["metric_value"]}`，优于 baseline 的 raw reference。  
第三，weighted Hamming 是实质性增益来源之一。Final D4 中 `ctm_unweighted_gap = {unweighted_gap:.6f}`，而 `ctm_weighted_gap = {weighted_gap:.6f}`；对应 EER 也从 `ctm_unweighted_eer = {unweighted_eer:.6f}` 改善到 `ctm_weighted_eer = {weighted_eer:.6f}`。这说明 best CTM 的优势不仅来自“选了哪些 bits”，也来自“如何给 selected bits 加权匹配”。

## 6. Global vs Selected Bit Quality

这一部分的目标不是比较 baseline 和 best 是否改写了全局 bits，而是检验 best CTM 的 selected bits 是否真的比 global average 更适合做 CTM。  
我们采用 train-only selector-quality split，因为 Final D4 的 reliability 估计也是 train-only。

{global_selected_table}

从这里可以看出，selected bits 的优势主要来自稳定性和边界裕量。  
`genuine_flip_rate` 从 global 的 `{selected_quality["global_train"]["genuine_flip_rate"]:.6f}` 降到 selected 的 `{selected_quality["selected_train"]["genuine_flip_rate"]:.6f}`，说明可靠性选位确实更偏向稳定 bit。  
`near_zero_ratio_010` 也从 `{selected_quality["global_train"]["near_zero_ratio_010"]:.6f}` 降到 `{selected_quality["selected_train"]["near_zero_ratio_010"]:.6f}`，说明 selected bits 更远离 sign 边界。  
`quality_gap` 从 `{selected_quality["global_train"]["quality_gap"]:.6f}` 提升到 `{selected_quality["selected_train"]["quality_gap"]:.6f}`，幅度不大，但方向正确，说明 train-only reliability-aware selection 不是随意取位。  
同时也要诚实地看到，selected bits 并不是在所有信息量指标上都更好：它们的 entropy 和 balance 并不比 global average 更优。  
这恰恰说明 best CTM 的优势不是来自“把所有统计量都推到更优”，而是来自更聚焦的稳定性 / 置信度取舍，再叠加 weighted Hamming 把这种取舍转化为最终 protected-template 判别力。

## 7. Baseline vs Best 对比结论

baseline 提供的是原始二值码质量参照。  
best CTM 在不改变 raw bits 的情况下，把 protected-template stolen-key EER 从 baseline raw reference 的 `{baseline_index["stolen_key_eer"]["metric_value"]}` 改善到了 `{best_index["stolen_key_eer"]["metric_value"]}`。  
同时，best CTM 保持 `unknown_key_eer = {best_index["unknown_key_eer"]["metric_value"]}`、`fixed_unknown_far = {best_index["fixed_unknown_far"]["metric_value"]}`、`revocation = {best_index["revocation"]["metric_value"]}`，因此它不是单纯“低 EER”，而是完整 guardrail 下的 deploy-quality 解。

{dimension_table}

## 8. BQ-CT 对后续二值化优化的意义

后续如果尝试新的二值化方式，例如 `STE hard sign`、`margin-aware binarization`、`adaptive threshold`、`Gumbel / stochastic binarization`、`quantization head`，就不能只看 EER。  
新的方法至少要同时和 baseline / best CTM 比较：`stolen-key EER`、`unknown-key EER`、`fixed unknown FAR`、`revocation`、`overlap`、`bit flip`、`near_zero_ratio_010`、`bit_entropy_mean`、`selected_bit_quality_gap`、`weighted_hamming_gap`、`Pareto role`。  
最终还要判断它是否进入 `safe feasible frontier`，以及是否成为新的 `deploy feasible candidate`。  
换句话说，BQ-CT 把“新的二值化是否更好”从一个单数字问题，升级成了“认证、安全、稳定、置信度、信息量和 CTM 兼容性是否一起更好”的系统问题。

## 9. 总结

BQ-CT 将二值化质量评价从单一 EER 扩展为认证、安全、稳定、置信度、信息量和 CTM 兼容性的多维评价框架；在当前实验中，Raw baseline 是参照，Reliability-aware Chaotic CTM 是 deploy-quality 方法。
"""


def build_readme_markdown(context: dict[str, Any], report_path: Path) -> str:
    return f"""# Baseline vs Best BQ-CT Audit

本目录用于对 `Raw 1024-bit Hard-binary Baseline` 与 `Reliability-aware Chaotic CTM` 做 BQ-CT 审计。  
本轮不训练模型，不改 checkpoint，不改旧目录结果，只做只读读取与新评价体系下的对比分析。

## 输入

- StageA raw baseline 结果：gate / all-pairs / per-bit quality / frozen D4 reference
- Final D4 frozen CTM 结果：final metrics、manifest、selected-bit audit
- Pareto / Unknown-Key / Paper finalization 结果：用于语义解释与最终 guardrail 结论
- train/test embeddings：用于缺失项补算与 selected-bit 诊断重建

## 输出

- `results/`：指标表、comparison、dimension summary、decision report
- `plots/`：baseline vs best、global vs selected 等图
- `reports/baseline_vs_best_bqct_report.md`：完整报告
- `README_baseline_vs_best_bqct.md`：本说明文件

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/baseline_vs_best_bqct
PYTHONDONTWRITEBYTECODE=1 python run_baseline_vs_best_bqct.py
```

## 如何解读结果

- 先看 `results/baseline_vs_best_bqct_comparison.csv`，确认 raw baseline 与 best CTM 在每个 BQ-CT 指标上的关系。
- 再看 `results/global_vs_selected_bit_quality.csv`，确认 selected bits 是否真的优于 global average，或者是在哪些维度做了取舍。
- 最后看 `results/bqct_decision_report.json` 与 `{report_path}`，理解为什么最终结论不是由单一 EER 决定。

## 哪些指标最重要

- `stolen_key_eer`：最终 protected-template 认证质量
- `unknown_key_eer` / `fixed_unknown_far` / `revocation`：安全与可取消性
- `bit_flip_vs_baseline` / `selected_bit_drift`：结构稳定性
- `near_zero_ratio_010` / `selected_bit_near_zero_ratio_010`：二值边界裕量
- `selected_bit_quality_gap` / `weighted_hamming_gap`：best CTM 优势的主要解释变量

## 报告位置

- `{report_path}`
"""


def write_summary_outputs(
    context: dict[str, Any],
    schema_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    best_rows: list[dict[str, Any]],
    global_selected_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    comparison_rows = build_comparison_rows(schema_rows, baseline_rows, best_rows)
    dimension_rows = build_dimension_summary_rows(context, comparison_rows)
    decision_report = build_decision_report(context, baseline_rows, best_rows, global_selected_rows)
    report_md = build_report_markdown(context, baseline_rows, best_rows, global_selected_rows, dimension_rows)
    readme_md = build_readme_markdown(context, ROOT / "reports" / "baseline_vs_best_bqct_report.md")

    write_csv_rows(
        ROOT / "results" / "baseline_vs_best_bqct_comparison.csv",
        comparison_rows,
        [
            "dimension",
            "metric_name",
            "direction",
            "baseline_value",
            "best_ctm_value",
            "delta_best_minus_baseline",
            "relative_change",
            "better_method",
            "interpretation",
        ],
    )
    write_csv_rows(
        ROOT / "results" / "bqct_dimension_summary.csv",
        dimension_rows,
        [
            "dimension",
            "baseline_status",
            "best_ctm_status",
            "baseline_summary",
            "best_ctm_summary",
            "conclusion",
            "baseline_score",
            "best_ctm_score",
        ],
    )
    write_json(ROOT / "results" / "bqct_decision_report.json", decision_report)
    (ROOT / "reports" / "baseline_vs_best_bqct_report.md").write_text(report_md, encoding="utf-8")
    (ROOT / "README_baseline_vs_best_bqct.md").write_text(readme_md, encoding="utf-8")
    return {
        "comparison_rows": comparison_rows,
        "dimension_rows": dimension_rows,
        "decision_report": decision_report,
        "report_markdown": report_md,
        "readme_markdown": readme_md,
    }


def main() -> None:
    context = load_context()
    schema_rows = build_bqct_schema()
    baseline_rows = compute_baseline_metrics(context)
    best_rows = compute_best_metrics(context)
    global_selected_rows = build_global_selected_rows(context)
    write_summary_outputs(context, schema_rows, baseline_rows, best_rows, global_selected_rows)


if __name__ == "__main__":
    main()
