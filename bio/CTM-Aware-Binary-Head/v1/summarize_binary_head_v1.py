from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from load_binary_head_resources import REPORTS_DIR, RESULTS_DIR, parse_float, write_json, write_text


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    if not Path(path).exists():
        return []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def _truth(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def build_decision_report(
    *,
    config: dict[str, Any],
    input_audit: dict[str, Any],
    initialization_audit: dict[str, Any],
    z0_report: dict[str, Any],
    ctm_info: dict[str, Any],
    q_info: dict[str, Any],
    training_reports: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    plot_status: dict[str, Any],
    py_compile_passed: bool,
    gate_failed: bool = False,
    gate_failure_reason: str = "",
) -> dict[str, Any]:
    non_r0_rows = [row for row in eval_rows if str(row.get("group_name")) != "B0_R0_Z0"]
    deploy_available = any(_truth(row.get("deploy_feasible")) for row in non_r0_rows)
    strong_available = any(str(row.get("bqct_role")) == "binary_head_strong_candidate" for row in non_r0_rows)
    reliability_success = any(str(row.get("bqct_role")) in {"reliability_success_no_eer_gain", "deploy_binary_head_candidate", "binary_head_strong_candidate"} for row in non_r0_rows)
    tau_stable = not any(str(row.get("bqct_role")) == "tau_unstable" for row in non_r0_rows)
    reliability_collapse = any(str(row.get("bqct_role")) == "reliability_collapse" for row in non_r0_rows)
    weighted_improved = any(parse_float(row.get("weighted_hamming_gap")) > float(config["guardrails"]["r0_weighted_hamming_gap"]) for row in non_r0_rows)
    selected_improved = any(parse_float(row.get("selected_bit_quality_gap")) > float(config["guardrails"]["r0_selected_bit_quality_gap"]) for row in non_r0_rows)
    exceeds_v3 = any(parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(config["guardrails"]["ctm_aware_v3_deploy_repair_ctm_eer"]) and _truth(row.get("deploy_feasible")) for row in non_r0_rows)
    security_failure = any(str(row.get("bqct_role")) == "security_failed" for row in non_r0_rows)
    stability_failure = any(str(row.get("bqct_role")) == "unstable" for row in non_r0_rows)
    best = best_candidate if best_candidate.get("available") else {}
    recommend_disable_tau = (not tau_stable) or any(str(row.get("bqct_role")) == "tau_unstable" for row in non_r0_rows)
    recommend_reliability_only = reliability_success and not deploy_available
    recommend_v2 = bool((reliability_success or weighted_improved or selected_improved) and not gate_failed and not reliability_collapse)
    recommend_stop = bool(gate_failed or (not recommend_v2 and not deploy_available and not reliability_success))
    recommend_integrate = bool(deploy_available or reliability_success or weighted_improved or selected_improved)
    recommendation_sentences = [
        f"R0/Z0 复现结果为 R0={bool(z0_report.get('r0_reproduced'))}, Z0={bool(z0_report.get('z0_reproduced'))}。",
        f"新 Binary Head 的 z_head 无损初始化状态为 {bool(initialization_audit.get('z_head_initialized_from_original'))}，tau 初始化为零状态为 {bool(initialization_audit.get('tau_initialized_zero'))}。",
        f"reliability prior 可用状态为 {bool(initialization_audit.get('reliability_initialized_from_ctm_prior'))}，best checkpoint 的 reliability_quality_corr={best.get('reliability_quality_corr', 'NaN')}。",
        f"tau 稳定性判定为 {tau_stable}，best tau_abs_mean={best.get('tau_abs_mean', 'NaN')}，tau_abs_max={best.get('tau_abs_max', 'NaN')}。",
        f"deploy candidate 可用状态为 {deploy_available}，strong candidate 可用状态为 {strong_available}。",
        f"是否超过 CTM-aware v3 deploy point: {exceeds_v3}。",
        f"weighted gap 提升为 {weighted_improved}，selected-bit quality 提升为 {selected_improved}。",
        f"安全失败观察为 {security_failure}，稳定性失败观察为 {stability_failure}。",
        f"下一步建议 BinaryHead-v2={recommend_v2}，停止 BinaryHead={recommend_stop}。",
        f"建议 disable_tau={recommend_disable_tau}，reliability-only followup={recommend_reliability_only}，纳入论文分析={recommend_integrate}。",
    ]
    report = {
        "ctm_aware_binary_head_v1_valid": bool((not gate_failed) and bool(z0_report.get("r0_reproduced")) and bool(z0_report.get("z0_reproduced"))),
        "r0_reproduced": bool(z0_report.get("r0_reproduced")),
        "z0_reproduced": bool(z0_report.get("z0_reproduced")),
        "binary_head_initialized": bool(initialization_audit),
        "z_head_initialized_from_original": bool(initialization_audit.get("z_head_initialized_from_original")),
        "tau_initialized_zero": bool(initialization_audit.get("tau_initialized_zero")),
        "reliability_prior_available": bool(initialization_audit.get("reliability_initialized_from_ctm_prior")),
        "ctm_mask_available": bool(ctm_info.get("available")),
        "ctm_weights_available": bool(ctm_info.get("weights_available")),
        "per_bit_quality_target_available": bool(q_info.get("available")),
        "num_selected_bits": int(ctm_info.get("num_selected_bits", 0)),
        "num_groups_run": int(sum(1 for report in training_reports if str(report.get("training_status")) == "success")),
        "num_checkpoints_evaluated": int(len(eval_rows)),
        "deploy_candidate_available": bool(deploy_available),
        "strong_candidate_available": bool(strong_available),
        "reliability_success_available": bool(reliability_success),
        "tau_stable": bool(tau_stable),
        "reliability_collapse_observed": bool(reliability_collapse),
        "weighted_hamming_gap_improved": bool(weighted_improved),
        "selected_bit_quality_improved": bool(selected_improved),
        "exceeds_ctm_aware_v3_deploy": bool(exceeds_v3),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "best_candidate_group": best.get("group_name", ""),
        "best_candidate_checkpoint": best.get("checkpoint_tag", ""),
        "best_candidate_role": best.get("bqct_role", ""),
        "best_frozen_ctm_eer": parse_float(best.get("frozen_ctm_stolen_key_eer")),
        "best_gate_eer": parse_float(best.get("full1024_gate_eer")),
        "best_allpairs_eer": parse_float(best.get("allpairs_eer")),
        "best_overlap": parse_float(best.get("overlap_proxy")),
        "best_unknown": parse_float(best.get("unknown_key_eer")),
        "best_revocation": parse_float(best.get("revocation")),
        "best_bit_flip": parse_float(best.get("bit_flip_vs_R0")),
        "best_weighted_hamming_gap": parse_float(best.get("weighted_hamming_gap")),
        "best_selected_bit_quality_gap": parse_float(best.get("selected_bit_quality_gap")),
        "best_tau_abs_mean": parse_float(best.get("tau_abs_mean")),
        "best_tau_abs_max": parse_float(best.get("tau_abs_max")),
        "best_reliability_quality_corr": parse_float(best.get("reliability_quality_corr")),
        "best_reliability_ctm_weight_corr": parse_float(best.get("reliability_ctm_weight_corr")),
        "recommend_binary_head_v2": bool(recommend_v2),
        "recommend_stop_binary_head": bool(recommend_stop),
        "recommend_disable_tau": bool(recommend_disable_tau),
        "recommend_reliability_only_followup": bool(recommend_reliability_only),
        "recommend_integrate_to_paper_analysis": bool(recommend_integrate),
        "recommend_back_to_loader_align": bool(gate_failed and "Z0" in gate_failure_reason),
        "gate_failed": bool(gate_failed),
        "gate_failure_reason": gate_failure_reason,
        "plots_skipped": bool(plot_status.get("plots_skipped", False)),
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": " ".join(recommendation_sentences),
    }
    write_json(RESULTS_DIR / "binary_head_v1_decision_report.json", report)
    return report


def write_markdown_report(decision: dict[str, Any], best: dict[str, Any], z0_report: dict[str, Any], initialization: dict[str, Any]) -> str:
    path = REPORTS_DIR / "ctm_aware_binary_head_v1_report.md"
    text = f"""# CTM-Aware Binary Head v1 Report

## 1. 目的

本阶段是 model-level binary head 优化，不是继续 CTM-aware retrain v4。目标是在原 backbone 后显式引入 z_head、bit reliability head 和 learnable per-bit threshold，从结构上突破 loss-only 二值化优化的局部上限。

## 2. 为什么从 loss-only 转向 Binary Head

margin retrain 的提升很边际。CTM-aware v2 能提升 weighted gap，但会破坏 raw geometry。CTM-aware v3 修复了 gate/allpairs/overlap guardrail，但 weighted gap 收益基本消失。因此本阶段把 z、reliability 和 threshold 解耦，让模型直接输出可部署二值模板需要的中间量。

## 3. 模型结构

Binary Head 包含 z_head、reliability_head 和 global per-bit threshold tau。输出定义为 soft_binary=tanh(beta*(z-tau))，hard_binary=sign(z-tau)，其中 beta 固定为 1.0，tau_i=tau_max*tanh(tau_param_i)，tau_max=0.05。

## 4. 初始化和 Z0 复现

z_head_initialized_from_original: {initialization.get('z_head_initialized_from_original')}

tau_initialized_zero: {initialization.get('tau_initialized_zero')}

reliability_initialized_from_ctm_prior: {initialization.get('reliability_initialized_from_ctm_prior')}

R0 reproduced: {z0_report.get('r0_reproduced')}

Z0 reproduced: {z0_report.get('z0_reproduced')}

Z0 bit_flip_vs_R0: {z0_report.get('bit_flip_vs_R0')}

Z0 z_cosine_mean_vs_R0: {z0_report.get('z_cosine_mean_vs_R0')}

## 5. Reliability head 是否有效

best reliability_quality_corr: {best.get('reliability_quality_corr', 'NaN')}

best reliability_ctm_weight_corr: {best.get('reliability_ctm_weight_corr', 'NaN')}

best reliability_selected_mean: {best.get('reliability_selected_mean', 'NaN')}

best role: {best.get('bqct_role', 'unavailable')}

## 6. Threshold 是否稳定

best tau_abs_mean: {best.get('tau_abs_mean', 'NaN')}

best tau_abs_max: {best.get('tau_abs_max', 'NaN')}

best tau_selected_abs_mean: {best.get('tau_selected_abs_mean', 'NaN')}

best bit_flip_vs_R0: {best.get('bit_flip_vs_R0', 'NaN')}

## 7. BQ-CT 性能

best full1024_gate_eer: {best.get('full1024_gate_eer', 'NaN')}

best allpairs_eer: {best.get('allpairs_eer', 'NaN')}

best overlap_proxy: {best.get('overlap_proxy', 'NaN')}

best frozen_ctm_stolen_key_eer: {best.get('frozen_ctm_stolen_key_eer', 'NaN')}

best recomputed_ctm_stolen_key_eer: {best.get('recomputed_ctm_stolen_key_eer', 'NaN')}

best weighted_hamming_gap: {best.get('weighted_hamming_gap', 'NaN')}

best selected_bit_quality_gap: {best.get('selected_bit_quality_gap', 'NaN')}

best unknown_key_eer: {best.get('unknown_key_eer', 'NaN')}

best revocation: {best.get('revocation', 'NaN')}

## 8. 与 loss-only 方法对比

main CTM frozen EER guardrail: 0.07289326765188835

margin V3 best CTM EER: 0.07283251231527092

CTM-aware retrain v3 deploy repair CTM EER: 0.0726912972085385

BinaryHead best frozen CTM EER: {best.get('frozen_ctm_stolen_key_eer', 'NaN')}

是否超过 CTM-aware v3 deploy point: {decision.get('exceeds_ctm_aware_v3_deploy')}

## 9. Candidate selection

best candidate: {best.get('group_name', 'unavailable')} / {best.get('checkpoint_tag', 'unavailable')}

role: {best.get('bqct_role', 'unavailable')}

deploy_candidate_available: {decision.get('deploy_candidate_available')}

strong_candidate_available: {decision.get('strong_candidate_available')}

reliability_success_available: {decision.get('reliability_success_available')}

tau_stable: {decision.get('tau_stable')}

reliability_collapse_observed: {decision.get('reliability_collapse_observed')}

## 10. 结论与下一步

recommend_binary_head_v2: {decision.get('recommend_binary_head_v2')}

recommend_stop_binary_head: {decision.get('recommend_stop_binary_head')}

recommend_disable_tau: {decision.get('recommend_disable_tau')}

recommend_reliability_only_followup: {decision.get('recommend_reliability_only_followup')}

recommend_integrate_to_paper_analysis: {decision.get('recommend_integrate_to_paper_analysis')}

{decision.get('recommendation_text', '')}
"""
    write_text(path, text)
    return str(path)


def summarize_binary_head_v1(
    *,
    config: dict[str, Any],
    input_audit: dict[str, Any],
    initialization_audit: dict[str, Any],
    z0_report: dict[str, Any],
    ctm_info: dict[str, Any],
    q_info: dict[str, Any],
    training_reports: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    plot_status: dict[str, Any],
    py_compile_passed: bool,
    gate_failed: bool = False,
    gate_failure_reason: str = "",
) -> dict[str, Any]:
    decision = build_decision_report(
        config=config,
        input_audit=input_audit,
        initialization_audit=initialization_audit,
        z0_report=z0_report,
        ctm_info=ctm_info,
        q_info=q_info,
        training_reports=training_reports,
        eval_rows=eval_rows,
        best_candidate=best_candidate,
        plot_status=plot_status,
        py_compile_passed=py_compile_passed,
        gate_failed=gate_failed,
        gate_failure_reason=gate_failure_reason,
    )
    report_path = write_markdown_report(decision, best_candidate, z0_report, initialization_audit)
    decision["report_path"] = report_path
    write_json(RESULTS_DIR / "binary_head_v1_decision_report.json", decision)
    return decision
