from __future__ import annotations

from typing import Any

from load_binary_head_v3_resources import REPORTS_DIR, RESULTS_DIR, parse_float, write_json, write_text


def _truth(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def _non_r0(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("group_name")) != "G0_R0_Z0"]


def _has_role(rows: list[dict[str, Any]], *roles: str) -> bool:
    return any(str(row.get("bqct_role")) in roles for row in rows)


def _max(rows: list[dict[str, Any]], key: str) -> float:
    values = [parse_float(row.get(key)) for row in rows]
    values = [value for value in values if value == value]
    return max(values) if values else float("nan")


def _min(rows: list[dict[str, Any]], key: str) -> float:
    values = [parse_float(row.get(key)) for row in rows]
    values = [value for value in values if value == value]
    return min(values) if values else float("nan")


def build_decision_report(
    *,
    config: dict[str, Any],
    input_audit: dict[str, Any],
    feature_extractor_audit: dict[str, Any],
    initialization_audit: dict[str, Any],
    z0_report: dict[str, Any],
    ctm_info: dict[str, Any],
    q_info: dict[str, Any],
    training_reports: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    recomputed_probe_rows: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    plot_status: dict[str, Any],
    py_compile_passed: bool,
    gate_failed: bool = False,
    gate_failure_reason: str = "",
) -> dict[str, Any]:
    del input_audit, feature_extractor_audit, ctm_info, q_info, recomputed_probe_rows, plot_status
    rows = _non_r0(eval_rows)
    guard = config["guardrails"]
    best = best_candidate if best_candidate.get("available") else {}
    deploy_available = _has_role(rows, "deploy_binary_head_candidate", "strong_binary_head_candidate")
    any_deploy_feasible = any(_truth(row.get("deploy_feasible")) for row in rows)
    strong_available = _has_role(rows, "strong_binary_head_candidate")
    ctm_failed = _has_role(rows, "ctm_improved_guardrail_failed")
    rel_new = _has_role(rows, "reliability_new_ranking_candidate")
    tau_effective = _has_role(rows, "tau_effective_candidate")
    upper_signal = _has_role(rows, "structure_upper_bound_diagnostic")
    security_failure = _has_role(rows, "security_failed")
    stability_failure = _has_role(rows, "unstable")
    max_delta = _max(rows, "delta_z_abs_mean")
    max_tau = _max(rows, "tau_abs_mean")
    residual_enlarged = bool(max_delta >= 1e-4)
    tau_enlarged = bool(max_tau >= 1e-6 and any(parse_float(row.get("tau_max")) > 0.05 for row in rows))
    hash_active = any("hash_head" in str(report.get("group_config", {}).get("trainable_parts", "")) and str(report.get("training_status")) == "success" for report in training_reports)
    weak_rel = any(parse_float(report.get("group_config", {}).get("lambda_rel")) <= 0.0001 for report in training_reports)
    exceeds_v1 = any(parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(guard["binary_head_v1_best_ctm_eer"]) and _truth(row.get("deploy_feasible")) for row in rows)
    exceeds_v2 = any(parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(guard["binary_head_v2_best_ctm_eer"]) and _truth(row.get("deploy_feasible")) for row in rows)
    exceeds_v3 = any(parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(guard["ctm_aware_v3_deploy_repair_ctm_eer"]) and _truth(row.get("deploy_feasible")) for row in rows)
    best_frozen = parse_float(best.get("frozen_ctm_stolen_key_eer"))
    best_weighted = parse_float(best.get("weighted_hamming_gap"))
    recommend_guardrail_repair = bool(ctm_failed or upper_signal or (not deploy_available and (_min(rows, "frozen_ctm_stolen_key_eer") < float(guard["main_ctm_stolen_key_eer"]) or _max(rows, "weighted_hamming_gap") > float(guard["r0_weighted_hamming_gap"]))))
    recommend_v4 = bool((any_deploy_feasible or recommend_guardrail_repair or residual_enlarged) and not gate_failed and not security_failure)
    recommend_stop = bool(gate_failed or (not recommend_v4 and not any_deploy_feasible and not upper_signal))
    recommend_integrate = bool(any_deploy_feasible or residual_enlarged or tau_effective or rel_new or upper_signal)
    reasons = "若没有超过 V1/V2/v3 deploy，主要原因是受 preserve、bit flip、gate/allpairs/overlap 与 protected-template security 的联合约束，结构自由度虽然放大但可部署收益仍被压在很小范围内。"
    recommendation_sentences = [
        f"R0/Z0 复现结果为 R0={bool(z0_report.get('r0_reproduced'))}, Z0={bool(z0_report.get('z0_reproduced'))}。",
        f"V3 residual/tau/hash head 放大状态为 residual={residual_enlarged}, tau={tau_enlarged}, hash_head={hash_active}。",
        f"best checkpoint 为 {best.get('group_name', '')}/{best.get('checkpoint_tag', '')}，角色为 {best.get('bqct_role', '')}。",
        f"是否超过 BinaryHead-v1={exceeds_v1}，是否超过 BinaryHead-v2={exceeds_v2}，是否超过 CTM-aware v3 deploy={exceeds_v3}。",
        reasons,
        f"安全失败观察为 {security_failure}，稳定性失败观察为 {stability_failure}。",
        f"best frozen CTM EER={best_frozen}，best weighted gap={best_weighted}。",
        f"reliability 新排序候选={rel_new}，tau 有效候选={tau_effective}，结构上限信号={upper_signal}。",
        f"下一步建议 V4 stability/guardrail repair={recommend_v4}，recommend_guardrail_repair={recommend_guardrail_repair}。",
        f"是否建议停止 Binary Head 线={recommend_stop}，是否纳入论文分析={recommend_integrate}。",
    ]
    report = {
        "ctm_aware_binary_head_v3_valid": bool((not gate_failed) and z0_report.get("r0_reproduced") and z0_report.get("z0_reproduced")),
        "r0_reproduced": bool(z0_report.get("r0_reproduced")),
        "z0_reproduced": bool(z0_report.get("z0_reproduced")),
        "num_groups_run": int(sum(1 for report in training_reports if str(report.get("training_status")) == "success")),
        "num_checkpoints_evaluated": int(len(eval_rows)),
        "residual_enlarged": bool(residual_enlarged),
        "tau_enlarged": bool(tau_enlarged),
        "hash_head_unfreeze_active": bool(hash_active),
        "reliability_weak_or_no_supervision_active": bool(weak_rel),
        "deploy_candidate_available": bool(deploy_available),
        "strong_candidate_available": bool(strong_available),
        "ctm_improved_guardrail_failed_available": bool(ctm_failed),
        "reliability_new_ranking_available": bool(rel_new),
        "tau_effective_available": bool(tau_effective),
        "structure_upper_bound_signal_available": bool(upper_signal),
        "exceeds_binary_head_v1": bool(exceeds_v1),
        "exceeds_binary_head_v2": bool(exceeds_v2),
        "exceeds_ctm_aware_v3_deploy": bool(exceeds_v3),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "best_candidate_group": best.get("group_name", ""),
        "best_candidate_checkpoint": best.get("checkpoint_tag", ""),
        "best_candidate_role": best.get("bqct_role", ""),
        "best_frozen_ctm_eer": parse_float(best.get("frozen_ctm_stolen_key_eer")),
        "best_recomputed_ctm_eer": parse_float(best.get("recomputed_ctm_stolen_key_eer")),
        "best_gate_eer": parse_float(best.get("full1024_gate_eer")),
        "best_allpairs_eer": parse_float(best.get("allpairs_eer")),
        "best_overlap": parse_float(best.get("overlap_proxy")),
        "best_unknown": parse_float(best.get("unknown_key_eer")),
        "best_revocation": parse_float(best.get("revocation")),
        "best_bit_flip": parse_float(best.get("bit_flip_vs_R0")),
        "best_delta_z_abs_mean": parse_float(best.get("delta_z_abs_mean")),
        "best_tau_abs_mean": parse_float(best.get("tau_abs_mean")),
        "best_weighted_hamming_gap": parse_float(best.get("weighted_hamming_gap")),
        "best_selected_bit_quality_gap": parse_float(best.get("selected_bit_quality_gap")),
        "recommend_binary_head_v4_stability": bool(recommend_v4),
        "recommend_stop_binary_head": bool(recommend_stop),
        "recommend_guardrail_repair": bool(recommend_guardrail_repair),
        "recommend_integrate_to_paper_analysis": bool(recommend_integrate),
        "recommend_back_to_loader_align": bool(gate_failed and "Z0" in gate_failure_reason),
        "gate_failed": bool(gate_failed),
        "gate_failure_reason": gate_failure_reason,
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": " ".join(recommendation_sentences),
    }
    write_json(RESULTS_DIR / "binary_head_v3_decision_report.json", report)
    return report


def write_markdown_report(decision: dict[str, Any], best: dict[str, Any], z0_report: dict[str, Any], initialization: dict[str, Any]) -> str:
    path = REPORTS_DIR / "ctm_aware_binary_head_v3_report.md"
    text = f"""# CTM-Aware Binary Head v3 Report

## 1. 目的

V3 是 moderate-free Binary Head probe，不再像 V2 那样过度保守，而是在多指标门禁下放大 residual、tau、reliability 和 hash head 最后一层的自由度。

## 2. V2 问题回顾

V2 虽然 feature-level head 安全接入，但 delta_z 和 tau 太小，性能没有超过 V1，也没有超过 CTM-aware retrain v3 deploy 点。因此 V3 使用更大的 alpha/tau、弱或无 reliability supervision，并小范围解冻 original hash head。

## 3. V3 方法

V3 放大 residual，放大 tau，弱化 reliability supervision，小范围解冻 hash head last layer，同时保留 high-confidence preserve、selected preserve 和 BQ-CT guardrail。

## 4. R0 / Z0 复现

R0 reproduced: {z0_report.get('r0_reproduced')}

Z0 reproduced: {z0_report.get('z0_reproduced')}

Z0 bit_flip_vs_R0: {z0_report.get('bit_flip_vs_R0')}

Z0 z_cosine_mean_vs_R0: {z0_report.get('z_cosine_mean_vs_R0')}

## 5. residual 是否真正放大

residual_enlarged: {decision.get('residual_enlarged')}

best delta_z_abs_mean: {best.get('delta_z_abs_mean', 'NaN')}

best z_shift_abs_mean: {best.get('z_shift_abs_mean', 'NaN')}

best z_cosine_mean_vs_zbase: {best.get('z_cosine_mean_vs_zbase', 'NaN')}

best bit_flip_vs_R0: {best.get('bit_flip_vs_R0', 'NaN')}

## 6. tau 是否有效

tau_enlarged: {decision.get('tau_enlarged')}

best tau_abs_mean: {best.get('tau_abs_mean', 'NaN')}

best tau_abs_max: {best.get('tau_abs_max', 'NaN')}

best near_zero_ratio_010: {best.get('near_zero_ratio_010', 'NaN')}

best selected_bit_near_zero_ratio_010: {best.get('selected_bit_near_zero_ratio_010', 'NaN')}

## 7. reliability 是否产生新排序

reliability_new_ranking_available: {decision.get('reliability_new_ranking_available')}

best reliability_quality_corr: {best.get('reliability_quality_corr', 'NaN')}

best reliability_ctm_weight_corr: {best.get('reliability_ctm_weight_corr', 'NaN')}

## 8. hash head 解冻是否有效

hash_head_unfreeze_active: {decision.get('hash_head_unfreeze_active')}

best group: {best.get('group_name', 'unavailable')}

best trainable_parts: {best.get('trainable_parts', 'unavailable')}

## 9. BQ-CT 性能

best frozen_ctm_stolen_key_eer: {best.get('frozen_ctm_stolen_key_eer', 'NaN')}

best recomputed_ctm_stolen_key_eer: {best.get('recomputed_ctm_stolen_key_eer', 'NaN')}

best full1024_gate_eer: {best.get('full1024_gate_eer', 'NaN')}

best allpairs_eer: {best.get('allpairs_eer', 'NaN')}

best overlap_proxy: {best.get('overlap_proxy', 'NaN')}

best unknown_key_eer: {best.get('unknown_key_eer', 'NaN')}

best revocation: {best.get('revocation', 'NaN')}

best weighted_hamming_gap: {best.get('weighted_hamming_gap', 'NaN')}

best selected_bit_quality_gap: {best.get('selected_bit_quality_gap', 'NaN')}

## 10. 与 V1/V2/CTM-aware retrain v3 对比

exceeds_binary_head_v1: {decision.get('exceeds_binary_head_v1')}

exceeds_binary_head_v2: {decision.get('exceeds_binary_head_v2')}

exceeds_ctm_aware_v3_deploy: {decision.get('exceeds_ctm_aware_v3_deploy')}

## 11. Candidate selection

best candidate: {best.get('group_name', 'unavailable')} / {best.get('checkpoint_tag', 'unavailable')}

role: {best.get('bqct_role', 'unavailable')}

deploy_candidate_available: {decision.get('deploy_candidate_available')}

strong_candidate_available: {decision.get('strong_candidate_available')}

ctm_improved_guardrail_failed_available: {decision.get('ctm_improved_guardrail_failed_available')}

structure_upper_bound_signal_available: {decision.get('structure_upper_bound_signal_available')}

## 12. 结论与下一步

recommend_binary_head_v4_stability: {decision.get('recommend_binary_head_v4_stability')}

recommend_stop_binary_head: {decision.get('recommend_stop_binary_head')}

recommend_guardrail_repair: {decision.get('recommend_guardrail_repair')}

recommend_integrate_to_paper_analysis: {decision.get('recommend_integrate_to_paper_analysis')}

{decision.get('recommendation_text', '')}
"""
    write_text(path, text)
    return str(path)


def summarize_binary_head_v3(
    *,
    config: dict[str, Any],
    input_audit: dict[str, Any],
    feature_extractor_audit: dict[str, Any],
    initialization_audit: dict[str, Any],
    z0_report: dict[str, Any],
    ctm_info: dict[str, Any],
    q_info: dict[str, Any],
    training_reports: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    recomputed_probe_rows: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    plot_status: dict[str, Any],
    py_compile_passed: bool,
    gate_failed: bool = False,
    gate_failure_reason: str = "",
) -> dict[str, Any]:
    decision = build_decision_report(
        config=config,
        input_audit=input_audit,
        feature_extractor_audit=feature_extractor_audit,
        initialization_audit=initialization_audit,
        z0_report=z0_report,
        ctm_info=ctm_info,
        q_info=q_info,
        training_reports=training_reports,
        eval_rows=eval_rows,
        recomputed_probe_rows=recomputed_probe_rows,
        best_candidate=best_candidate,
        plot_status=plot_status,
        py_compile_passed=py_compile_passed,
        gate_failed=gate_failed,
        gate_failure_reason=gate_failure_reason,
    )
    report_path = write_markdown_report(decision, best_candidate, z0_report, initialization_audit)
    decision["report_path"] = report_path
    write_json(RESULTS_DIR / "binary_head_v3_decision_report.json", decision)
    return decision
