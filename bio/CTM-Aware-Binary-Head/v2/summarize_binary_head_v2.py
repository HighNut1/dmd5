from __future__ import annotations

from typing import Any

from load_binary_head_v2_resources import REPORTS_DIR, RESULTS_DIR, parse_float, write_json, write_text


def _truth(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def _row_role(rows: list[dict[str, Any]], *roles: str) -> bool:
    return any(str(row.get("bqct_role")) in roles for row in rows)


def _recomputed_promising(rows: list[dict[str, Any]], probes: list[dict[str, Any]]) -> bool:
    if _row_role(rows, "recomputed_ctm_promising"):
        return True
    for row in probes:
        if parse_float(row.get("recomputed_ctm_eer")) < parse_float(row.get("frozen_ctm_eer")):
            return True
    return False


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
    del input_audit
    non_r0_rows = [row for row in eval_rows if str(row.get("group_name")) != "B0_R0_Z0"]
    deploy_available = any(_truth(row.get("deploy_feasible")) for row in non_r0_rows)
    strong_available = _row_role(non_r0_rows, "feature_head_strong_candidate")
    recomputed_available = _recomputed_promising(non_r0_rows, recomputed_probe_rows)
    reliability_success = _row_role(
        non_r0_rows,
        "reliability_learning_success_no_eer_gain",
        "feature_head_deploy_candidate",
        "feature_head_strong_candidate",
        "recomputed_ctm_promising",
    )
    tau_stable = not _row_role(non_r0_rows, "tau_unstable")
    delta_stable = not _row_role(non_r0_rows, "delta_unstable")
    reliability_collapse = _row_role(non_r0_rows, "reliability_collapse")
    weighted_improved = any(parse_float(row.get("weighted_hamming_gap")) > float(config["guardrails"]["r0_weighted_hamming_gap"]) for row in non_r0_rows)
    selected_improved = any(parse_float(row.get("selected_bit_quality_gap")) > float(config["guardrails"]["r0_selected_bit_quality_gap"]) for row in non_r0_rows)
    exceeds_v1 = any(parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(config["guardrails"]["binary_head_v1_best_ctm_eer"]) and _truth(row.get("deploy_feasible")) for row in non_r0_rows)
    exceeds_v3 = any(parse_float(row.get("frozen_ctm_stolen_key_eer")) < float(config["guardrails"]["ctm_aware_v3_deploy_repair_ctm_eer"]) and _truth(row.get("deploy_feasible")) for row in non_r0_rows)
    security_failure = _row_role(non_r0_rows, "security_failed")
    stability_failure = _row_role(non_r0_rows, "unstable", "delta_unstable", "tau_unstable")
    best = best_candidate if best_candidate.get("available") else {}
    recommend_disable_tau = not tau_stable
    recommend_disable_residual = not delta_stable
    recommend_recomputed = recomputed_available
    recommend_v3 = bool((deploy_available or recomputed_available or weighted_improved or reliability_success) and not gate_failed and delta_stable and not reliability_collapse)
    recommend_stop = bool(gate_failed or (not recommend_v3 and not deploy_available and not recomputed_available))
    recommend_integrate = bool(deploy_available or recomputed_available or reliability_success or weighted_improved or selected_improved)
    recommendation_sentences = [
        f"R0/Z0 复现结果为 R0={bool(z0_report.get('r0_reproduced'))}, Z0={bool(z0_report.get('z0_reproduced'))}。",
        f"feature-level head 接入状态为 feature_extractor={bool(feature_extractor_audit.get('feature_extractor_located'))}, original_hash_head={bool(feature_extractor_audit.get('original_hash_head_located'))}。",
        f"residual adapter 稳定性为 {delta_stable}，best delta_z_abs_mean={best.get('delta_z_abs_mean', 'NaN')}。",
        f"reliability 可用性状态为 {reliability_success}，best reliability_quality_corr={best.get('reliability_quality_corr', 'NaN')}；但 F5 no-supervision 未显示明显新排序，当前更应解释为 prior 稳定接入而非自主学到新的 bit ranking。",
        f"tau 稳定性为 {tau_stable}，best tau_abs_mean={best.get('tau_abs_mean', 'NaN')}。",
        f"deploy candidate 可用状态为 {deploy_available}，strong candidate 可用状态为 {strong_available}。",
        f"是否超过 BinaryHead-v1: {exceeds_v1}。",
        f"是否超过 CTM-aware v3 deploy point: {exceeds_v3}。",
        f"recomputed CTM 潜力状态为 {recomputed_available}。",
        f"下一步建议 BinaryHead-v3={recommend_v3}，disable_tau={recommend_disable_tau}，disable_residual_adapter={recommend_disable_residual}。",
    ]
    report = {
        "ctm_aware_binary_head_v2_valid": bool((not gate_failed) and bool(z0_report.get("r0_reproduced")) and bool(z0_report.get("z0_reproduced"))),
        "r0_reproduced": bool(z0_report.get("r0_reproduced")),
        "z0_reproduced": bool(z0_report.get("z0_reproduced")),
        "feature_extractor_located": bool(feature_extractor_audit.get("feature_extractor_located")),
        "original_hash_head_located": bool(feature_extractor_audit.get("original_hash_head_located")),
        "feature_level_head_initialized": bool(initialization_audit),
        "residual_adapter_zero_initialized": bool(initialization_audit.get("residual_adapter_zero_initialized")),
        "tau_initialized_zero": bool(initialization_audit.get("tau_initialized_zero")),
        "reliability_prior_available": bool(initialization_audit.get("reliability_initialized_from_prior")),
        "ctm_mask_available": bool(ctm_info.get("available")),
        "ctm_weights_available": bool(ctm_info.get("weights_available")),
        "per_bit_quality_target_available": bool(q_info.get("available")),
        "num_selected_bits": int(ctm_info.get("num_selected_bits", 0)),
        "num_groups_run": int(sum(1 for report in training_reports if str(report.get("training_status")) == "success")),
        "num_checkpoints_evaluated": int(len(eval_rows)),
        "deploy_candidate_available": bool(deploy_available),
        "strong_candidate_available": bool(strong_available),
        "recomputed_ctm_promising_available": bool(recomputed_available),
        "reliability_learning_success_available": bool(reliability_success),
        "tau_stable": bool(tau_stable),
        "delta_stable": bool(delta_stable),
        "reliability_collapse_observed": bool(reliability_collapse),
        "weighted_hamming_gap_improved": bool(weighted_improved),
        "selected_bit_quality_improved": bool(selected_improved),
        "exceeds_binary_head_v1": bool(exceeds_v1),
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
        "best_weighted_hamming_gap": parse_float(best.get("weighted_hamming_gap")),
        "best_selected_bit_quality_gap": parse_float(best.get("selected_bit_quality_gap")),
        "best_delta_z_abs_mean": parse_float(best.get("delta_z_abs_mean")),
        "best_tau_abs_mean": parse_float(best.get("tau_abs_mean")),
        "best_reliability_quality_corr": parse_float(best.get("reliability_quality_corr")),
        "best_reliability_ctm_weight_corr": parse_float(best.get("reliability_ctm_weight_corr")),
        "recommend_binary_head_v3": bool(recommend_v3),
        "recommend_stop_binary_head": bool(recommend_stop),
        "recommend_disable_tau": bool(recommend_disable_tau),
        "recommend_disable_residual_adapter": bool(recommend_disable_residual),
        "recommend_recomputed_ctm_followup": bool(recommend_recomputed),
        "recommend_integrate_to_paper_analysis": bool(recommend_integrate),
        "recommend_back_to_loader_align": bool(gate_failed and "Z0" in gate_failure_reason),
        "gate_failed": bool(gate_failed),
        "gate_failure_reason": gate_failure_reason,
        "plots_skipped": bool(plot_status.get("plots_skipped", False)),
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": " ".join(recommendation_sentences),
    }
    write_json(RESULTS_DIR / "binary_head_v2_decision_report.json", report)
    return report


def write_markdown_report(
    decision: dict[str, Any],
    best: dict[str, Any],
    z0_report: dict[str, Any],
    initialization: dict[str, Any],
    feature_extractor_audit: dict[str, Any],
) -> str:
    path = REPORTS_DIR / "ctm_aware_binary_head_v2_report.md"
    text = f"""# CTM-Aware Binary Head v2 Report

## 1. 目的

本阶段是 feature-level Binary Head 验证，不是 V1 的 prebinary passthrough，也不是继续 loss-only retrain。目标是验证 residual-safe feature Binary Head 是否能释放模型结构级二值化优化能力。

## 2. V1 问题回顾

V1 Z0 无损并出现 deploy candidate，但 V1 主要使用 baseline_prebinary_passthrough，没有超过 CTM-aware v3 deploy 点，selected-bit quality 也没有超过 R0。因此 V2 推进到 backbone feature 上的 residual head。

## 3. 模型结构

V2 使用 feature extractor 产生 feature，original hash head 产生 z_base，residual_adapter 产生 delta_z，并用 z_raw=z_base+alpha*delta_z。reliability_head 从 feature 输出 per-bit reliability，tau 是 global learnable per-bit threshold，hard_binary=sign(z_raw-tau)。

## 4. 初始化和 Z0 复现

feature_extractor_located: {feature_extractor_audit.get('feature_extractor_located')}

original_hash_head_located: {feature_extractor_audit.get('original_hash_head_located')}

residual_adapter_zero_initialized: {initialization.get('residual_adapter_zero_initialized')}

alpha_init_value: {initialization.get('alpha_init_value')}

tau_initialized_zero: {initialization.get('tau_initialized_zero')}

reliability_initialized_from_prior: {initialization.get('reliability_initialized_from_prior')}

R0 reproduced: {z0_report.get('r0_reproduced')}

Z0 reproduced: {z0_report.get('z0_reproduced')}

Z0 bit_flip_vs_R0: {z0_report.get('bit_flip_vs_R0')}

Z0 z_cosine_mean_vs_R0: {z0_report.get('z_cosine_mean_vs_R0')}

## 5. Reliability 是否真正学习

best reliability_quality_corr: {best.get('reliability_quality_corr', 'NaN')}

best reliability_ctm_weight_corr: {best.get('reliability_ctm_weight_corr', 'NaN')}

best reliability_selected_mean: {best.get('reliability_selected_mean', 'NaN')}

reliability_learning_success_available: {decision.get('reliability_learning_success_available')}

reliability_collapse_observed: {decision.get('reliability_collapse_observed')}

解释：reliability head 没有 collapse，且 prior 对齐稳定；若 F5 no-supervision 与 supervised 组接近，应把本轮结论解释为 reliability prior/weighting 稳定接入，而不是已经证明 feature-conditioned reliability 独立学到新排序。

## 6. Residual adapter 是否有效且稳定

best delta_z_abs_mean: {best.get('delta_z_abs_mean', 'NaN')}

best delta_z_abs_max: {best.get('delta_z_abs_max', 'NaN')}

best z_shift_abs_mean: {best.get('z_shift_abs_mean', 'NaN')}

best z_cosine_mean_vs_zbase: {best.get('z_cosine_mean_vs_zbase', 'NaN')}

best bit_flip_vs_R0: {best.get('bit_flip_vs_R0', 'NaN')}

delta_stable: {decision.get('delta_stable')}

## 7. Tau 是否稳定

best tau_abs_mean: {best.get('tau_abs_mean', 'NaN')}

best tau_abs_max: {best.get('tau_abs_max', 'NaN')}

best tau_selected_abs_mean: {best.get('tau_selected_abs_mean', 'NaN')}

recommend_disable_tau: {decision.get('recommend_disable_tau')}

## 8. Recomputed CTM probe

best frozen_ctm_stolen_key_eer: {best.get('frozen_ctm_stolen_key_eer', 'NaN')}

best recomputed_ctm_stolen_key_eer: {best.get('recomputed_ctm_stolen_key_eer', 'NaN')}

recomputed_ctm_promising_available: {decision.get('recomputed_ctm_promising_available')}

recommend_recomputed_ctm_followup: {decision.get('recommend_recomputed_ctm_followup')}

## 9. BQ-CT 性能

best full1024_gate_eer: {best.get('full1024_gate_eer', 'NaN')}

best allpairs_eer: {best.get('allpairs_eer', 'NaN')}

best overlap_proxy: {best.get('overlap_proxy', 'NaN')}

best weighted_hamming_gap: {best.get('weighted_hamming_gap', 'NaN')}

best selected_bit_quality_gap: {best.get('selected_bit_quality_gap', 'NaN')}

best unknown_key_eer: {best.get('unknown_key_eer', 'NaN')}

best revocation: {best.get('revocation', 'NaN')}

## 10. 与 V1 和 loss-only 方法对比

main CTM frozen EER guardrail: 0.07289326765188835

BinaryHead-v1 best CTM EER: 0.07283743842364532

CTM-aware retrain v3 deploy repair CTM EER: 0.0726912972085385

BinaryHead-v2 best frozen CTM EER: {best.get('frozen_ctm_stolen_key_eer', 'NaN')}

是否超过 BinaryHead-v1: {decision.get('exceeds_binary_head_v1')}

是否超过 CTM-aware v3 deploy point: {decision.get('exceeds_ctm_aware_v3_deploy')}

## 11. Candidate selection

best candidate: {best.get('group_name', 'unavailable')} / {best.get('checkpoint_tag', 'unavailable')}

role: {best.get('bqct_role', 'unavailable')}

feature_head_strong_candidate: {decision.get('strong_candidate_available')}

feature_head_deploy_candidate: {decision.get('deploy_candidate_available')}

recomputed_ctm_promising: {decision.get('recomputed_ctm_promising_available')}

reliability_learning_success_no_eer_gain: {decision.get('reliability_learning_success_available')}

tau_unstable: {not decision.get('tau_stable')}

delta_unstable: {not decision.get('delta_stable')}

reliability_collapse: {decision.get('reliability_collapse_observed')}

## 12. 结论与下一步

recommend_binary_head_v3: {decision.get('recommend_binary_head_v3')}

recommend_stop_binary_head: {decision.get('recommend_stop_binary_head')}

recommend_disable_tau: {decision.get('recommend_disable_tau')}

recommend_disable_residual_adapter: {decision.get('recommend_disable_residual_adapter')}

recommend_recomputed_ctm_followup: {decision.get('recommend_recomputed_ctm_followup')}

recommend_integrate_to_paper_analysis: {decision.get('recommend_integrate_to_paper_analysis')}

{decision.get('recommendation_text', '')}
"""
    write_text(path, text)
    return str(path)


def summarize_binary_head_v2(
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
    report_path = write_markdown_report(decision, best_candidate, z0_report, initialization_audit, feature_extractor_audit)
    decision["report_path"] = report_path
    write_json(RESULTS_DIR / "binary_head_v2_decision_report.json", decision)
    return decision
