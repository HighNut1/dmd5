from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_ctm_aware_resources import REPORTS_DIR, RESULTS_DIR, parse_float, read_csv_rows, write_json, write_text


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() == "true"


def _rows(path: Path) -> list[dict[str, Any]]:
    return read_csv_rows(path) if path.exists() else []


def _candidate_rows(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in summary if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}]


def _mean(values: list[float]) -> float:
    clean = [value for value in values if not math.isnan(value)]
    return float(sum(clean) / len(clean)) if clean else math.nan


def _any_role(rows: list[dict[str, Any]], roles: set[str]) -> bool:
    return any(str(row.get("bqct_role")) in roles for row in rows)


def _metric_improved(rows: list[dict[str, Any]], metric: str, r0: dict[str, Any], *, higher: bool = True) -> bool:
    base = parse_float(r0.get(metric))
    values = [parse_float(row.get(metric)) for row in rows]
    values = [value for value in values if not math.isnan(value)]
    if math.isnan(base) or not values:
        return False
    return bool(max(values) > base + 1e-12) if higher else bool(min(values) < base - 1e-12)


def _ctm_proxy_gap_improved(trace_rows: list[dict[str, Any]]) -> bool:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in trace_rows:
        grouped.setdefault(str(row.get("group_name")), []).append(row)
    for rows in grouped.values():
        if len(rows) < 2:
            continue
        first = parse_float(rows[0].get("ctm_soft_gap"))
        best = max(parse_float(row.get("ctm_soft_gap")) for row in rows)
        if not math.isnan(first) and best > first + 1e-12:
            return True
    return False


def _recommendation_text(
    *,
    r0_reproduced: bool,
    z0_reproduced: bool,
    ctm_mask_available: bool,
    ctm_weights_available: bool,
    weights_fallback_uniform: bool,
    ctm_proxy_loss_active: bool,
    weighted_hamming_gap_improved: bool,
    selected_bit_quality_improved: bool,
    deploy_candidate_available: bool,
    strong_candidate_available: bool,
    exceeds_v3: bool,
    preservation_needed: bool,
    recommend_v2: bool,
) -> str:
    sentences = [
        f"R0/Z0 门禁结果为 R0={r0_reproduced}、Z0={z0_reproduced}，因此本轮训练有效性以这两个前置门禁为边界。",
        f"CTM selected bits 可用={ctm_mask_available}，reliability weights 可用={ctm_weights_available}，uniform fallback={weights_fallback_uniform}。",
        f"CTM-aware pair loss active={ctm_proxy_loss_active}，说明 soft selected-bit weighted Hamming 代理在训练 batch 中实际参与了优化。",
        f"weighted Hamming gap 改善={weighted_hamming_gap_improved}，selected-bit quality 改善={selected_bit_quality_improved}。",
        f"deploy candidate 可用={deploy_candidate_available}，strong candidate 可用={strong_candidate_available}。",
        f"相对 V3 margin refinement 是否超过={exceeds_v3}。",
        f"preservation_needed={preservation_needed}，该判断来自 no-preserve 诊断组与 preserve 组的 raw geometry/stability 对比。",
        f"CTM-aware-v2 建议={recommend_v2}，只有在代理 gap 或 selected-bit 指标给出新信号但 deploy 尚未充分成立时才建议继续。",
    ]
    if not recommend_v2:
        sentences.append("当前更建议先固化 v1 审计结论，避免在没有明确可重复收益时扩展到 hard negative 或 multi-key mask ensemble。")
    else:
        sentences.append("若进入 v2，优先尝试更稳定的 pair 构造和小规模 hard negative pairs，multi-key mask ensemble 应作为后置诊断。")
    return "".join(sentences)


def write_decision_and_report(
    *,
    config: dict[str, Any],
    input_audit: dict[str, Any],
    mask_info: dict[str, Any],
    r0_reproduced: bool,
    z0_reproduced: bool,
    groups_run: int,
    rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    py_compile_passed: bool | None = None,
    recommend_back_to_loader_align: bool = False,
    skipped_items: list[str] | None = None,
    plot_status: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    skipped_items = skipped_items or []
    plot_status = plot_status or {}
    trace_rows = _rows(RESULTS_DIR / "ctm_proxy_loss_trace.csv")
    candidate_rows = _candidate_rows(summary_rows)
    r0 = next((row for row in summary_rows if str(row.get("group_name")) == "R0_eval"), rows[0] if rows else {})
    pair_ratio_mean = _mean([parse_float(row.get("pair_loss_active_ratio")) for row in candidate_rows])
    ctm_proxy_loss_active = bool(not math.isnan(pair_ratio_mean) and pair_ratio_mean > 0.0)
    ctm_proxy_gap_improved = _ctm_proxy_gap_improved(trace_rows)
    weighted_gap_improved = _metric_improved(candidate_rows, "weighted_hamming_gap", r0, higher=True)
    selected_quality_improved = _metric_improved(candidate_rows, "selected_bit_quality_gap", r0, higher=True)
    deploy_candidate_available = _any_role(candidate_rows, {"ctm_aware_strong_candidate", "deploy_ctm_aware_candidate", "deploy_tie_candidate"})
    strong_candidate_available = _any_role(candidate_rows, {"ctm_aware_strong_candidate"})
    safe_improvement_available = _any_role(candidate_rows, {"safe_ctm_compatibility_improvement"})
    preservation_needed = _any_role(candidate_rows, {"preservation_needed_evidence"})
    security_failure = _any_role(candidate_rows, {"security_failed"})
    stability_failure = _any_role(candidate_rows, {"unstable"})
    best_ctm = parse_float(best.get("frozen_ctm_stolen_key_eer"))
    exceeds_v3 = bool(not math.isnan(best_ctm) and best_ctm < float(config["guardrails"]["v3_best_ctm_eer"]))
    valid = bool(r0_reproduced and z0_reproduced and mask_info.get("available", False))
    recommend_v2 = bool(valid and not strong_candidate_available and (ctm_proxy_gap_improved or weighted_gap_improved or selected_quality_improved))
    recommend_stop = bool(valid and not recommend_v2 and not deploy_candidate_available)
    recommend_integrate = bool(valid)
    recommendation = _recommendation_text(
        r0_reproduced=r0_reproduced,
        z0_reproduced=z0_reproduced,
        ctm_mask_available=bool(mask_info.get("available", False)),
        ctm_weights_available=bool(mask_info.get("weights_available", False)),
        weights_fallback_uniform=bool(mask_info.get("weights_fallback_uniform", False)),
        ctm_proxy_loss_active=ctm_proxy_loss_active,
        weighted_hamming_gap_improved=weighted_gap_improved,
        selected_bit_quality_improved=selected_quality_improved,
        deploy_candidate_available=deploy_candidate_available,
        strong_candidate_available=strong_candidate_available,
        exceeds_v3=exceeds_v3,
        preservation_needed=preservation_needed,
        recommend_v2=recommend_v2,
    )
    decision = {
        "ctm_aware_binary_retrain_v1_valid": bool(valid),
        "r0_reproduced": bool(r0_reproduced),
        "z0_reproduced": bool(z0_reproduced),
        "ctm_mask_available": bool(mask_info.get("available", False)),
        "ctm_weights_available": bool(mask_info.get("weights_available", False)),
        "weights_fallback_uniform": bool(mask_info.get("weights_fallback_uniform", False)),
        "num_selected_bits": int(mask_info.get("num_selected_bits", 0)),
        "num_groups_run": int(groups_run),
        "num_checkpoints_evaluated": int(len(rows)),
        "ctm_proxy_loss_active": bool(ctm_proxy_loss_active),
        "pair_loss_active_ratio_mean": pair_ratio_mean,
        "ctm_proxy_gap_improved": bool(ctm_proxy_gap_improved),
        "weighted_hamming_gap_improved": bool(weighted_gap_improved),
        "selected_bit_quality_improved": bool(selected_quality_improved),
        "deploy_candidate_available": bool(deploy_candidate_available),
        "strong_candidate_available": bool(strong_candidate_available),
        "safe_ctm_compatibility_improvement_available": bool(safe_improvement_available),
        "preservation_needed": bool(preservation_needed),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("bqct_role"),
        "best_frozen_ctm_eer": parse_float(best.get("frozen_ctm_stolen_key_eer")),
        "best_gate_eer": parse_float(best.get("full1024_gate_eer")),
        "best_allpairs_eer": parse_float(best.get("allpairs_eer")),
        "best_overlap": parse_float(best.get("overlap_proxy")),
        "best_unknown": parse_float(best.get("unknown_key_eer")),
        "best_revocation": parse_float(best.get("revocation")),
        "best_bit_flip": parse_float(best.get("bit_flip_vs_R0")),
        "recommend_ctm_aware_v2": bool(recommend_v2),
        "recommend_stop_ctm_aware": bool(recommend_stop),
        "recommend_integrate_to_paper_analysis": bool(recommend_integrate),
        "recommend_back_to_loader_align": bool(recommend_back_to_loader_align),
        "plots_skipped": bool(plot_status.get("plots_skipped", False)),
        "py_compile_passed": py_compile_passed,
        "skipped_items": skipped_items,
        "recommendation_text": recommendation,
    }
    write_json(RESULTS_DIR / "ctm_aware_decision_report.json", decision)
    report_path = REPORTS_DIR / "ctm_aware_binary_retrain_v1_report.md"
    write_text(report_path, _build_report(config, input_audit, mask_info, decision, r0, best, trace_rows, summary_rows, skipped_items))
    return decision, str(report_path)


def _build_report(
    config: dict[str, Any],
    input_audit: dict[str, Any],
    mask_info: dict[str, Any],
    decision: dict[str, Any],
    r0: dict[str, Any],
    best: dict[str, Any],
    trace_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    skipped_items: list[str],
) -> str:
    candidate_rows = _candidate_rows(summary_rows)
    first_trace = trace_rows[0] if trace_rows else {}
    last_trace = trace_rows[-1] if trace_rows else {}
    preserve_rows = [row for row in candidate_rows if str(row.get("group_name")).startswith(("C1_", "C2_", "C3_", "C4_"))]
    no_preserve_rows = [row for row in candidate_rows if str(row.get("group_name")) == "C5_ctm_pair_no_preserve_diagnostic"]
    preserve_best_flip = min([parse_float(row.get("bit_flip_vs_R0")) for row in preserve_rows] or [math.nan])
    no_preserve_best_flip = min([parse_float(row.get("bit_flip_vs_R0")) for row in no_preserve_rows] or [math.nan])
    lines = [
        "# CTM-Aware Binary Retrain v1 Report",
        "",
        "## 1. 目的",
        "",
        "本阶段是新的 CTM-aware 二值化训练线，不是 margin retrain V4。目标是让二值化训练过程显式感知 CTM selected bits、reliability weights 和 weighted Hamming 匹配方式，并验证这种训练信号是否比单纯把 z_prebinary 推离 0 更贴近 protected-template matching。",
        "",
        "## 2. 与混沌阈值 / margin retrain 的区别",
        "",
        "混沌阈值改变的是 b_i = sign(z_i - tau_i) 的阈值。margin retrain 主要让 z_prebinary 远离 0，降低 sign 边界附近的不稳定性。CTM-aware retrain 则在训练阶段直接模拟 CTM selected-bit soft weighted Hamming，让二值化优化对齐后续 protected-template matching。",
        "",
        "## 3. CTM mask / weight 读取",
        "",
        f"selected bits available={mask_info.get('available')}, num_selected_bits={mask_info.get('num_selected_bits')}, weights_available={mask_info.get('weights_available')}, weights_fallback_uniform={mask_info.get('weights_fallback_uniform')}。source={mask_info.get('source_name')}。notes={mask_info.get('notes')}。",
        "",
        "## 4. R0 / Z0 门禁",
        "",
        f"R0 reproduced={decision['r0_reproduced']}，Z0 reproduced={decision['z0_reproduced']}。R0 gate={r0.get('full1024_gate_eer')}，allpairs={r0.get('allpairs_eer')}，overlap={r0.get('overlap_proxy')}，frozen CTM={r0.get('frozen_ctm_stolen_key_eer')}，unknown={r0.get('unknown_key_eer')}，revocation={r0.get('revocation')}。",
        "",
        "## 5. CTM-aware loss 是否生效",
        "",
        f"ctm_proxy_loss_active={decision['ctm_proxy_loss_active']}，pair_loss_active_ratio_mean={decision['pair_loss_active_ratio_mean']}。首条 trace gap={first_trace.get('ctm_soft_gap', '')}，末条 trace gap={last_trace.get('ctm_soft_gap', '')}，ctm_proxy_gap_improved={decision['ctm_proxy_gap_improved']}。",
        "",
        "## 6. CTM compatibility 是否改善",
        "",
        f"R0 selected_bit_quality_gap={r0.get('selected_bit_quality_gap')}，weighted_hamming_gap={r0.get('weighted_hamming_gap')}。best selected_bit_genuine_distance={best.get('selected_bit_genuine_distance')}，selected_bit_impostor_distance={best.get('selected_bit_impostor_distance')}，selected_bit_quality_gap={best.get('selected_bit_quality_gap')}，weighted_hamming_gap={best.get('weighted_hamming_gap')}。weighted_hamming_gap_improved={decision['weighted_hamming_gap_improved']}，selected_bit_quality_improved={decision['selected_bit_quality_improved']}。",
        "",
        "## 7. Protected-template 性能",
        "",
        f"best frozen CTM EER={best.get('frozen_ctm_stolen_key_eer')}，recomputed CTM EER={best.get('recomputed_ctm_stolen_key_eer')}，unknown-key EER={best.get('unknown_key_eer')}，fixed unknown FAR={best.get('fixed_unknown_far')}，revocation={best.get('revocation')}。",
        "",
        "## 8. Raw binary geometry 是否被破坏",
        "",
        f"best gate={best.get('full1024_gate_eer')}，all-pairs={best.get('allpairs_eer')}，overlap={best.get('overlap_proxy')}，bit_flip={best.get('bit_flip_vs_R0')}，high_conf_flip={best.get('high_conf_bit_flip_020')}。preserve best bit_flip={preserve_best_flip}，no-preserve best bit_flip={no_preserve_best_flip}，preservation_needed={decision['preservation_needed']}。",
        "",
        "## 9. Candidate selection",
        "",
        f"best candidate={best.get('group_name')} / {best.get('checkpoint_tag')}，role={best.get('bqct_role')}。strong={decision['strong_candidate_available']}，deploy={decision['deploy_candidate_available']}，safe_ctm_compatibility_improvement={decision['safe_ctm_compatibility_improvement_available']}。",
        "",
        "## 10. 与 V3 margin refinement 对比",
        "",
        f"V3 best CTM EER guardrail={config['guardrails']['v3_best_ctm_eer']}，本轮 best frozen CTM EER={best.get('frozen_ctm_stolen_key_eer')}。是否超过 V3={parse_float(best.get('frozen_ctm_stolen_key_eer')) < float(config['guardrails']['v3_best_ctm_eer']) if best else False}。如果未超过但 weighted gap 或 selected-bit quality 改善，可作为 CTM-aware-v2 的依据；v2 优先考虑更稳定的 pair 构造和小规模 hard negative pairs，multi-key mask ensemble 不应先于基础代理信号确认。",
        "",
        "## 11. 结论",
        "",
        f"recommend_ctm_aware_v2={decision['recommend_ctm_aware_v2']}，recommend_stop_ctm_aware={decision['recommend_stop_ctm_aware']}，recommend_integrate_to_paper_analysis={decision['recommend_integrate_to_paper_analysis']}。",
        "",
        "skipped / failed items:",
    ]
    if skipped_items:
        lines.extend([f"- {item}" for item in skipped_items])
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"
