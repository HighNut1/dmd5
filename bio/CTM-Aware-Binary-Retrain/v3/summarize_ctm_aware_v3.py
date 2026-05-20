from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_ctm_aware_v3_resources import REPORTS_DIR, RESULTS_DIR, parse_float, read_csv_rows, write_json, write_text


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


def _metric_above(rows: list[dict[str, Any]], metric: str, baseline: float) -> bool:
    values = [parse_float(row.get(metric)) for row in rows]
    return any((not math.isnan(value)) and value > float(baseline) + 1e-12 for value in values)


def _best_float(rows: list[dict[str, Any]], metric: str, *, lower: bool = True) -> float:
    values = [parse_float(row.get(metric)) for row in rows]
    values = [value for value in values if not math.isnan(value)]
    if not values:
        return math.nan
    return min(values) if lower else max(values)


def _positive_overshoot(value: Any, limit: float) -> float:
    parsed = parse_float(value)
    if math.isnan(parsed):
        return math.inf
    return max(0.0, parsed - float(limit))


def _v2_distance_to_deploy(guard: dict[str, Any]) -> float:
    return (
        _positive_overshoot(guard.get("ctm_aware_v2_best_gate_eer"), float(guard["raw_full1024_gate_eer"]))
        + _positive_overshoot(guard.get("ctm_aware_v2_best_allpairs_eer"), float(guard["raw_allpairs_eer"]))
        + _positive_overshoot(guard.get("ctm_aware_v2_best_overlap_proxy"), float(guard["raw_overlap_proxy"]))
    )


def _recommendation_text(decision: dict[str, Any]) -> str:
    parts = [
        f"R0/Z0 门禁结果为 R0={decision['r0_reproduced']}、Z0={decision['z0_reproduced']}，V3 的训练解释以该门禁为前提",
        f"V2 weighted-gap 收益保留={decision['weighted_gap_retained']}，best weighted gap={decision['best_weighted_hamming_gap']}",
        f"gate/allpairs/overlap 修复结果分别为 {decision['gate_repaired']}、{decision['allpairs_repaired']}、{decision['overlap_repaired']}",
        f"deploy candidate available={decision['deploy_candidate_available']}，strong candidate available={decision['strong_candidate_available']}",
        f"是否超过 CTM-aware v2={decision['exceeds_ctm_aware_v2']}，是否超过 margin V3={decision['exceeds_v3_margin_refinement']}",
        f"no-preserve tradeoff confirmed={decision['no_preserve_tradeoff_confirmed']}，用于判断 G7 是否重复 V2 的收益但破坏 deploy",
        f"recommend_ctm_aware_v4_stability={decision['recommend_ctm_aware_v4_stability']}",
        f"recommend_try_multikey_or_memorybank={decision['recommend_try_multikey_or_memorybank']}，只有在 guardrail repair 无法形成 deploy 时才考虑更复杂方向",
        f"recommend_integrate_to_paper_analysis={decision['recommend_integrate_to_paper_analysis']}",
    ]
    if not decision["deploy_candidate_available"]:
        parts.append("当前重点应记录 hard-tail guardrail repair 的边界，而不是继续增加 hard-pair 强度")
    elif not decision["weighted_gap_above_r0"]:
        parts.append("V3 已修复 deploy guardrail 并提升 protected-template EER，但 weighted gap 收益未保留，因此不应视为 hard-tail compatibility 的成功延伸")
    return "。".join(parts) + "。"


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
    candidate_rows = _candidate_rows(summary_rows)
    guard = config["guardrails"]
    r0_weighted = float(guard["r0_weighted_hamming_gap"])
    r0_selected = float(guard["r0_selected_bit_quality_gap"])
    v2_weighted = float(guard["ctm_aware_v2_best_weighted_gap"])
    pair_ratio_mean = _mean([parse_float(row.get("pair_loss_active_ratio")) for row in candidate_rows])
    hard_pair_active = bool(not math.isnan(pair_ratio_mean) and pair_ratio_mean > 0.0)
    weighted_above_r0 = _metric_above(candidate_rows, "weighted_hamming_gap", r0_weighted)
    selected_above_r0 = _metric_above(candidate_rows, "selected_bit_quality_gap", r0_selected)
    weighted_retained = _metric_above(candidate_rows, "weighted_hamming_gap", v2_weighted - 1e-12)
    deploy_candidate = any(_as_bool(row.get("deploy_feasible")) for row in candidate_rows)
    strong_candidate = _any_role(candidate_rows, {"ctm_aware_v3_strong_candidate"})
    v2_distance = _v2_distance_to_deploy(guard)
    repair_progress = _any_role(candidate_rows, {"safe_guardrail_repair_progress"}) or any(
        _as_bool(row.get("safe_feasible"))
        and parse_float(row.get("distance_to_deploy_guardrail")) < v2_distance - 1e-12
        for row in candidate_rows
    )
    gate_repaired = any(_as_bool(row.get("full1024_gate_pass")) or parse_float(row.get("distance_to_gate_guardrail")) <= 0 for row in candidate_rows)
    allpairs_repaired = any(_as_bool(row.get("allpairs_pass")) or parse_float(row.get("distance_to_allpairs_guardrail")) <= 0 for row in candidate_rows)
    overlap_repaired = any(_as_bool(row.get("overlap_pass")) or parse_float(row.get("distance_to_overlap_guardrail")) <= 0 for row in candidate_rows)
    no_preserve_tradeoff = _any_role(candidate_rows, {"no_preserve_tradeoff_confirmed"})
    security_failure = _any_role(candidate_rows, {"security_failed"})
    stability_failure = _any_role(candidate_rows, {"unstable"})
    best_ctm = parse_float(best.get("frozen_ctm_stolen_key_eer"))
    exceeds_v1 = bool(not math.isnan(best_ctm) and best_ctm < float(guard["ctm_aware_v1_best_ctm_eer"]))
    exceeds_v2 = bool(not math.isnan(best_ctm) and best_ctm < float(guard["ctm_aware_v2_best_ctm_eer"]))
    exceeds_margin_v3 = bool(not math.isnan(best_ctm) and best_ctm < float(guard["v3_margin_best_ctm_eer"]))
    valid = bool(r0_reproduced and z0_reproduced and mask_info.get("available", False))
    recommend_v4 = bool(valid and deploy_candidate and weighted_above_r0 and not strong_candidate)
    recommend_multikey = bool(valid and not deploy_candidate and weighted_above_r0 and repair_progress)
    recommend_stop = bool(valid and (not weighted_above_r0 or (not deploy_candidate and not repair_progress)))
    decision = {
        "ctm_aware_binary_retrain_v3_valid": bool(valid),
        "r0_reproduced": bool(r0_reproduced),
        "z0_reproduced": bool(z0_reproduced),
        "ctm_mask_available": bool(mask_info.get("available", False)),
        "ctm_weights_available": bool(mask_info.get("weights_available", False)),
        "num_selected_bits": int(mask_info.get("num_selected_bits", 0)),
        "num_groups_run": int(groups_run),
        "num_checkpoints_evaluated": int(len(rows)),
        "hard_pair_mining_active": bool(hard_pair_active),
        "pair_loss_active_ratio_mean": pair_ratio_mean,
        "weighted_gap_retained": bool(weighted_retained),
        "weighted_gap_above_r0": bool(weighted_above_r0),
        "selected_quality_above_r0": bool(selected_above_r0),
        "deploy_candidate_available": bool(deploy_candidate),
        "strong_candidate_available": bool(strong_candidate),
        "guardrail_repair_progress_available": bool(repair_progress),
        "gate_repaired": bool(gate_repaired),
        "allpairs_repaired": bool(allpairs_repaired),
        "overlap_repaired": bool(overlap_repaired),
        "exceeds_ctm_aware_v1": bool(exceeds_v1),
        "exceeds_ctm_aware_v2": bool(exceeds_v2),
        "exceeds_v3_margin_refinement": bool(exceeds_margin_v3),
        "no_preserve_tradeoff_confirmed": bool(no_preserve_tradeoff),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("bqct_role"),
        "best_frozen_ctm_eer": best_ctm,
        "best_gate_eer": parse_float(best.get("full1024_gate_eer")),
        "best_allpairs_eer": parse_float(best.get("allpairs_eer")),
        "best_overlap": parse_float(best.get("overlap_proxy")),
        "best_unknown": parse_float(best.get("unknown_key_eer")),
        "best_revocation": parse_float(best.get("revocation")),
        "best_bit_flip": parse_float(best.get("bit_flip_vs_R0")),
        "best_weighted_hamming_gap": parse_float(best.get("weighted_hamming_gap")),
        "best_selected_bit_quality_gap": parse_float(best.get("selected_bit_quality_gap")),
        "recommend_ctm_aware_v4_stability": bool(recommend_v4),
        "recommend_stop_ctm_aware_training": bool(recommend_stop),
        "recommend_try_multikey_or_memorybank": bool(recommend_multikey),
        "recommend_integrate_to_paper_analysis": bool(valid),
        "recommend_back_to_loader_align": bool(recommend_back_to_loader_align),
        "plots_skipped": bool(plot_status.get("plots_skipped", False)),
        "py_compile_passed": py_compile_passed,
        "skipped_items": skipped_items,
    }
    decision["recommendation_text"] = _recommendation_text(decision)
    write_json(RESULTS_DIR / "ctm_aware_v3_decision_report.json", decision)
    report_path = REPORTS_DIR / "ctm_aware_binary_retrain_v3_report.md"
    write_text(report_path, _build_report(config, mask_info, decision, best, summary_rows, skipped_items))
    return decision, str(report_path)


def _build_report(
    config: dict[str, Any],
    mask_info: dict[str, Any],
    decision: dict[str, Any],
    best: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    skipped_items: list[str],
) -> str:
    guard = config["guardrails"]
    preserve_rows = [row for row in _candidate_rows(summary_rows) if str(row.get("group_name")) != "G7_v2_best_recheck_no_preserve"]
    best_preserve = min(preserve_rows, key=lambda row: parse_float(row.get("distance_to_deploy_guardrail", math.inf)), default={})
    deploy_rows = [row for row in _candidate_rows(summary_rows) if _as_bool(row.get("deploy_feasible"))]
    best_deploy = min(
        deploy_rows,
        key=lambda row: (
            parse_float(row.get("frozen_ctm_stolen_key_eer", math.inf)),
            parse_float(row.get("distance_to_deploy_guardrail", math.inf)),
            -parse_float(row.get("selected_bit_quality_gap", -math.inf)),
        ),
        default={},
    )
    lines = [
        "# CTM-Aware Binary Retrain v3 Report",
        "",
        "## 1. 目的",
        "",
        "V3 是 CTM-aware hard/tail 的 guardrail repair，不是扩大训练。核心目标是把 V2 的 weighted Hamming gap 收益转化成 deploy-feasible candidate。",
        "",
        "## 2. V2 结果回顾",
        "",
        "V2 hard pair mining active，weighted Hamming gap improved，selected-bit quality improved；best 为 H5_tail_gap_no_preserve_diagnostic / batch8。但 deploy=false，失败原因集中在 gate/allpairs/overlap。因此 V3 做弱 tail、weak preserve、selected preserve 和 dense early stop。",
        "",
        "## 3. V3 方法",
        "",
        "V3 降低 lambda_tail，加入 weak high-confidence preserve 和 selected high-confidence preserve，并在 batch3-12 设置密集早停窗口。不做 multi-key，不做 memory bank，不从旧 CTM-aware 或 margin checkpoint 初始化。",
        "",
        "## 4. R0 / Z0 门禁",
        "",
        f"R0 reproduced={decision['r0_reproduced']}，Z0 reproduced={decision['z0_reproduced']}。selected bits available={mask_info.get('available')}，weights_available={mask_info.get('weights_available')}，num_selected_bits={mask_info.get('num_selected_bits')}。",
        "",
        "## 5. Guardrail repair 是否生效",
        "",
        f"gate_repaired={decision['gate_repaired']}，allpairs_repaired={decision['allpairs_repaired']}，overlap_repaired={decision['overlap_repaired']}。按 role priority 的 best selected row={best.get('group_name')} / {best.get('checkpoint_tag')}，distance_to_deploy_guardrail={best.get('distance_to_deploy_guardrail')}。best deploy-feasible repair={best_deploy.get('group_name')} / {best_deploy.get('checkpoint_tag')}，gate={best_deploy.get('full1024_gate_eer')}，allpairs={best_deploy.get('allpairs_eer')}，overlap={best_deploy.get('overlap_proxy')}，distance={best_deploy.get('distance_to_deploy_guardrail')}。best preserve repair group={best_preserve.get('group_name')} / {best_preserve.get('checkpoint_tag')}，distance={best_preserve.get('distance_to_deploy_guardrail')}。",
        "",
        "## 6. CTM compatibility 是否保留",
        "",
        f"weighted_gap_retained={decision['weighted_gap_retained']}，weighted_gap_above_r0={decision['weighted_gap_above_r0']}，selected_quality_above_r0={decision['selected_quality_above_r0']}。best weighted_hamming_gap={best.get('weighted_hamming_gap')}，selected_bit_quality_gap={best.get('selected_bit_quality_gap')}，tail_gap={best.get('tail_gap')}。",
        "",
        "## 7. Protected-template 性能",
        "",
        f"best frozen CTM EER={best.get('frozen_ctm_stolen_key_eer')}，recomputed CTM EER={best.get('recomputed_ctm_stolen_key_eer')}，unknown-key EER={best.get('unknown_key_eer')}，fixed unknown FAR={best.get('fixed_unknown_far')}，revocation={best.get('revocation')}。",
        "",
        "## 8. Raw binary geometry",
        "",
        f"best gate={best.get('full1024_gate_eer')}，all-pairs={best.get('allpairs_eer')}，overlap={best.get('overlap_proxy')}，bit_flip={best.get('bit_flip_vs_R0')}，high_conf_flip={best.get('high_conf_bit_flip_020')}。",
        "",
        "## 9. 与 V1 / V2 / margin V3 对比",
        "",
        f"exceeds_ctm_aware_v1={decision['exceeds_ctm_aware_v1']}，exceeds_ctm_aware_v2={decision['exceeds_ctm_aware_v2']}，exceeds_v3_margin_refinement={decision['exceeds_v3_margin_refinement']}。V2 best CTM={guard['ctm_aware_v2_best_ctm_eer']}，margin V3 best CTM={guard['v3_margin_best_ctm_eer']}。",
        "",
        "## 10. Candidate selection",
        "",
        f"best candidate={best.get('group_name')} / {best.get('checkpoint_tag')}，role={best.get('bqct_role')}。deploy_candidate_available={decision['deploy_candidate_available']}，best deploy-feasible repair={best_deploy.get('group_name')} / {best_deploy.get('checkpoint_tag')}，deploy role={best_deploy.get('bqct_role')}。strong={decision['strong_candidate_available']}，guardrail_repair_progress={decision['guardrail_repair_progress_available']}，no_preserve_tradeoff_confirmed={decision['no_preserve_tradeoff_confirmed']}。",
        "",
        "## 11. 是否继续下一步",
        "",
        f"recommend_ctm_aware_v4_stability={decision['recommend_ctm_aware_v4_stability']}，recommend_stop_ctm_aware_training={decision['recommend_stop_ctm_aware_training']}，recommend_try_multikey_or_memorybank={decision['recommend_try_multikey_or_memorybank']}，recommend_integrate_to_paper_analysis={decision['recommend_integrate_to_paper_analysis']}。",
        "",
        "skipped / failed items:",
    ]
    lines.extend([f"- {item}" for item in skipped_items] if skipped_items else ["- none"])
    return "\n".join(lines) + "\n"
