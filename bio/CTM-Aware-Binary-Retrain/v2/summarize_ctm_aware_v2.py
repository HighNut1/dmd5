from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_ctm_aware_v2_resources import REPORTS_DIR, RESULTS_DIR, parse_float, read_csv_rows, write_json, write_text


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


def _trace_improved(trace_rows: list[dict[str, Any]], metric: str) -> bool:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in trace_rows:
        grouped.setdefault(str(row.get("group_name")), []).append(row)
    for rows in grouped.values():
        if len(rows) < 2:
            continue
        first = parse_float(rows[0].get(metric))
        best = max(parse_float(row.get(metric)) for row in rows)
        if not math.isnan(first) and best > first + 1e-12:
            return True
    return False


def _best_of(rows: list[dict[str, Any]], metric: str, *, lower: bool = True) -> float:
    values = [parse_float(row.get(metric)) for row in rows]
    values = [value for value in values if not math.isnan(value)]
    if not values:
        return math.nan
    return float(min(values) if lower else max(values))


def _recommendation_text(
    *,
    r0_reproduced: bool,
    z0_reproduced: bool,
    hard_pair_active: bool,
    weighted_gap_improved: bool,
    selected_quality_improved: bool,
    deploy_candidate: bool,
    exceeds_v1: bool,
    exceeds_v3: bool,
    preservation_needed: bool,
    recommend_v3: bool,
    recommend_multikey: bool,
) -> str:
    sentences = [
        f"R0/Z0 门禁结果为 R0={r0_reproduced}、Z0={z0_reproduced}，这是判断 v2 是否有效的前置边界。",
        f"hard pair mining active={hard_pair_active}，训练 batch 中 hard genuine / hard impostor 代理是否真实参与由 hard_pair_stats 和 pair_loss_active_ratio 支撑。",
        f"weighted Hamming gap 改善={weighted_gap_improved}，它是本轮最核心的目标指标。",
        f"selected-bit quality 改善={selected_quality_improved}，用于判断 hard/tail 信号是否仍对齐 Final-D4 selected bits。",
        f"deploy candidate 可用={deploy_candidate}，只有同时守住 security、raw geometry 和 frozen CTM guardrail 才会成立。",
        f"是否超过 CTM-aware v1={exceeds_v1}，是否超过 V3 margin refinement={exceeds_v3}。",
        f"preservation_needed={preservation_needed}，该判断来自 no-preserve 诊断组与 preserve 组的 bit_flip/gate/allpairs/overlap 对比。",
        f"recommend_ctm_aware_v3={recommend_v3}，建议只在 hard/tail 指标给出可重复收益时继续。",
        f"recommend_try_multikey_or_memorybank={recommend_multikey}，若基础 hard/tail 仍不足以转化到 weighted gap 或 CTM EER，再考虑这些更复杂方向。",
    ]
    if not (r0_reproduced and z0_reproduced):
        sentences.append("当前应先回到 loader alignment 修复，不应解释 H1-H6。")
    else:
        sentences.append("本轮结果可作为论文分析中的 CTM-aware hard-pair 诊断分支记录。")
    return "".join(sentence + "。" for sentence in sentences)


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
    trace_rows = _rows(RESULTS_DIR / "tail_gap_trace.csv")
    candidate_rows = _candidate_rows(summary_rows)
    r0 = next((row for row in summary_rows if str(row.get("group_name")) == "R0_eval"), rows[0] if rows else {})

    pair_ratio_mean = _mean([parse_float(row.get("pair_loss_active_ratio")) for row in candidate_rows])
    hard_g_mean = _mean([parse_float(row.get("num_hard_genuine_mean")) for row in candidate_rows])
    hard_i_mean = _mean([parse_float(row.get("num_hard_impostor_mean")) for row in candidate_rows])
    hard_pair_active = bool(not math.isnan(pair_ratio_mean) and pair_ratio_mean > 0.0 and (hard_g_mean > 0.0 or hard_i_mean > 0.0))
    tail_gap_improved = bool(_trace_improved(trace_rows, "tail_gap") or _metric_improved(candidate_rows, "tail_gap", r0, higher=True))
    weighted_gap_improved = _metric_improved(candidate_rows, "weighted_hamming_gap", r0, higher=True)
    selected_quality_improved = _metric_improved(candidate_rows, "selected_bit_quality_gap", r0, higher=True)
    deploy_candidate_available = _any_role(candidate_rows, {"ctm_aware_v2_strong_candidate", "deploy_hardpair_candidate"})
    strong_candidate_available = _any_role(candidate_rows, {"ctm_aware_v2_strong_candidate"})
    safe_tail_available = _any_role(candidate_rows, {"safe_tail_gap_improvement"})
    preservation_needed = _any_role(candidate_rows, {"preservation_needed_evidence"})
    security_failure = _any_role(candidate_rows, {"security_failed"})
    stability_failure = _any_role(candidate_rows, {"hard_pair_unstable"})
    best_ctm = parse_float(best.get("frozen_ctm_stolen_key_eer"))
    exceeds_v1 = bool(not math.isnan(best_ctm) and best_ctm < float(config["guardrails"]["ctm_aware_v1_best_ctm_eer"]))
    exceeds_v3 = bool(not math.isnan(best_ctm) and best_ctm < float(config["guardrails"]["v3_best_ctm_eer"]))
    valid = bool(r0_reproduced and z0_reproduced and mask_info.get("available", False))
    recommend_v3 = bool(valid and (weighted_gap_improved or selected_quality_improved or tail_gap_improved) and not strong_candidate_available)
    recommend_multikey = bool(valid and not weighted_gap_improved and hard_pair_active)
    recommend_stop = bool(valid and not recommend_v3 and not deploy_candidate_available)
    recommend_integrate = bool(valid)
    recommendation = _recommendation_text(
        r0_reproduced=r0_reproduced,
        z0_reproduced=z0_reproduced,
        hard_pair_active=hard_pair_active,
        weighted_gap_improved=weighted_gap_improved,
        selected_quality_improved=selected_quality_improved,
        deploy_candidate=deploy_candidate_available,
        exceeds_v1=exceeds_v1,
        exceeds_v3=exceeds_v3,
        preservation_needed=preservation_needed,
        recommend_v3=recommend_v3,
        recommend_multikey=recommend_multikey,
    )
    decision = {
        "ctm_aware_binary_retrain_v2_valid": bool(valid),
        "r0_reproduced": bool(r0_reproduced),
        "z0_reproduced": bool(z0_reproduced),
        "ctm_mask_available": bool(mask_info.get("available", False)),
        "ctm_weights_available": bool(mask_info.get("weights_available", False)),
        "weights_fallback_uniform": bool(mask_info.get("weights_fallback_uniform", False)),
        "num_selected_bits": int(mask_info.get("num_selected_bits", 0)),
        "num_groups_run": int(groups_run),
        "num_checkpoints_evaluated": int(len(rows)),
        "hard_pair_mining_active": bool(hard_pair_active),
        "pair_loss_active_ratio_mean": pair_ratio_mean,
        "tail_gap_improved": bool(tail_gap_improved),
        "weighted_hamming_gap_improved": bool(weighted_gap_improved),
        "selected_bit_quality_improved": bool(selected_quality_improved),
        "deploy_candidate_available": bool(deploy_candidate_available),
        "strong_candidate_available": bool(strong_candidate_available),
        "safe_tail_gap_improvement_available": bool(safe_tail_available),
        "exceeds_ctm_aware_v1": bool(exceeds_v1),
        "exceeds_v3_margin_refinement": bool(exceeds_v3),
        "preservation_needed": bool(preservation_needed),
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
        "recommend_ctm_aware_v3": bool(recommend_v3),
        "recommend_stop_ctm_aware": bool(recommend_stop),
        "recommend_try_multikey_or_memorybank": bool(recommend_multikey),
        "recommend_integrate_to_paper_analysis": bool(recommend_integrate),
        "recommend_back_to_loader_align": bool(recommend_back_to_loader_align),
        "plots_skipped": bool(plot_status.get("plots_skipped", False)),
        "py_compile_passed": py_compile_passed,
        "skipped_items": skipped_items,
        "recommendation_text": recommendation,
    }
    write_json(RESULTS_DIR / "ctm_aware_v2_decision_report.json", decision)
    report_path = REPORTS_DIR / "ctm_aware_binary_retrain_v2_report.md"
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
    preserve_rows = [row for row in candidate_rows if str(row.get("group_name")) != "H5_tail_gap_no_preserve_diagnostic"]
    no_preserve_rows = [row for row in candidate_rows if str(row.get("group_name")) == "H5_tail_gap_no_preserve_diagnostic"]
    first_trace = trace_rows[0] if trace_rows else {}
    last_trace = trace_rows[-1] if trace_rows else {}
    preserve_best_flip = _best_of(preserve_rows, "bit_flip_vs_R0", lower=True)
    no_preserve_best_flip = _best_of(no_preserve_rows, "bit_flip_vs_R0", lower=True)
    lines = [
        "# CTM-Aware Binary Retrain v2 Report",
        "",
        "## 1. 目的",
        "",
        "v2 是 CTM-aware v1 后的 hard-pair / tail-aware 改进，不是扩大训练。核心目标是解决 v1 中 selected-bit quality 提升但 weighted Hamming gap 没提升的问题。",
        "",
        "## 2. v1 问题回顾",
        "",
        "v1 的 CTM mask/weights 可用，pair loss active ratio=1，best 为 C3_ctm_gap_light / batch10，并出现 deploy candidate。但 v1 weighted Hamming gap 没提升，且 frozen CTM EER 未超过 V3 margin refinement。",
        "",
        "## 3. v2 方法",
        "",
        "v2 使用 hard genuine、hard impostor、tail-aware gap、top-K sensitivity 和 high-confidence preserve。训练仍是短程小步，不做 multi-key mask ensemble，不做 memory bank，也不新增复杂模型结构。",
        "",
        "## 4. R0 / Z0 门禁",
        "",
        f"R0 reproduced={decision['r0_reproduced']}，Z0 reproduced={decision['z0_reproduced']}。R0 gate={r0.get('full1024_gate_eer')}，allpairs={r0.get('allpairs_eer')}，overlap={r0.get('overlap_proxy')}，frozen CTM={r0.get('frozen_ctm_stolen_key_eer')}，unknown={r0.get('unknown_key_eer')}，revocation={r0.get('revocation')}。",
        "",
        "## 5. Hard pair mining 是否生效",
        "",
        f"hard_pair_mining_active={decision['hard_pair_mining_active']}，pair_loss_active_ratio_mean={decision['pair_loss_active_ratio_mean']}。best hard_genuine_mean={best.get('hard_genuine_mean')}，hard_impostor_mean={best.get('hard_impostor_mean')}，genuine_p90={best.get('genuine_p90')}，impostor_p10={best.get('impostor_p10')}，tail_gap={best.get('tail_gap')}。首条 trace tail_gap={first_trace.get('tail_gap', '')}，末条 trace tail_gap={last_trace.get('tail_gap', '')}，tail_gap_improved={decision['tail_gap_improved']}。",
        "",
        "## 6. Weighted Hamming gap 是否改善",
        "",
        f"R0 weighted_hamming_gap={r0.get('weighted_hamming_gap')}，selected_bit_quality_gap={r0.get('selected_bit_quality_gap')}。best weighted_hamming_gap={best.get('weighted_hamming_gap')}，selected_bit_quality_gap={best.get('selected_bit_quality_gap')}。weighted_hamming_gap_improved={decision['weighted_hamming_gap_improved']}，selected_bit_quality_improved={decision['selected_bit_quality_improved']}。",
        "",
        "## 7. Protected-template 性能",
        "",
        f"best frozen CTM EER={best.get('frozen_ctm_stolen_key_eer')}，recomputed CTM EER={best.get('recomputed_ctm_stolen_key_eer')}，unknown-key EER={best.get('unknown_key_eer')}，fixed unknown FAR={best.get('fixed_unknown_far')}，revocation={best.get('revocation')}。",
        "",
        "## 8. Raw binary geometry 是否被破坏",
        "",
        f"best gate={best.get('full1024_gate_eer')}，all-pairs={best.get('allpairs_eer')}，overlap={best.get('overlap_proxy')}，bit_flip={best.get('bit_flip_vs_R0')}，high_conf_flip={best.get('high_conf_bit_flip_020')}。preserve best bit_flip={preserve_best_flip}，no-preserve best bit_flip={no_preserve_best_flip}，preservation_needed={decision['preservation_needed']}。",
        "",
        "## 9. 与 V1 / V3 对比",
        "",
        f"exceeds_ctm_aware_v1={decision['exceeds_ctm_aware_v1']}，exceeds_v3_margin_refinement={decision['exceeds_v3_margin_refinement']}。若未超过但 weighted gap 或 selected quality 有明确进步，可作为 CTM-Aware-v3 的依据。",
        "",
        "## 10. Candidate selection",
        "",
        f"best candidate={best.get('group_name')} / {best.get('checkpoint_tag')}，role={best.get('bqct_role')}。strong={decision['strong_candidate_available']}，deploy={decision['deploy_candidate_available']}，safe_tail_gap_improvement={decision['safe_tail_gap_improvement_available']}。",
        "",
        "## 11. 结论",
        "",
        f"recommend_ctm_aware_v3={decision['recommend_ctm_aware_v3']}，recommend_stop_ctm_aware={decision['recommend_stop_ctm_aware']}，recommend_try_multikey_or_memorybank={decision['recommend_try_multikey_or_memorybank']}，recommend_integrate_to_paper_analysis={decision['recommend_integrate_to_paper_analysis']}。",
        "",
        "skipped / failed items:",
    ]
    lines.extend([f"- {item}" for item in skipped_items] if skipped_items else ["- none"])
    return "\n".join(lines) + "\n"
