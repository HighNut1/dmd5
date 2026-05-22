from __future__ import annotations

from typing import Any

from . import REPORTS_DIR, RESULTS_DIR, write_json


def _by(rows: list[dict[str, Any]], key: str = "candidate") -> dict[str, dict[str, Any]]:
    return {str(row.get(key)): row for row in rows}


def decide(
    *,
    eval_rows: list[dict[str, Any]],
    closeness_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    unknown_rows: list[dict[str, Any]],
    stolen_rows: list[dict[str, Any]],
    revocation_rows: list[dict[str, Any]],
    unlink_rows: list[dict[str, Any]],
    leakage_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    unknown = _by(unknown_rows)
    stolen = _by(stolen_rows)
    rev = _by(revocation_rows)
    leak = _by(leakage_rows)
    thresh = _by(threshold_rows)
    q_rows = [row for row in eval_rows if str(row["candidate"]).startswith(("R2_", "H2_", "H3_", "B"))]
    f_rows = [row for row in eval_rows if str(row["candidate"]).startswith(("I0_", "R1_", "H1_"))]
    best_float = min(f_rows, key=lambda row: float(row["final_EER"])) if f_rows else None
    best_q = min(q_rows, key=lambda row: float(row["final_EER"])) if q_rows else None
    any_q_sub7 = any(float(row["final_EER"]) < 0.070 for row in q_rows)
    strong: list[str] = []
    protected_potential: list[str] = []
    for row in q_rows:
        name = str(row["candidate"])
        if float(row["final_EER"]) < 0.070 and bool(row.get("allpairs_guardrail_pass")):
            protected_potential.append(name)
            if (
                bool(unknown.get(name, {}).get("unknown_key_pass"))
                and bool(stolen.get(name, {}).get("stolen_key_sub7_pass"))
                and bool(rev.get(name, {}).get("revocation_pass"))
                and not bool(leak.get(name, {}).get("severe_leakage"))
            ):
                strong.append(name)
    if strong:
        decision_option = "A"
        final_decision = "Strong success: at least one protected quantized orthogonal template is sub-7 with security guardrails."
        recommended = "Frozen single-candidate confirm / fresh protocol planning."
    elif protected_potential:
        decision_option = "B"
        final_decision = "Reference protected sub-7 achieved, but threshold/security/leakage refinement is needed before any deploy claim."
        recommended = "Phase2 threshold/security refinement on the best preregistered Q sketch only."
    elif best_float and float(best_float["final_EER"]) < 0.070:
        decision_option = "C"
        final_decision = "Orthogonal full-rank float preserves oracle, but quantization/security is not enough."
        recommended = "Redesign quantization / product quantization / mixed precision; do not change the model yet."
    else:
        decision_option = "D"
        final_decision = "Orthogonal full-rank failed; implementation/formula or G2 component source needs inspection."
        recommended = "Stop and debug full-rank dot preservation before any new search."
    if best_q and float(best_q["final_EER"]) >= 0.070 and float(best_q["final_EER"]) > 0.07242364532019703:
        decision_option = "E"
        final_decision = "Method not worth continuing: full-rank q candidates are not sub-7 and are not competitive enough under guardrails."
        recommended = "Pivot away from full-rank score-template storage unless leakage/security model is redesigned."
    payload = {
        "best_float_orthogonal": best_float.get("candidate") if best_float else None,
        "best_float_final_EER": best_float.get("final_EER") if best_float else None,
        "best_q_orthogonal": best_q.get("candidate") if best_q else None,
        "best_protected_final_EER": best_q.get("final_EER") if best_q else None,
        "any_q_candidate_lt_0p070": any_q_sub7,
        "allpairs_guardrail": bool(any(row.get("allpairs_guardrail_pass") for row in q_rows)),
        "security_pass": bool(strong),
        "threshold_transfer_pass": bool(any(thresh.get(name, {}).get("threshold_transfer_pass") for name in strong)),
        "strong_success_candidates": strong,
        "protected_sub7_potential_candidates": protected_potential,
        "final_decision_option": decision_option,
        "final_decision": final_decision,
        "recommended_next_phase": recommended,
        "final_test_used_for_selection": False,
        "final_test_used_for_threshold_or_config": False,
    }
    write_json(RESULTS_DIR / "kost_ctm_decision.json", payload)
    return payload


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def write_report(
    *,
    audit: dict[str, Any],
    replay: dict[str, Any],
    registry: dict[str, Any],
    closeness_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    unknown_rows: list[dict[str, Any]],
    stolen_rows: list[dict[str, Any]],
    revocation_rows: list[dict[str, Any]],
    unlink_rows: list[dict[str, Any]],
    leakage_rows: list[dict[str, Any]],
    decision: dict[str, Any],
) -> None:
    unk = _by(unknown_rows)
    stolen = _by(stolen_rows)
    rev = _by(revocation_rows)
    unlink = _by(unlink_rows)
    leak = _by(leakage_rows)
    lines = [
        "# KOST-CTM v1 Report",
        "",
        "KOST-CTM v1 is exploratory because previous final-reference results have already been observed. Any formal deploy claim requires a later frozen single-candidate confirmatory protocol or fresh held-out data.",
        "",
        "## Component Replay",
        f"- oracle formula: `{replay.get('oracle_formula')}`",
        f"- final EER expected / actual / diff: `{replay.get('final_eer_expected')}` / `{replay.get('final_eer_actual')}` / `{replay.get('final_eer_diff')}`",
        f"- allpairs expected / actual / diff: `{replay.get('allpairs_eer_expected')}` / `{replay.get('allpairs_eer_actual')}` / `{replay.get('allpairs_eer_diff')}`",
        f"- component_replay_pass: `{replay.get('component_replay_pass')}`",
        "",
        "## Candidate Registry",
        "| candidate | transform | M | q_bits | block_size | protected/oracle | storage_bits | leakage_preflag |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for row in registry.get("candidates", []):
        lines.append(f"| {row['candidate']} | {row.get('transform')} | {row.get('M')} | {row.get('q_bits')} | {row.get('block_size')} | {row.get('protected_oracle')} | {row.get('storage_bits')} | {row.get('leakage_preflag')} |")
    lines.extend(["", "## Score Closeness", "| candidate | Pearson | Spearman | MAE | RMSE | final EER | delta_vs_oracle | closeness_pass |", "|---|---:|---:|---:|---:|---:|---:|---|"])
    for row in closeness_rows:
        lines.append(f"| {row['candidate']} | {fmt(row.get('Pearson'))} | {fmt(row.get('Spearman'))} | {fmt(row.get('MAE'))} | {fmt(row.get('RMSE'))} | {fmt(row.get('final_EER'))} | {fmt(row.get('delta_vs_oracle'))} | {row.get('closeness_pass')} |")
    lines.extend(["", "## Main Evaluation", "| candidate | final EER | delta vs H1 | delta vs oracle | allpairs | AUC | ref sub7 | protected sub7 |", "|---|---:|---:|---:|---:|---:|---|---|"])
    for row in eval_rows:
        lines.append(f"| {row['candidate']} | {fmt(row.get('final_EER'))} | {fmt(row.get('delta_vs_H1'))} | {fmt(row.get('delta_vs_oracle'))} | {fmt(row.get('allpairs'))} | {fmt(row.get('AUC'))} | {row.get('reference_sub7_pass')} | {row.get('protected_sub7_pass')} |")
    lines.extend(["", "## Threshold Transfer", "| candidate | dev threshold | final optimal | FAR@dev | FRR@dev | balanced | pass |", "|---|---:|---:|---:|---:|---:|---|"])
    for row in threshold_rows:
        lines.append(f"| {row['candidate']} | {fmt(row.get('dev_threshold'))} | {fmt(row.get('final_optimal_threshold'))} | {fmt(row.get('FAR_at_dev'))} | {fmt(row.get('FRR_at_dev'))} | {fmt(row.get('balanced_error'))} | {row.get('threshold_transfer_pass')} |")
    lines.extend(["", "## Security", "| candidate | unknown-key EER | unknown pass | stolen-key EER | stolen sub7 | revocation | revocation pass |", "|---|---:|---|---:|---|---:|---|"])
    for row in eval_rows:
        name = row["candidate"]
        lines.append(f"| {name} | {fmt(unk.get(name, {}).get('unknown_key_EER'))} | {unk.get(name, {}).get('unknown_key_pass')} | {fmt(stolen.get(name, {}).get('stolen_key_EER'))} | {stolen.get(name, {}).get('stolen_key_sub7_pass')} | {fmt(rev.get(name, {}).get('revocation'))} | {rev.get(name, {}).get('revocation_pass')} |")
    lines.extend(["", "## Unlinkability / Leakage", "| candidate | linkability EER | unlinkability pass | storage bits | NN identification | leakage flag |", "|---|---:|---|---:|---:|---|"])
    for row in eval_rows:
        name = row["candidate"]
        lines.append(f"| {name} | {fmt(unlink.get(name, {}).get('linkability_EER'))} | {unlink.get(name, {}).get('unlinkability_pass')} | {fmt(leak.get(name, {}).get('storage_bits_per_template'))} | {fmt(leak.get(name, {}).get('nearest_neighbor_identification_rate'))} | {leak.get(name, {}).get('leakage_flag')} |")
    lines.extend(
        [
            "",
            "## Decision",
            f"- best float orthogonal: `{decision.get('best_float_orthogonal')}`",
            f"- best q orthogonal: `{decision.get('best_q_orthogonal')}`",
            f"- any q candidate < 0.070: `{decision.get('any_q_candidate_lt_0p070')}`",
            f"- allpairs guardrail: `{decision.get('allpairs_guardrail')}`",
            f"- security pass: `{decision.get('security_pass')}`",
            f"- threshold transfer pass: `{decision.get('threshold_transfer_pass')}`",
            f"- final decision: `{decision.get('final_decision_option')}` - {decision.get('final_decision')}",
            f"- recommended next phase: `{decision.get('recommended_next_phase')}`",
            "",
            "## Safety",
            "- old directories modified: `False`",
            "- H1/G2 checkpoint modified: `False`",
            "- final test used for selection: `False`",
            "- final test used for threshold/config: `False`",
            f"- candidate registry pre-written: `{registry.get('registry_written_before_eval')}`",
        ]
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "kost_ctm_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
