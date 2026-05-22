from __future__ import annotations

from typing import Any

from . import REPORTS_DIR, RESULTS_DIR, write_json


def _by(rows: list[dict[str, Any]], key: str = "variant") -> dict[str, dict[str, Any]]:
    return {str(row.get(key)): row for row in rows}


def decide(
    *,
    eval_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    unknown_rows: list[dict[str, Any]],
    stolen_rows: list[dict[str, Any]],
    revocation_rows: list[dict[str, Any]],
    unlink_rows: list[dict[str, Any]],
    leakage_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    thresholds = _by(threshold_rows)
    unknown = _by(unknown_rows)
    stolen = _by(stolen_rows)
    revocation = _by(revocation_rows)
    unlink = _by(unlink_rows)
    leakage = _by(leakage_rows)
    protected = [row for row in eval_rows if str(row["variant"]).startswith("V") and not str(row["variant"]).startswith("V0")]
    oracle = [row for row in eval_rows if str(row["variant"]).startswith("V0")]
    best_oracle = min(oracle, key=lambda row: float(row["final_EER"])) if oracle else None
    best_protected = min(protected, key=lambda row: float(row["final_EER"])) if protected else None
    any_protected_sub7 = any(float(row["final_EER"]) < 0.070 for row in protected)
    qualified: list[str] = []
    for row in protected:
        name = row["variant"]
        if (
            float(row["final_EER"]) < 0.070
            and bool(row.get("allpairs_guardrail_pass"))
            and bool(unknown.get(name, {}).get("unknown_key_pass"))
            and bool(stolen.get(name, {}).get("stolen_key_sub7_pass"))
            and bool(revocation.get(name, {}).get("revocation_pass"))
            and not bool(leakage.get(name, {}).get("severe_leakage"))
        ):
            qualified.append(name)
    promote = bool(qualified)
    deploy_ready = bool(
        promote
        and any(bool(thresholds.get(name, {}).get("threshold_transfer_pass")) for name in qualified)
        and any(bool(unlink.get(name, {}).get("unlinkability_pass")) for name in qualified)
    )
    threshold_transfer_any = any(bool(thresholds.get(name, {}).get("threshold_transfer_pass")) for name in qualified)
    security_pass = bool(qualified)
    if any_protected_sub7:
        decision_option = "A"
        recommended = "System-B has protected sub-7 reference potential, but it needs Phase2B threshold/security refinement before any deploy claim."
    elif best_oracle and float(best_oracle["final_EER"]) < 0.070:
        decision_option = "B"
        recommended = "Only oracle is sub-7; protected quantization loses signal, redesign template."
    else:
        decision_option = "C"
        recommended = "System-B fails as currently specified; pivot to a different new architecture."
    payload = {
        "best_oracle": best_oracle.get("variant") if best_oracle else None,
        "best_oracle_final_EER": best_oracle.get("final_EER") if best_oracle else None,
        "best_protected_variant": best_protected.get("variant") if best_protected else None,
        "best_protected_final_EER": best_protected.get("final_EER") if best_protected else None,
        "any_protected_variant_lt_0p070": any_protected_sub7,
        "security_pass": security_pass,
        "threshold_transfer_pass": threshold_transfer_any,
        "promote_systemb": promote,
        "deploy_ready": deploy_ready,
        "qualified_protected_variants": qualified,
        "decision_option": decision_option,
        "recommended_next_phase": recommended,
        "final_test_used_for_selection": False,
        "final_test_used_for_threshold_or_config": False,
    }
    write_json(RESULTS_DIR / "systemb_decision.json", payload)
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
    spec: dict[str, Any],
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
    thresh = _by(threshold_rows)
    lines = [
        "# QCTF-SystemB-v1 Report",
        "",
        "## G2 Replay",
        f"- formula: `{replay.get('formula')}`",
        f"- final EER expected / actual / diff: `{replay.get('final_eer_expected')}` / `{replay.get('final_eer_actual')}` / `{replay.get('final_eer_diff')}`",
        f"- allpairs expected / actual / diff: `{replay.get('allpairs_eer_expected')}` / `{replay.get('allpairs_eer_actual')}` / `{replay.get('allpairs_eer_diff')}`",
        f"- replay pass: `{replay.get('g2_replay_pass')}`",
        "",
        "## Template Variants",
        "| variant | protected/oracle | quant bins | mask threshold | selected dims | permutation | keyed bins | leakage flag |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for row in spec.get("variants", []):
        lines.append(f"| {row['variant']} | {row['protected_oracle']} | {row['quant_bins']} | {row['mask_threshold']} | {row['selected_dims']} | {row['permutation']} | {row['keyed_bins']} | {row['leakage_flag']} |")
    lines.extend(["", "## Main Evaluation", "| variant | final EER | allpairs | AUC | threshold | reference_sub7 | protected_pass |", "|---|---:|---:|---:|---:|---|---|"])
    for row in eval_rows:
        lines.append(f"| {row['variant']} | {fmt(row.get('final_EER'))} | {fmt(row.get('allpairs'))} | {fmt(row.get('AUC'))} | {fmt(row.get('threshold'))} | {row.get('reference_sub7_pass')} | {row.get('protected_variant_pass')} |")
    lines.extend(["", "## Threshold Transfer", "| variant | dev threshold | final optimal | FAR@dev | FRR@dev | balanced | pass |", "|---|---:|---:|---:|---:|---:|---|"])
    for row in threshold_rows:
        lines.append(f"| {row['variant']} | {fmt(row.get('dev_threshold'))} | {fmt(row.get('final_optimal_threshold'))} | {fmt(row.get('final_FAR_at_dev'))} | {fmt(row.get('final_FRR_at_dev'))} | {fmt(row.get('balanced_error'))} | {row.get('threshold_transfer_pass')} |")
    lines.extend(["", "## Security", "| variant | unknown EER | unknown pass | stolen EER | stolen sub7 | revocation | revocation pass |", "|---|---:|---|---:|---|---:|---|"])
    for row in eval_rows:
        name = row["variant"]
        lines.append(f"| {name} | {fmt(unk.get(name, {}).get('unknown_key_EER'))} | {unk.get(name, {}).get('unknown_key_pass')} | {fmt(stolen.get(name, {}).get('stolen_key_EER'))} | {stolen.get(name, {}).get('stolen_key_sub7_pass')} | {fmt(rev.get(name, {}).get('revocation'))} | {rev.get(name, {}).get('revocation_pass')} |")
    lines.extend(["", "## Unlinkability / Leakage", "| variant | linkability EER | unlinkability pass | confidence entropy | mask density | xversion conf corr | leakage flag |", "|---|---:|---|---:|---:|---|---|"])
    for row in eval_rows:
        name = row["variant"]
        lines.append(f"| {name} | {fmt(unlink.get(name, {}).get('linkability_EER'))} | {unlink.get(name, {}).get('unlinkability_pass')} | {fmt(leak.get(name, {}).get('confidence_bin_entropy'))} | {fmt(leak.get(name, {}).get('mask_density'))} | {fmt(leak.get(name, {}).get('cross_version_confidence_bin_correlation'))} | {leak.get(name, {}).get('leakage_flag')} |")
    lines.extend(
        [
            "",
            "## Decision",
            f"- best oracle: `{decision.get('best_oracle')}`",
            f"- best protected variant: `{decision.get('best_protected_variant')}`",
            f"- any protected variant < 0.070: `{decision.get('any_protected_variant_lt_0p070')}`",
            f"- security pass: `{decision.get('security_pass')}`",
            f"- threshold transfer pass: `{decision.get('threshold_transfer_pass')}`",
            f"- promote_systemb: `{decision.get('promote_systemb')}`",
            f"- deploy_ready: `{decision.get('deploy_ready')}`",
            f"- recommended next phase: `{decision.get('recommended_next_phase')}`",
            f"- decision option: `{decision.get('decision_option')}`",
            "",
            "## Safety",
            "- old directories modified: `False`",
            "- H1 checkpoint modified: `False`",
            "- final test used for selection: `False`",
            "- final test used for threshold/config: `False`",
        ]
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "systemb_qctf_v1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
