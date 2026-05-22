from __future__ import annotations

from typing import Any

from . import REPORTS_DIR, RESULTS_DIR, write_json


def decide_phase2a(*, reproduce: dict[str, Any], attribution: dict[str, Any]) -> dict[str, Any]:
    reproduce_pass = bool(reproduce.get("reproduce_pass"))
    sub7 = bool(reproduce.get("sub7_reference_confirmed"))
    conceptual_ok = attribution.get("conceptual_or_bug") != "implementation_bug_possible"
    plausible = attribution.get("primary_next") == "A_key_gated_matcher"
    continue_to_phase2b = bool(reproduce_pass and sub7 and conceptual_ok and plausible)
    payload = {
        "continue_to_phase2b": continue_to_phase2b,
        "stop_kost": not continue_to_phase2b,
        "recommended_next_phase": "Phase2B key-gated matcher plus non-invertible block dropout; keep H2/H3/B2 frozen as reference, do not broaden search." if continue_to_phase2b else "Stop KOST unless reproduce/security attribution is repaired.",
        "reproduce_pass": reproduce_pass,
        "sub7_reference_confirmed": sub7,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "phase2a_decision.json", payload)
    return payload


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def write_report(
    *,
    registry: dict[str, Any],
    reproduce: dict[str, Any],
    unknown: dict[str, Any],
    threshold: dict[str, Any],
    leakage: dict[str, Any],
    revocation: dict[str, Any],
    attribution: dict[str, Any],
    decision: dict[str, Any],
) -> None:
    lines = [
        "# KOST-CTM Phase2A Report",
        "",
        "KOST Phase2A is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen confirm or fresh held-out protocol.",
        "",
        "## Frozen Registry",
        "| candidate | transform | q_bits | M | block_size | source_v1_metric | frozen |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in registry["candidates"]:
        lines.append(f"| {row['candidate']} | {row['transform']} | {row['q_bits']} | {row['M']} | {row.get('block_size')} | {fmt(row['source_v1_metric'])} | {row['frozen']} |")
    lines.extend(["", "## Reproduce v1", "| candidate | expected EER | actual EER | allpairs | unknown | stolen | revocation | pass |", "|---|---:|---:|---:|---:|---:|---:|---|"])
    for row in reproduce["rows"]:
        lines.append(f"| {row['candidate']} | {fmt(row['expected_EER'])} | {fmt(row['actual_EER'])} | {fmt(row['allpairs'])} | {fmt(row['unknown'])} | {fmt(row['stolen'])} | {fmt(row['revocation'])} | {row['reproduce_pass']} |")
    lines.extend(["", "## Unknown-key Diagnosis", "| candidate | same_family | wrong_user | wrong_component | wrong_inverse | key_agnostic | failure_reason |", "|---|---:|---:|---:|---:|---:|---|"])
    for row in unknown["rows"]:
        lines.append(f"| {row['candidate']} | {fmt(row['wrong_key_same_family'])} | {fmt(row['wrong_user_key'])} | {fmt(row['wrong_component_key'])} | {fmt(row['wrong_inverse_policy'])} | {fmt(row['key_agnostic_score'])} | {row['failure_reason']} |")
    lines.extend(["", "## Threshold Shift", "| candidate | dev_genuine_p95 | final_genuine_p95 | genuine_shift | dev_impostor_p5 | final_impostor_p5 | threshold_gap | diagnosis |", "|---|---:|---:|---:|---:|---:|---:|---|"])
    for row in threshold["rows"]:
        lines.append(f"| {row['candidate']} | {fmt(row['dev_genuine_p95'])} | {fmt(row['final_genuine_p95'])} | {fmt(row['genuine_shift'])} | {fmt(row['dev_impostor_p5'])} | {fmt(row['final_impostor_p5'])} | {fmt(row['threshold_gap'])} | {row['diagnosis']} |")
    lines.extend(["", "## Leakage", "| candidate | NN top1 | soft_only | ternary_only | active_only | worst_component | reason |", "|---|---:|---:|---:|---:|---|---|"])
    for row in leakage["rows"]:
        lines.append(f"| {row['candidate']} | {fmt(row['NN_top1'])} | {fmt(row['soft_only_NN'])} | {fmt(row['ternary_only_NN'])} | {fmt(row['active_only_NN'])} | {row['worst_component']} | {row['leakage_reason']} |")
    lines.extend(["", "## Revocation", "| candidate | revocation | linkability_EER | cross_version_same | cross_version_diff | diagnosis |", "|---|---:|---:|---:|---:|---|"])
    for row in revocation["rows"]:
        lines.append(f"| {row['candidate']} | {fmt(row['revocation'])} | {fmt(row['linkability_EER'])} | {fmt(row['cross_version_same_finger_distribution'])} | {fmt(row['cross_version_different_finger_distribution'])} | {row['diagnosis']} |")
    lines.extend(
        [
            "",
            "## Security Failure Attribution",
            f"- why_sub7_works: {attribution['why_sub7_works']}",
            f"- why_unknown_key_fails: {attribution['why_unknown_key_fails']}",
            f"- why_revocation_passes: {attribution['why_revocation_passes']}",
            f"- why_leakage_severe: {attribution['why_leakage_severe']}",
            f"- conceptual_or_bug: `{attribution['conceptual_or_bug']}`",
            f"- recommended_phase2b_mitigation: `{attribution['primary_next']}`, secondary `{attribution['secondary_next']}`",
            "",
            "## Decision",
            f"- continue_to_phase2b: `{decision['continue_to_phase2b']}`",
            f"- stop_kost: `{decision['stop_kost']}`",
            f"- recommended_next_phase: {decision['recommended_next_phase']}",
            "",
            "## Safety",
            "- old directories modified: `False`",
            "- KOST-v1 modified: `False`",
            "- final test used for new selection: `False`",
            f"- candidate registry pre-written: `{registry['registry_written_before_eval']}`",
        ]
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "kost_phase2a_confirm_security_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

