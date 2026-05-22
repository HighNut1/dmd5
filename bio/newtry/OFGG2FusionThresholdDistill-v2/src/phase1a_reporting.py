from __future__ import annotations

from pathlib import Path
from typing import Any

from . import REPORTS_DIR


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def write_phase1a_report(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    error_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    decision: dict[str, Any],
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# OFGG2FusionThresholdDistill-v2 Phase1A Report",
        "",
        "> Phase1A is exploratory diagnostic. Any final deploy claim requires a later frozen single-candidate confirmatory run or a fresh held-out protocol.",
        "",
        "## Safety",
        f"- final_test_used_for_training: `{decision.get('final_test_used_for_training')}`",
        f"- final_test_used_for_matrix_selection: `{decision.get('final_test_used_for_matrix_selection')}`",
        f"- final_test_used_for_dev_selection: `{decision.get('final_test_used_for_dev_selection')}`",
        f"- registry_written_before_training: `{decision.get('registry_written_before_training')}`",
        "",
        "## Training Summary",
        "| candidate | scope | steps | lr | hard_k | lambda_hard | lambda_preserve | final_loss | grad_ok | selected_bit_flip_proxy | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for row in train_rows:
        lines.append(
            f"| {row.get('candidate','')} | {row.get('scope','')} | {row.get('steps','')} | {row.get('lr','')} | {row.get('hard_k','')} | {row.get('lambda_hard','')} | {row.get('lambda_preserve','')} | {fmt(row.get('final_loss'))} | {row.get('grad_ok','')} | {fmt(row.get('selected_bit_flip_proxy'))} | {row.get('status','')} |"
        )
    lines.extend(
        [
            "",
            "## Final Reference Evaluation",
            "| candidate | Final-D4 EER | full1024 | allpairs | unknown | revocation | deploy | bit_flip_vs_H1 | selected_bit_flip_vs_H1 | status |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---|",
        ]
    )
    for row in eval_rows:
        lines.append(
            f"| {row.get('candidate','')} | {fmt(row.get('Final-D4 EER'))} | {fmt(row.get('full1024'))} | {fmt(row.get('allpairs'))} | {fmt(row.get('unknown'))} | {fmt(row.get('revocation'))} | {row.get('deploy','')} | {fmt(row.get('bit_flip_vs_H1'))} | {fmt(row.get('selected_bit_flip_vs_H1'))} | {row.get('status','')} |"
        )
    lines.extend(
        [
            "",
            "## Paired Delta",
            "| candidate | delta_eer | win/tie/loss | bootstrap_ci | p_value | paired_delta_pass |",
            "|---|---:|---|---|---:|---|",
        ]
    )
    for row in paired_rows:
        ci = f"[{fmt(row.get('bootstrap_ci_low'))}, {fmt(row.get('bootstrap_ci_high'))}]"
        wtl = f"{row.get('win_count_vs_H1')}/{row.get('tie_count')}/{row.get('lose_count')}"
        lines.append(f"| {row.get('candidate','')} | {fmt(row.get('delta_final_d4_eer'))} | {wtl} | {ci} | {fmt(row.get('sign_test_p_value'))} | {row.get('paired_delta_pass')} |")
    lines.extend(
        [
            "",
            "## Error Transition",
            "| candidate | corrected_FA | new_FA | corrected_FR | new_FR | hard_genuine_tail_delta | hard_impostor_tail_delta | error_transition_pass |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in error_rows:
        lines.append(
            f"| {row.get('candidate','')} | {row.get('corrected_FA','')} | {row.get('new_FA','')} | {row.get('corrected_FR','')} | {row.get('new_FR','')} | {fmt(row.get('hard_genuine_tail_delta'))} | {fmt(row.get('hard_impostor_tail_delta'))} | {row.get('error_transition_pass')} |"
        )
    lines.extend(
        [
            "",
            "## Development Ranking",
            f"- dev_selected_candidate: `{decision.get('dev_selected_candidate')}`",
            f"- selection basis: `{decision.get('dev_selection_basis')}`",
            "- final_test_used_for_dev_selection: `False`",
            "",
            "## Decision",
            f"- reference_best_final_candidate: `{decision.get('reference_best_final_candidate')}`",
            f"- reference_best_final_d4_eer: `{decision.get('reference_best_final_d4_eer')}`",
            f"- exceeds_H1: `{decision.get('exceeds_H1')}`",
            f"- reference_best_flags: `{decision.get('reference_best_flags')}`",
            "",
        ]
    )
    path = REPORTS_DIR / "ofg_g2_fusion_threshold_distill_v2_phase1a_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

