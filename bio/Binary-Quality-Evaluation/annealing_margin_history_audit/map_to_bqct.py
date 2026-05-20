from __future__ import annotations

from pathlib import Path
from typing import Any

from annealing_history_utils import RESULTS_DIR, read_csv_rows, write_csv_rows


FIELDNAMES = [
    "old_component",
    "old_objective",
    "operates_on",
    "related_bqct_dimension",
    "related_bqct_metric",
    "expected_positive_effect",
    "possible_negative_effect",
    "why_previous_eval_may_be_incomplete",
    "reuse_priority",
]


def build_mapping_rows() -> list[dict[str, Any]]:
    loss_rows = read_csv_rows(RESULTS_DIR / "annealing_loss_inventory.csv")
    summary_rows = read_csv_rows(RESULTS_DIR / "annealing_result_summary.csv")
    inventory_rows = read_csv_rows(RESULTS_DIR / "annealing_experiment_inventory.csv")

    found_losses = {row["loss_name"] for row in loss_rows}
    found_experiments = {row["experiment_name"] for row in inventory_rows}
    rows: list[dict[str, Any]] = []

    if "prebinary_margin_loss" in found_losses:
        rows.append(
            {
                "old_component": "prebinary_margin_loss",
                "old_objective": "Push z_prebinary away from zero before tanh/sign.",
                "operates_on": "z_prebinary",
                "related_bqct_dimension": "Binarization confidence",
                "related_bqct_metric": "near_zero_ratio_010|abs_z_mean|selected_bit_near_zero_ratio_010",
                "expected_positive_effect": "Can directly reduce boundary-near logits and make sign decisions more stable.",
                "possible_negative_effect": "If over-weighted it can over-harden logits too early and damage authentication or balance.",
                "why_previous_eval_may_be_incomplete": "Old search mostly tracked selection_score and near_zero_ratio, but not bit_flip, unknown-key security, selected-bit quality or deploy guardrails.",
                "reuse_priority": "high",
            }
        )

    if "zero_margin_penalty" in found_losses:
        rows.append(
            {
                "old_component": "zero_margin_penalty",
                "old_objective": "Penalize small-magnitude soft bits so hash outputs stay away from zero.",
                "operates_on": "hash_code=tanh(beta*z_prebinary)",
                "related_bqct_dimension": "Binarization confidence|Binary stability",
                "related_bqct_metric": "near_zero_ratio_010|genuine_flip_mean",
                "expected_positive_effect": "Can lower near-zero soft bits and reduce easy flip regions.",
                "possible_negative_effect": "Because it acts after tanh(beta z), beta itself can dominate the effect and the loss may not directly improve z_prebinary sign margins.",
                "why_previous_eval_may_be_incomplete": "Old evaluation did not separate tanh saturation from true prebinary margin improvement, and it lacked BQ-CT security/stability guardrails.",
                "reuse_priority": "medium",
            }
        )

    if "inter_margin_loss" in found_losses:
        rows.append(
            {
                "old_component": "inter_margin_loss",
                "old_objective": "Increase inter-class center separation in hash space.",
                "operates_on": "class_centers derived from hash_code",
                "related_bqct_dimension": "Authentication discriminability",
                "related_bqct_metric": "impostor_p5|stolen_key_eer",
                "expected_positive_effect": "May improve impostor separation and reduce stolen-key EER in some regimes.",
                "possible_negative_effect": "Does not directly target selected-bit quality or protected-template security, and may destabilize balance when pushed too hard.",
                "why_previous_eval_may_be_incomplete": "Old search labeled regimes like inactive_e5/e5_too_weak but did not measure selected-bit quality gap, weighted Hamming gap or unknown/revocation guardrails.",
                "reuse_priority": "medium",
            }
        )

    if "decorrelation_loss" in found_losses:
        rows.append(
            {
                "old_component": "decorrelation_loss",
                "old_objective": "Reduce off-diagonal covariance between bits.",
                "operates_on": "hash_code=tanh(beta*z_prebinary)",
                "related_bqct_dimension": "Bit information quality",
                "related_bqct_metric": "bit_entropy_mean|effective_bit_count|bit_balance_deviation_mean",
                "expected_positive_effect": "Can lower redundancy and improve code diversity.",
                "possible_negative_effect": "May perturb stable bits and does not guarantee better selected-bit quality or authentication.",
                "why_previous_eval_may_be_incomplete": "Old logs reported decorrelation magnitude and bit_balance_abs_mean, but not downstream BQ-CT stability/security tradeoffs.",
                "reuse_priority": "medium",
            }
        )

    if "intra_class_consistency_loss" in found_losses:
        rows.append(
            {
                "old_component": "intra_class_consistency_loss",
                "old_objective": "Pull same-class samples closer in hash space.",
                "operates_on": "hash_code=tanh(beta*z_prebinary)",
                "related_bqct_dimension": "Binary stability|Authentication discriminability",
                "related_bqct_metric": "genuine_flip_mean|genuine_p95",
                "expected_positive_effect": "May reduce within-class variance and hard genuine tails.",
                "possible_negative_effect": "Can restrict optimization space or trade away impostor separation if not paired with stronger global evaluation.",
                "why_previous_eval_may_be_incomplete": "Old evaluation kept raw/CTM EER but did not connect that compactness to bit_flip, selected-bit drift or unknown-key risk.",
                "reuse_priority": "medium",
            }
        )

    if "stage_annealing_v1" in found_experiments or "stage_annealing_v2" in found_experiments:
        rows.append(
            {
                "old_component": "stage_wise_beta_schedule",
                "old_objective": "Anneal tanh hardness in stages instead of a single abrupt beta ramp.",
                "operates_on": "beta schedule over hash_code=tanh(beta*z_prebinary)",
                "related_bqct_dimension": "Binarization confidence|Binary stability",
                "related_bqct_metric": "near_zero_ratio_010|genuine_flip_mean",
                "expected_positive_effect": "Provides a controllable hardening path and exposes near-zero dynamics during training.",
                "possible_negative_effect": "Can still over-harden late and worsen balance or generalization if checkpoint selection only watches a narrow proxy.",
                "why_previous_eval_may_be_incomplete": "Older stage-annealing selection favored selection_score and near_zero without full BQ-CT guardrails.",
                "reuse_priority": "high",
            }
        )

    if "stage_margin_decorr_search_v1" in found_experiments:
        rows.append(
            {
                "old_component": "stage_margin_decorr_search_v1",
                "old_objective": "Search prebinary_margin + alpha_4 + alpha_5 around a stage-wise annealing backbone.",
                "operates_on": "z_prebinary and hash_code proxies",
                "related_bqct_dimension": "Binarization confidence|Bit information quality",
                "related_bqct_metric": "near_zero_ratio_010|bit_entropy_mean",
                "expected_positive_effect": "Already approximates a BQ-CT-aware scan because it tracks near_zero and regularizer balance.",
                "possible_negative_effect": "The chosen best setting still judged success without unknown/revocation/bit_flip/selected-bit metrics, so it can miss unsafe or low-quality hardening regimes.",
                "why_previous_eval_may_be_incomplete": "Search summary explicitly ranks by selection_score and hardness/decorr regime rather than full BQ-CT deployment criteria.",
                "reuse_priority": "high",
            }
        )

    if "inter_margin_search_v1" in found_experiments or "intra_outer_sweep_v1" in found_experiments:
        rows.append(
            {
                "old_component": "inter_margin_search_framework",
                "old_objective": "Sweep inter_margin and alpha_5 to study class-separation regularization.",
                "operates_on": "hash-space class centers",
                "related_bqct_dimension": "Authentication discriminability",
                "related_bqct_metric": "impostor_p5|stolen_key_eer",
                "expected_positive_effect": "Provides a reusable search scaffold for class-separation hyperparameters.",
                "possible_negative_effect": "Old regimes like inactive_e5 or e5_dominates show that the loss can be numerically active without helping deploy-quality CTM behavior.",
                "why_previous_eval_may_be_incomplete": "Search ranked loss proxies and center distances, not protected-template security or selected-bit compatibility.",
                "reuse_priority": "medium",
            }
        )

    for row in summary_rows:
        experiment_name = row["experiment_name"]
        if experiment_name in {"zero_margin_v1", "stage_annealing_v1", "stage_annealing_v2", "stage_margin_decorr_v1", "stage_margin_decorr_v2", "intra_outer_v1"}:
            rows.append(
                {
                    "old_component": experiment_name,
                    "old_objective": "Old annealing-era experiment with partial raw/CTM evaluation.",
                    "operates_on": "experiment-level pipeline",
                    "related_bqct_dimension": "Final decision",
                    "related_bqct_metric": "safe_feasible|deploy_feasible",
                    "expected_positive_effect": "Supplies historical evidence on whether margin/annealing changed raw EER or CTM EER at all.",
                    "possible_negative_effect": "Historical EER gains or losses cannot answer the BQ-CT question by themselves when overlap, bit_flip, revocation and selected-bit metrics are absent.",
                    "why_previous_eval_may_be_incomplete": row["conclusion_from_old_result"],
                    "reuse_priority": "medium" if "stage_margin_decorr" in experiment_name else "low",
                }
            )

    return rows


def write_mapping_rows(output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = build_mapping_rows()
    out_path = Path(output_path) if output_path is not None else RESULTS_DIR / "annealing_to_bqct_mapping.csv"
    write_csv_rows(out_path, rows, FIELDNAMES)
    return rows


def main() -> None:
    write_mapping_rows()


if __name__ == "__main__":
    main()
