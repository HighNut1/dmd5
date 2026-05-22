from __future__ import annotations

from pathlib import Path
from typing import Any

from . import REPORTS_DIR
from .smoke_checks import blocking_issues


RECOMMENDED_NEXT_MATRIX = [
    {
        "name": "head-only",
        "steps": [2, 4, 8],
        "lr": [1e-7, 5e-8],
        "loss_weights": {"lambda_reg": 1.0, "lambda_boundary": 0.1, "lambda_hard": 0.2},
        "preserve_weight": "strong",
    },
    {
        "name": "layer4+head",
        "steps": [2, 4, 8, 12],
        "lr": [5e-8, 1e-8],
        "loss_weights": {"lambda_reg": 1.0, "lambda_boundary": [0.05, 0.1], "lambda_hard": [0.1, 0.2]},
        "preserve_weight": "strong",
    },
]


FUTURE_EVALS = [
    "100-seed Final-D4 EER",
    "full1024 EER",
    "allpairs EER",
    "overlap proxy",
    "unknown-key EER",
    "revocation",
    "bit_flip_vs_H1",
    "selected_bit_flip_vs_H1",
    "new_FA_count / corrected_FA_count",
]


SUCCESS_CRITERIA = [
    "100-seed Final-D4 EER < 0.070",
    "unknown-key <= 0.001",
    "revocation >= 0.396",
    "full1024/allpairs/overlap no worse than H1/Final-D4 guardrails",
    "final test not used for selection",
]


PHASE1A_CONFIRM_A1_NOTE = (
    "Phase1A-Confirm-A1 is a frozen single-config confirmatory diagnostic after Phase1A exploratory "
    "final-reference results. Because final reference results have already been observed, any formal deploy "
    "claim still requires a later frozen single-candidate confirmatory protocol or fresh held-out protocol."
)


def make_smoke_report(
    summary: dict[str, Any],
    *,
    audit: dict[str, Any],
    threshold_report: dict[str, Any],
    loss_report: dict[str, Any],
    trainer_report: dict[str, Any],
    evaluator_report: dict[str, Any],
    files_written: list[str],
) -> str:
    h1 = audit["groups"]["h1_real_model"]
    g2 = audit["groups"]["g2_fusion_teacher"]
    pairs = audit["groups"]["pair_tables"]
    tt = audit["groups"]["threshold_transfer"]
    common = audit["groups"]["common_evaluator"]
    diffs = threshold_report.get("diffs", {})
    splits = threshold_report.get("splits", {})
    final = splits.get("final_test", {})
    allpairs = splits.get("final_allpairs", {})
    frozen = threshold_report.get("frozen_threshold_recheck", [{}])[0]
    issues = blocking_issues(summary)
    lines = [
        "# OFGG2FusionThresholdDistill-v2 Smoke Report",
        "",
        "## 1. Files Created",
        *[f"- `{path}`" for path in files_written],
        "",
        "## 2. Resource Audit",
        f"- H1 checkpoint: `{h1['h1_checkpoint']['found']}` {h1['h1_checkpoint']['path']}",
        f"- H1 embeddings: train=`{h1['h1_train_embeddings']['found']}`, test=`{h1['h1_test_embeddings']['found']}`",
        f"- G2 teacher resources: script=`{g2['g2_script']['found']}`, grid=`{g2['g2_grid']['found']}`, selected=`{g2['g2_selected_config']['found']}`, final_eval=`{g2['g2_final_eval']['found']}`",
        f"- pair tables: calibration=`{pairs['pairs_calibration']['found']}`, validation=`{pairs['pairs_validation']['found']}`, final_test=`{pairs['pairs_final_test']['found']}`",
        f"- threshold transfer resources: report=`{tt['threshold_report']['found']}`, frozen_eval=`{tt['final_frozen_eval']['found']}`, candidates=`{tt['threshold_candidates']['found']}`, script=`{tt['threshold_script']['found']}`",
        f"- common evaluator: `{common['common_evaluator']['found']}` {common['common_evaluator']['path']}",
        "",
        "## 3. Teacher Reconstruction",
        f"- formula: `{summary['teacher_formula']}`",
        f"- final EER expected / actual / diff: `{summary['teacher_final_eer_expected']}` / `{final.get('EER')}` / `{diffs.get('final_eer_diff')}`",
        f"- allpairs expected / actual / diff: `{summary['teacher_allpairs_eer_expected']}` / `{allpairs.get('EER')}` / `{diffs.get('final_allpairs_eer_diff')}`",
        f"- calibration threshold: `{summary.get('frozen_threshold')}`",
        f"- final optimal threshold: `{summary.get('final_optimal_threshold')}`",
        f"- frozen final FAR / FRR: `{frozen.get('FAR_at_threshold')}` / `{frozen.get('FRR_at_threshold')}`",
        f"- threshold failure reproduced: `{summary['threshold_failure_reproduced']}`",
        "",
        "## 4. Loss Smoke",
        f"- teacher_score_regression_loss: `{loss_report.get('loss_reg')}`",
        f"- boundary_margin_loss: `{loss_report.get('loss_boundary')}`",
        f"- hard_pair_loss: `{loss_report.get('loss_hard')}`",
        f"- finite: `{loss_report.get('finite')}`",
        f"- development-only: `{loss_report.get('development_only')}`",
        f"- final-test-used-for-loss: `{loss_report.get('final_test_used_for_loss')}`",
        "",
        "## 5. Trainer Scaffold",
        f"- H1 loaded: `{trainer_report.get('model_loaded')}`",
        f"- trainable params head-only: `{trainer_report.get('trainable_param_count_head_only')}`",
        f"- trainable params layer4+head: `{trainer_report.get('trainable_param_count_layer4_head')}`",
        f"- one batch forward: `{trainer_report.get('one_batch_forward_ok')}`",
        f"- one batch loss: `{trainer_report.get('one_batch_loss_finite')}` loss=`{trainer_report.get('one_batch_loss')}`",
        f"- checkpoint saved: `{trainer_report.get('checkpoint_saved')}`",
        "",
        "## 6. Evaluator Scaffold",
        f"- common evaluator readable: `{evaluator_report.get('common_evaluator_readable')}`",
        f"- future output dirs: embeddings=`{evaluator_report.get('future_embedding_dir')}`, eval=`{evaluator_report.get('future_eval_dir')}`",
        f"- no full eval run: `{evaluator_report.get('no_full_eval_run')}`",
        "",
        "## 7. Decision",
        f"- ready_for_training: `{summary['ready_for_training']}`",
        f"- blocking issues: `{issues if issues else []}`",
        "- recommended next training matrix:",
        "  - head-only: steps 2/4/8, lr 1e-7 or 5e-8, lambda_reg=1.0, lambda_boundary=0.1, lambda_hard=0.2, preserve_weight=strong",
        "  - layer4+head: steps 2/4/8/12, lr 5e-8 or 1e-8, lambda_reg=1.0, lambda_boundary=0.05/0.1, lambda_hard=0.1/0.2, preserve_weight=strong",
        f"- future evals: `{', '.join(FUTURE_EVALS)}`",
        f"- success criteria: `{'; '.join(SUCCESS_CRITERIA)}`",
        "",
        "## 8. Safety",
        f"- old directories modified: `{summary['old_directories_modified']}`",
        f"- training started: `{summary['training_started']}`",
        f"- final test used for selection/training: `{summary['final_test_used_for_training']}`",
        "- files written:",
        *[f"  - `{path}`" for path in files_written],
        "",
    ]
    return "\n".join(lines)


def write_smoke_report(*args: Any, **kwargs: Any) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "ofg_g2_fusion_threshold_distill_v2_smoke_report.md"
    path.write_text(make_smoke_report(*args, **kwargs), encoding="utf-8")
    return path


def write_phase0b_report(
    *,
    probe_report: dict[str, Any],
    hard_report: dict[str, Any],
    loss_report: dict[str, Any],
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    k64 = hard_report.get("by_k", {}).get("k64", {})
    k128 = hard_report.get("by_k", {}).get("k128", {})
    k256 = hard_report.get("by_k", {}).get("k256", {})
    lines = [
        "# OFGG2FusionThresholdDistill-v2 Phase0B Report",
        "",
        "## Student Score Probe",
        f"- calibration pairs: `{probe_report.get('num_calibration_pairs')}`",
        f"- validation pairs: `{probe_report.get('num_validation_pairs')}`",
        f"- teacher score direction: `{probe_report.get('teacher_score_direction')}`",
        f"- student score direction: `{probe_report.get('student_score_direction')}`",
        f"- Pearson/Spearman: `{probe_report.get('teacher_student_soft_pearson')}` / `{probe_report.get('teacher_student_soft_spearman')}`",
        f"- final_test_used: `{probe_report.get('final_test_used')}`",
        "",
        "## Hard Pair Mining",
        f"- k64 genuine/impostor: `{k64.get('num_hard_genuine')}` / `{k64.get('num_hard_impostor')}`",
        f"- k128 genuine/impostor: `{k128.get('num_hard_genuine')}` / `{k128.get('num_hard_impostor')}`",
        f"- k256 genuine/impostor: `{k256.get('num_hard_genuine')}` / `{k256.get('num_hard_impostor')}`",
        f"- hard_pair_mining_pass: `{hard_report.get('hard_pair_mining_pass')}`",
        f"- final_test_used: `{hard_report.get('final_test_used')}`",
        "",
        "## Loss Activation",
        f"- loss_reg: `{loss_report.get('loss_reg')}`",
        f"- loss_boundary_threshold: `{loss_report.get('loss_boundary_threshold')}`",
        f"- loss_boundary_percentile: `{loss_report.get('loss_boundary_percentile')}`",
        f"- loss_hard: `{loss_report.get('loss_hard')}`",
        f"- loss_preserve: `{loss_report.get('loss_preserve')}`",
        f"- total_loss: `{loss_report.get('total_loss')}`",
        f"- grad_norm_head: `{loss_report.get('grad_norm_head')}`",
        f"- grad_norm_layer4: `{loss_report.get('grad_norm_layer4')}`",
        f"- loss_activation_pass: `{loss_report.get('loss_activation_pass')}`",
        f"- final_test_used: `{loss_report.get('final_test_used')}`",
        "",
    ]
    path = REPORTS_DIR / "ofg_g2_fusion_threshold_distill_v2_phase0b_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
