"""Week11F R1b-B Geometry-Locked diagnostic specification freeze.

This phase is intentionally no-training. It converts the Week11E R1b-A
failure localization result into a decision-complete R1b-B diagnostic spec for
a later Week11G execution pass.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK11C = BIO_ROOT / "newtry/KOST-CTM-Week11C-ConstrainedR1bSpec-v1"
WEEK11D = BIO_ROOT / "newtry/KOST-CTM-Week11D-R1ReplayR1bA-v1"
WEEK11E = BIO_ROOT / "newtry/KOST-CTM-Week11E-R1bAFailureLocalizationAudit-v1"

BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
R1BA_GAR = 0.4680989583333333
R1BA_FAR = 0.2091346153846154


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\", " db2")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week11F root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return _rel(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _resource_audit() -> dict[str, Any]:
    files = [
        _file_record(WEEK11E / "results/week11e_decision.json", "week11e_decision"),
        _file_record(WEEK11E / "results/r1ba_failure_layer_summary.json", "week11e_failure_layer_summary"),
        _file_record(WEEK11E / "reports/week11e_r1ba_failure_localization_report.md", "week11e_report"),
        _file_record(WEEK11C / "results/week11c_decision.json", "week11c_decision"),
        _file_record(WEEK11C / "results/r1b_b_loss_sampler_registry.json", "week11c_r1b_b_registry"),
        _file_record(WEEK11C / "results/r1b_metric_gate_registry.json", "week11c_metric_gate_registry"),
        _file_record(WEEK11D / "results/week11d_decision.json", "week11d_decision"),
        _file_record(WEEK11D / "results/r1ba_cv_eval_summary.json", "week11d_r1ba_summary"),
    ]
    week11e = _read_json(WEEK11E / "results/week11e_decision.json")
    week11c = _read_json(WEEK11C / "results/week11c_decision.json")
    week11d = _read_json(WEEK11D / "results/week11d_decision.json")
    payload = {
        "phase": "week11f_r1bb_geometry_locked_diagnostic_spec",
        "timestamp_utc": _now(),
        "training_run": False,
        "spec_freeze_only": True,
        "checkpoint_written": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "old_directories_modified": False,
        "external_download": False,
        "candidate_selection_uses_dev_only": True,
        "raw_biometric_bits_written": False,
        "protected_templates_written": False,
        "helper_metadata_written": False,
        "week11e_recommend_r1b_b_diagnostic_spec": bool(week11e.get("recommend_r1b_b_diagnostic_spec", False)),
        "week11e_allow_r1b_b_execution": bool(week11e.get("allow_r1b_b_execution", True)),
        "week11e_pairwise_geometry_drift_active": bool(week11e.get("pairwise_geometry_drift_active", False)),
        "week11e_r1ba_signal_grade": week11e.get("r1ba_signal_grade"),
        "week11c_pass": bool(week11c.get("week11c_pass", False)),
        "week11d_r1ba_signal_grade": week11d.get("r1ba_signal_grade"),
        "files": files,
    }
    payload["blocking_issue"] = (
        any((not f["found"]) and f["required"] for f in files)
        or not payload["week11c_pass"]
        or week11e.get("r1ba_signal_grade") != "fail"
        or not payload["week11e_recommend_r1b_b_diagnostic_spec"]
        or payload["week11e_allow_r1b_b_execution"]
        or not payload["week11e_pairwise_geometry_drift_active"]
    )
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11F resource audit failed")
    return payload


def _lineage_summary() -> dict[str, Any]:
    week11e = _read_json(WEEK11E / "results/week11e_decision.json")
    summary = _read_json(WEEK11E / "results/r1ba_failure_layer_summary.json")
    r1ba = _read_json(WEEK11D / "results/r1ba_cv_eval_summary.json")
    payload = {
        "phase": "week11f_r1bb_geometry_locked_diagnostic_spec",
        "input_phase": "week11e_r1ba_failure_localization_audit",
        "r0_baseline_GAR": BASELINE_GAR,
        "r0_baseline_FAR": BASELINE_FAR,
        "r1ba_failed_GAR": r1ba.get("holdout_GAR", R1BA_GAR),
        "r1ba_failed_FAR": r1ba.get("holdout_FAR", R1BA_FAR),
        "r1ba_signal_grade": week11e.get("r1ba_signal_grade"),
        "dominant_r1ba_failure_layer": week11e.get("dominant_r1ba_failure_layer"),
        "active_failure_flags": week11e.get("active_failure_flags", []),
        "pairwise_geometry_drift_active": week11e.get("pairwise_geometry_drift_active"),
        "chunk_level_collapse": week11e.get("chunk_level_collapse"),
        "broad_block_shift": week11e.get("broad_block_shift"),
        "prekey_hard_pool_misses_protected_risk": week11e.get("prekey_hard_pool_misses_protected_risk"),
        "false_accept_soft_hamming_delta_mean": summary.get("false_accept_soft_hamming_delta_mean"),
        "false_accept_rank_percentile_shift_mean": summary.get("false_accept_rank_percentile_shift_mean"),
        "spearman_rank_corr_mean": summary.get("spearman_rank_corr_mean"),
        "R1bB_is_mechanism_diagnostic_only": True,
        "R2_R3_R4_remain_locked": True,
    }
    _write_json(RESULTS / "week11e_lineage_summary.json", payload)
    return payload


def _candidate_registry() -> dict[str, Any]:
    payload = {
        "phase": "week11f_r1bb_geometry_locked_diagnostic_spec",
        "candidate": "R1b-B_Geometry_Locked_Stable_Code",
        "method_short_name": "GL-R1b",
        "status": "mechanism_diagnostic_spec_only",
        "not_full_RASH_KOST": True,
        "target_question": "If R1b does not disrupt R0/A2 impostor topology, does FAR fall while retaining some same-finger stability?",
        "model": {
            "input": "frozen A2 1024D",
            "head": "same Week11A StableHead",
            "init": "from_scratch",
            "warm_start_from_failed_R1_or_R1bA": False,
            "train_binary": "tanh(3.0 * logits)",
            "eval_binary": "sign(logits)",
            "steps_per_fold": 800,
            "primary_seed_rule": "20260524 + fold",
            "confirmatory_seed_rule": "20260525 + fold",
            "confirmatory_seed_allowed_only_if": "mechanism_positive_signal_passes",
            "optimizer": "AdamW",
            "lr": 2e-4,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "warmup_steps": 50,
            "schedule": "cosine_decay",
            "device": "CUDA if available; CPU fallback recorded",
        },
        "allowed_future_execution": "Week11G_R1bB_diagnostic_execution_only",
    }
    _write_json(RESULTS / "r1bb_candidate_registry.json", payload)
    return payload


def _loss_schedule_registry() -> dict[str, Any]:
    payload = {
        "candidate": "R1b-B_Geometry_Locked_Stable_Code",
        "loss_formula": (
            "L_B = lambda_same(t) * L_same + 0.80 L_imp_rand + "
            "0.50 L_RKD_distance + 0.20 L_RKD_angle + "
            "0.80 L_geom_imp_asymmetric + 0.03 L_q + 0.05 L_bal"
        ),
        "same_loss_schedule": {
            "no_extra_outer_same_multiplier": True,
            "piecewise": [
                {"step_start": 0, "step_end": 200, "lambda_same": 0.05},
                {"step_start": 200, "step_end": 500, "lambda_same": "linear 0.05 -> 0.35"},
                {"step_start": 500, "step_end": 800, "lambda_same": "linear 0.35 -> 0.70"},
            ],
            "purpose": "avoid early same-loss collapse observed in Week11E",
        },
        "fixed_weights": {
            "lambda_imp_rand": 0.80,
            "lambda_RKD_distance": 0.50,
            "lambda_RKD_angle": 0.20,
            "lambda_geom_imp_asymmetric": 0.80,
            "lambda_q": 0.03,
            "lambda_bal": 0.05,
        },
        "geometry_lock": {
            "default_metric": "normalized soft-Hamming distance",
            "larger_distance_means_less_similar": True,
            "delta": 0.02,
            "distance_form": "L_geom_imp = mean_imp max(0, d_R0(i,j) - d_R1b(i,j) - delta)^2",
            "distance_form_interpretation": "penalize only if R1b pulls an impostor pair closer than R0 by more than delta",
            "similarity_form_if_used": "L_geom_imp = mean_imp max(0, sim_R1b(i,j) - sim_R0(i,j) - delta)^2",
            "similarity_form_interpretation": "penalize only if R1b makes an impostor pair more similar than R0 by more than delta",
        },
        "rkd": {
            "distance_loss": "Huber",
            "angle_loss": "Huber",
            "teacher_relations": "train-fold R0/A2 pre-key relations only",
        },
    }
    _write_json(RESULTS / "r1bb_loss_schedule_registry.json", payload)
    return payload


def _relation_cache_registry() -> dict[str, Any]:
    payload = {
        "candidate": "R1b-B_Geometry_Locked_Stable_Code",
        "relation_cache_source": "train-fold only frozen R0 logits",
        "fallback_source": "frozen A2 embeddings",
        "pre_key_internal_relations_only": True,
        "teacher_branch": False,
        "trainable_teacher": False,
        "keyed_or_protected_block_ratio_as_teacher_target": False,
        "forbidden_sources": ["holdout", "DB1 final", "DB2", "protected-domain decoder outputs"],
        "allowed_relation_types": ["pairwise distance ranks", "RKD distance", "RKD angle", "impostor asymmetric geometry clamp"],
    }
    _write_json(RESULTS / "r1bb_relation_cache_registry.json", payload)
    return payload


def _sampler_registry() -> dict[str, Any]:
    payload = {
        "candidate": "R1b-B_Geometry_Locked_Stable_Code",
        "batch_plan": "16 anchor identities * (1 positive + 1 random impostor + 1 teacher-hard impostor + 1 teacher-easy impostor)",
        "teacher_hard_impostor": "train-fold R0/A2 top 10% similarity pool",
        "teacher_easy_impostor": "train-fold R0/A2 40-60% similarity quantile",
        "source_balanced_sampling": {
            "allowed": True,
            "role": "data_hygiene_only",
            "not_a_loss": True,
            "must_not_change_holdout_or_selection_set": True,
        },
        "diagnostic_labels_only_never_training_samples": [
            "Week11B false accepts",
            "Week11E false accepts",
            "DB1 final pairs",
        ],
        "not_allowed_in_v1": [
            "protected-domain hard sampler",
            "pseudo-erasure forward",
            "chunk-wise sampler objective",
            "block-level sampler objective",
        ],
    }
    _write_json(RESULTS / "r1bb_sampler_registry.json", payload)
    return payload


def _metric_gate_registry() -> dict[str, Any]:
    payload = {
        "baselines": {
            "R0_GAR": BASELINE_GAR,
            "R0_FAR": BASELINE_FAR,
            "R1bA_GAR": R1BA_GAR,
            "R1bA_FAR": R1BA_FAR,
        },
        "full_gate": {
            "purpose": "permits only R2 pre-registration discussion",
            "all_conditions_required": True,
            "GAR_min": 0.23,
            "FAR_max": 0.023,
            "wrong_key_GAR": 0.0,
            "primary_no_key_GAR": 0.0,
            "genuine_flip_reduction_vs_R0_min": 0.10,
            "impostor_flip_min": 0.45,
            "effective_rank_proxy_min": 24.0,
            "mean_abs_offdiag_bit_corr_max": 0.22,
            "worst_fold_FAR_max": 0.05,
            "impostor_block_accept_rate_delta_vs_R0_max": 0.02,
            "candidate_selection_uses_dev_only": True,
        },
        "mechanism_positive_gate": {
            "purpose": "geometry preserve worked, but not R2-ready",
            "FAR_relative_reduction_vs_R1bA_min": 0.50,
            "GAR_min": BASELINE_GAR,
            "impostor_flip_min": 0.44,
            "pairwise_geometry_drift": "decreases_vs_R1bA",
            "block_accept_delta": "decreases_vs_R1bA",
            "effective_rank_proxy_min": 22.0,
            "mean_abs_offdiag_bit_corr_max": 0.22,
            "wrong_key_no_key_not_degraded": True,
            "candidate_selection_uses_dev_only": True,
        },
        "diagnostics_required": [
            "GAR/FAR",
            "genuine flip reduction",
            "impostor flip",
            "effective rank proxy",
            "mean abs offdiag bit corr",
            "pairwise geometry drift",
            "R0/R1bB rank correlation",
            "false-accept R0 rank percentile",
            "block accept delta",
            "chunk distance <0.20 rate",
            "worst-fold FAR",
            "wrong-key/no-key GAR",
        ],
    }
    _write_json(RESULTS / "r1bb_metric_gate_registry.json", payload)
    return payload


def _execution_policy_registry() -> dict[str, Any]:
    payload = {
        "future_execution_phase": "Week11G_R1bB_Geometry_Locked_Diagnostic_Execution",
        "allow_week11g_r1bb_execution": True,
        "execution_order": [
            "R1 replay hard gate",
            "R1b-B only",
            "fixed 800-step evaluation",
            "full/mechanism/fail decision",
        ],
        "do_not_run_in_same_pass": [
            "R1b-A+B combination",
            "block-level surrogate",
            "chunk loss",
            "protected-domain hard sampler",
            "R2/R3/R4",
        ],
        "decision_policy": {
            "full_gate": "discuss R2 pre-registration only",
            "mechanism_positive_only": "consider future R1b-C block/chunk spec",
            "fail": "stop head-side line or move to paper pack",
        },
    }
    _write_json(RESULTS / "r1bb_execution_policy_registry.json", payload)
    return payload


def _forbidden_scope_registry() -> dict[str, Any]:
    payload = {
        "phase": "week11f_and_future_week11g_r1bb",
        "forbidden": [
            "protected-domain hard sampler",
            "pseudo-erasure forward",
            "chunk-wise loss",
            "block-level FAR surrogate",
            "source consistency loss",
            "DANN / domain adversarial loss",
            "local ridge/orientation branch",
            "ranking auxiliary",
            "dynamic stored mask",
            "helper metadata",
            "calibration module",
            "teacher branch",
            "external teacher asset",
            "DB2",
            "DB1 final training",
            "DB1 final selection",
            "DB1 final decision",
            "R2/R3/R4",
            "full RASH-KOST / MTSC-lite",
            "best-by-holdout checkpoint selection",
            "raw biometric bits output",
            "protected templates output",
        ],
        "diagnostic_only_allowed": [
            "DB1 final diagnostic replay in later execution reports",
            "chunk/block metrics as report-only diagnostics",
            "Week11B/Week11E false-accept labels as diagnostics",
        ],
    }
    _write_json(RESULTS / "r1bb_forbidden_scope_registry.json", payload)
    return payload


def _decision() -> dict[str, Any]:
    payload = {
        "phase": "week11f_r1bb_geometry_locked_diagnostic_spec",
        "week11f_pass": True,
        "training_run": False,
        "allow_week11g_r1bb_execution": True,
        "allow_r2_r3_r4": False,
        "allow_block_level_surrogate": False,
        "allow_chunk_loss": False,
        "allow_protected_domain_hard_sampler": False,
        "candidate_selection_uses_dev_only": True,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "old_directories_modified": False,
        "checkpoint_written": False,
        "raw_biometric_bits_written": False,
        "protected_templates_written": False,
        "helper_metadata_written": False,
        "R1bB_is_mechanism_diagnostic_only": True,
        "R1bB_not_full_RASH_KOST": True,
        "same_loss_schedule_uses_lambda_same_t_without_extra_outer_multiplier": True,
        "geometry_loss_direction_explicit_for_distance_and_similarity": True,
        "effective_rank_and_bit_corr_included_in_gates": True,
        "recommended_next_phase": "Week11G_R1bB_Geometry_Locked_Diagnostic_Execution",
    }
    _write_json(RESULTS / "week11f_decision.json", payload)
    return payload


def _report(
    resource: dict[str, Any],
    lineage: dict[str, Any],
    candidate: dict[str, Any],
    loss: dict[str, Any],
    gates: dict[str, Any],
    decision: dict[str, Any],
) -> None:
    text = f"""# Week11F R1b-B Geometry-Locked Diagnostic Spec Report

## Scope / Safety
- training_run: {decision['training_run']}
- spec_only: True
- candidate: {candidate['candidate']}
- method_short_name: {candidate['method_short_name']}
- DB2_accessed: {decision['DB2_accessed']}
- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}
- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}
- diagnostic_db1_final_used_for_decision: {decision['diagnostic_db1_final_used_for_decision']}
- candidate_selection_uses_dev_only: {decision['candidate_selection_uses_dev_only']}
- allow_r2_r3_r4: {decision['allow_r2_r3_r4']}
- allow_block_level_surrogate: {decision['allow_block_level_surrogate']}
- allow_chunk_loss: {decision['allow_chunk_loss']}
- allow_protected_domain_hard_sampler: {decision['allow_protected_domain_hard_sampler']}

## Lineage
- R0 baseline GAR/FAR: {BASELINE_GAR:.12f} / {BASELINE_FAR:.12f}
- R1b-A failed GAR/FAR: {lineage['r1ba_failed_GAR']:.12f} / {lineage['r1ba_failed_FAR']:.12f}
- Week11E dominant failure layer: {lineage['dominant_r1ba_failure_layer']}
- pairwise_geometry_drift_active: {lineage['pairwise_geometry_drift_active']}
- chunk_level_collapse: {lineage['chunk_level_collapse']}
- broad_block_shift: {lineage['broad_block_shift']}
- prekey_hard_pool_misses_protected_risk: {lineage['prekey_hard_pool_misses_protected_risk']}

## GL-R1b Fixed Spec
- input/head: frozen A2 1024D + same Week11A StableHead
- init: from scratch; no warm-start from failed R1/R1b-A
- train/eval binary: tanh(3.0 * logits) / sign(logits)
- budget: 800 steps per fold; seed = 20260524 + fold
- optimizer: AdamW, lr 2e-4, weight_decay 0.01, grad_clip 1.0

## Loss Schedule
- formula: `{loss['loss_formula']}`
- same loss schedule: lambda_same(t), with no extra outer same-loss multiplier
- geometry distance form: `{loss['geometry_lock']['distance_form']}`
- geometry similarity form: `{loss['geometry_lock']['similarity_form_if_used']}`
- delta: {loss['geometry_lock']['delta']}

## Gates
- full gate GAR/FAR: >= {gates['full_gate']['GAR_min']} / <= {gates['full_gate']['FAR_max']}
- full gate impostor flip: >= {gates['full_gate']['impostor_flip_min']}
- full gate effective rank proxy: >= {gates['full_gate']['effective_rank_proxy_min']}
- full gate mean abs offdiag bit corr: <= {gates['full_gate']['mean_abs_offdiag_bit_corr_max']}
- mechanism-positive FAR reduction vs R1b-A: >= {gates['mechanism_positive_gate']['FAR_relative_reduction_vs_R1bA_min']}
- mechanism-positive effective rank proxy: >= {gates['mechanism_positive_gate']['effective_rank_proxy_min']}

## Decision
- week11f_pass: {decision['week11f_pass']}
- allow_week11g_r1bb_execution: {decision['allow_week11g_r1bb_execution']}
- recommended_next_phase: {decision['recommended_next_phase']}
- R1b-B is a mechanism diagnostic only; it does not unlock R2/R3/R4.
- Chunk/block/protected-domain mechanisms remain diagnostic-only and are not part of R1b-B v1 training.
"""
    _write_text(REPORTS / "week11f_r1bb_geometry_locked_spec_report.md", text)


def run() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    resource = _resource_audit()
    lineage = _lineage_summary()
    candidate = _candidate_registry()
    loss = _loss_schedule_registry()
    _relation_cache_registry()
    _sampler_registry()
    gates = _metric_gate_registry()
    _execution_policy_registry()
    _forbidden_scope_registry()
    decision = _decision()
    _report(resource, lineage, candidate, loss, gates, decision)
    return decision

