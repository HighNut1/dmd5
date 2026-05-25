"""Week11C constrained R1b specification freeze.

This phase is no-training. It turns the Week11B R1 failure attribution into a
decision-complete R1b-A/R1b-B registry for later Week11D execution.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK10E = BIO_ROOT / "newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1"
WEEK11A = BIO_ROOT / "newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1"
WEEK11B = BIO_ROOT / "newtry/KOST-CTM-Week11B-R1FailureAttributionAudit-v1"
RESEARCH_REPORT = BIO_ROOT / "other/文献学习/deep-research-report (2).md"

BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
R1_FAR = 0.19150641025641027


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
        raise RuntimeError(f"refusing to write outside Week11C root: {path}") from exc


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
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _resource_audit() -> dict[str, Any]:
    files = [
        _file_record(WEEK11B / "results/week11b_decision.json", "week11b_decision"),
        _file_record(WEEK11B / "results/literature_triage_matrix.csv", "week11b_literature_triage_matrix"),
        _file_record(WEEK11B / "reports/week11b_r1_failure_attribution_report.md", "week11b_attribution_report"),
        _file_record(WEEK11A / "results/r1_cv_eval_summary.json", "week11a_r1_summary"),
        _file_record(WEEK11A / "results/r0_replay_summary.json", "week11a_r0_summary"),
        _file_record(WEEK10E / "results/r0_r1_registry.json", "week10e_r0_r1_registry"),
        _file_record(WEEK10E / "results/conditional_trigger_registry.json", "week10e_conditional_registry"),
        _file_record(RESEARCH_REPORT, "r1b_research_report"),
    ]
    week11b = _read_json(WEEK11B / "results/week11b_decision.json")
    r1 = _read_json(WEEK11A / "results/r1_cv_eval_summary.json")
    payload = {
        "phase": "week11c_constrained_r1b_spec",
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
        "week11b_allow_r1b_design": bool(week11b.get("allow_r1b_design", False)),
        "week11b_r1_signal_grade": week11b.get("r1_signal_grade"),
        "week11b_candidate_pass": week11b.get("candidate_pass"),
        "week11a_r1_holdout_FAR": r1.get("holdout_FAR"),
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files)
        or not bool(week11b.get("allow_r1b_design", False))
        or week11b.get("r1_signal_grade") != "fail"
        or bool(week11b.get("allow_week11b_r2", True))
        or bool(week11b.get("allow_week11b_r3_r4", True)),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11C resource audit failed")
    return payload


def _lineage_summary() -> dict[str, Any]:
    week11b = _read_json(WEEK11B / "results/week11b_decision.json")
    r1 = _read_json(WEEK11A / "results/r1_cv_eval_summary.json")
    r0 = _read_json(WEEK11A / "results/r0_replay_summary.json")
    payload = {
        "phase": "week11c_constrained_r1b_spec",
        "input_phase": "week11b_r1_failure_attribution_audit",
        "r0_baseline_GAR": BASELINE_GAR,
        "r0_baseline_FAR": BASELINE_FAR,
        "week11a_r0_rebuilt_GAR": r0.get("holdout_GAR"),
        "week11a_r0_rebuilt_FAR": r0.get("holdout_FAR"),
        "week11a_r1_GAR": r1.get("holdout_GAR"),
        "week11a_r1_FAR": r1.get("holdout_FAR"),
        "week11a_r1_genuine_flip_reduction": r1.get("holdout_genuine_flip_relative_reduction"),
        "week11a_r1_impostor_flip": r1.get("holdout_impostor_flip"),
        "week11b_dominant_failure_mode": week11b.get("dominant_failure_mode"),
        "week11b_active_failure_modes": week11b.get("active_failure_modes", []),
        "week11b_allowed_r1b_changes": week11b.get("r1b_allowed_scope", {}).get("allowed_changes", []),
        "week11b_forbidden_changes": week11b.get("r1b_allowed_scope", {}).get("forbidden_changes", []),
        "R1b_is_allowed_only_as_constrained_repair": True,
        "R2_R3_R4_remain_locked": True,
    }
    _write_json(RESULTS / "week11b_lineage_summary.json", payload)
    return payload


def _candidate_registry() -> dict[str, Any]:
    payload = {
        "phase": "week11c_constrained_r1b_spec",
        "candidate_count": 2,
        "first_pass_candidates": ["R1b-A_Impostor_Guarded", "R1b-B_Geometry_Preserved"],
        "execution_priority": [
            "Week11D-0_R1_REPLAY_HARD_GATE",
            "Week11D-A_R1b-A_Impostor_Guarded",
            "Week11D-B_R1b-B_Geometry_Preserved_conditional",
        ],
        "R1b-A_Impostor_Guarded": {
            "priority": "first_line_repair",
            "target_failure_modes": [
                "same_loss_overdominance",
                "hard_negative_concentration",
                "bit_collapse_or_high_correlation",
            ],
            "allowed_change_scope": "head_side_loss_and_train_fold_sampler_only",
            "default_execute_in_week11d": True,
        },
        "R1b-B_Geometry_Preserved": {
            "priority": "conditional_second_line_or_mechanism_diagnostic",
            "target_failure_modes": [
                "a2_geometry_drift",
                "impostor_ranking_collapse",
                "block_level_mismatch_residual",
            ],
            "allowed_change_scope": "head_side_loss_and_train_fold_relation_cache_only",
            "default_execute_in_week11d": False,
        },
        "A_plus_B": {
            "allowed_first_pass": False,
            "future_only_after_single_candidate_signal": True,
        },
        "block_level_surrogate": {
            "allowed_first_pass": False,
            "future_trigger": "A_or_B_improves_bit_geometry_but_FAR_remains_high",
        },
    }
    _write_json(RESULTS / "r1b_candidate_registry.json", payload)
    return payload


def _r1b_a_registry() -> dict[str, Any]:
    payload = {
        "candidate": "R1b-A_Impostor_Guarded",
        "priority": "first_line_repair",
        "architecture": {
            "input": "frozen A2 1024D",
            "head": "same as Week11A StableHead",
            "train_binary": "tanh(beta * logits)",
            "beta": 3.0,
            "eval_binary": "sign(logits)",
            "init": "from_scratch",
            "warm_start_from_failed_R1": False,
        },
        "training_defaults_for_week11d": {
            "steps_per_fold": 800,
            "primary_seed_rule": "20260524 + fold",
            "confirmatory_seed_rule": "20260525 + fold",
            "confirmatory_seed_allowed_only_if": "provisional_signal_passes",
            "optimizer": "AdamW",
            "lr": 3e-4,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "warmup_steps": 50,
            "schedule": "cosine_decay_to_3e-5",
        },
        "loss": {
            "formula": "L_A = 0.60 L_same + 1.00 L_imp_rand + 1.50 L_imp_hard + 0.05 L_bal + 0.20 L_var + 0.10 L_cov + 0.03 L_q + 0.10 L_A2_sample",
            "weights": {
                "lambda_same": 0.60,
                "lambda_imp_rand": 1.00,
                "lambda_imp_hard": 1.50,
                "lambda_bal": 0.05,
                "lambda_var": 0.20,
                "lambda_cov": 0.10,
                "lambda_q": 0.03,
                "lambda_A2_sample": 0.10,
            },
            "hard_focal_gamma": 2.0,
            "variance_floor_s0": 0.60,
            "impostor_margin_per_fold": "clip(Q10(R0 train impostor soft-Hamming), 0.42, 0.48)",
        },
        "sampler": {
            "hard_impostor_pool_source": "train-fold only frozen R0 pre-key similarity",
            "hard_pool_per_anchor": "top min(20, max(1, ceil(10% available impostor partners)))",
            "hard_pool_limited_rule": "if fewer than 3 impostor partners exist for anchor, mark hard_pool_limited and sample random impostor instead",
            "source_balanced_quota": "same-source / cross-source balanced when available",
            "endpoint_identity_hard_impostor_share_cap_per_epoch": 0.15,
            "endpoint_quota_is_hard_rule": True,
            "forbidden_training_sources": [
                "holdout",
                "DB1 final",
                "DB2",
                "Week11B false-accept pairs",
            ],
        },
        "allowed_in_week11d_first_pass": True,
    }
    _write_json(RESULTS / "r1b_a_loss_sampler_registry.json", payload)
    return payload


def _r1b_b_registry() -> dict[str, Any]:
    payload = {
        "candidate": "R1b-B_Geometry_Preserved",
        "priority": "conditional_second_line_or_mechanism_diagnostic",
        "allowed_only_if": [
            "A reaches provisional signal but fails full gate",
            "A reduces FAR by >=50% vs R1 but A2 geometry drift or block mismatch remains active",
            "A has no signal but B is explicitly labeled mechanism diagnostic, not go/no-go candidate",
        ],
        "architecture": {
            "input": "frozen A2 1024D",
            "head": "same as Week11A StableHead",
            "evaluator": "same as Week11A",
            "init": "from_scratch",
            "warm_start_from_failed_R1": False,
        },
        "training_defaults_for_week11d": {
            "steps_per_fold": 800,
            "primary_seed_rule": "20260524 + fold",
            "confirmatory_seed_rule": "20260525 + fold",
            "confirmatory_seed_allowed_only_if": "provisional_signal_passes",
            "lr": 2e-4,
        },
        "teacher_relation_cache": {
            "source": "train-fold only frozen R0 logits",
            "fallback": "frozen A2 embeddings",
            "trainable_teacher_branch": False,
            "keyed_or_protected_block_ratio_as_teacher_target": False,
            "pre_key_internal_relations_only": True,
        },
        "loss": {
            "formula": "L_B = 0.70 L_same + 0.80 L_imp_rand + 0.50 L_RKD_distance + 0.20 L_RKD_angle + 0.80 L_geom_imp_asymmetric + 0.03 L_q + 0.05 L_bal",
            "weights": {
                "lambda_same": 0.70,
                "lambda_imp_rand": 0.80,
                "lambda_RKD_distance": 0.50,
                "lambda_RKD_angle": 0.20,
                "lambda_geom_imp_asymmetric": 0.80,
                "lambda_q": 0.03,
                "lambda_bal": 0.05,
            },
            "RKD_distance_angle_loss": "Huber",
            "geom_clamp_delta_d": 0.02,
        },
        "sampler": {
            "teacher_hard_impostor": "train-fold R0/A2 top 10% similarity pool",
            "teacher_easy_impostor": "train-fold R0/A2 40-60% similarity quantile",
            "batch_plan": "16 anchor identities * (1 positive + 1 hard impostor + 1 easy impostor)",
            "source_balanced_quota": "data hygiene only",
            "source_loss": False,
        },
        "default_execute_in_week11d": False,
    }
    _write_json(RESULTS / "r1b_b_loss_sampler_registry.json", payload)
    return payload


def _metric_gate_registry() -> dict[str, Any]:
    payload = {
        "full_gate": {
            "GAR_min": 0.23,
            "FAR_max": 0.023,
            "wrong_key_GAR": 0.0,
            "primary_no_key_GAR": 0.0,
            "genuine_flip_reduction_vs_R0_min": 0.10,
            "impostor_flip_min": 0.45,
            "effective_rank_proxy_min": 24.0,
            "mean_abs_offdiag_bit_corr_max": 0.22,
            "impostor_block_accept_rate_delta_vs_R0_max": 0.02,
            "worst_fold_FAR_max": 0.05,
            "candidate_selection_uses_dev_only": True,
            "all_conditions_required": True,
        },
        "provisional_signal_gate": {
            "FAR_relative_reduction_vs_R1_min": 0.50,
            "GAR_min": BASELINE_GAR,
            "impostor_flip_min": 0.44,
            "effective_rank_proxy_min": 22.0,
            "wrong_key_no_key_not_degraded": True,
            "candidate_selection_uses_dev_only": True,
            "purpose": "allow confirmatory seed or conditional R1b-B execution",
        },
        "baselines": {
            "R0_GAR": BASELINE_GAR,
            "R0_FAR": BASELINE_FAR,
            "R1_FAR": R1_FAR,
        },
    }
    _write_json(RESULTS / "r1b_metric_gate_registry.json", payload)
    return payload


def _execution_order_registry() -> dict[str, Any]:
    payload = {
        "week11d_order": [
            "R1 replay hard gate",
            "R1b-A Impostor-Guarded",
            "R1b-B Geometry-Preserved only if conditional trigger passes",
        ],
        "rules": {
            "A_full_gate_passed": "may plan R2 pre-registration; B optional as mechanism control",
            "A_provisional_only": "run B",
            "A_FAR_drops_50pct_but_geometry_or_block_residual": "run B",
            "A_no_signal": "do not run B unless explicitly labeled mechanism diagnostic",
            "B_full_gate_passed": "may plan R2 pre-registration",
            "A_B_both_fail": "stop current R1b training line or move to paper pack",
            "block_level_surrogate": "future spec only if A/B improve bit/geometry but FAR remains high",
            "A_plus_B": "future spec only after A or B alone shows signal; not first-pass",
        },
        "allow_week11d_r1_replay": True,
        "allow_week11d_r1b_a": True,
        "allow_week11d_r1b_b": "conditional_after_R1b_A",
        "allow_week11d_a_plus_b": False,
        "allow_block_level_surrogate": False,
        "allow_r2_r3_r4": False,
    }
    _write_json(RESULTS / "r1b_execution_order_registry.json", payload)
    return payload


def _forbidden_scope_registry() -> dict[str, Any]:
    forbidden = [
        "R2/R3/R4",
        "full RASH-KOST / MTSC-lite",
        "teacher branch",
        "external teacher asset",
        "DB2",
        "DB1 final training/selection/decision",
        "source consistency loss / DANN",
        "local ridge/orientation branch",
        "ranking auxiliary",
        "dynamic stored mask",
        "helper metadata",
        "calibration module",
        "best-by-holdout checkpoint selection",
        "raw biometric bits / protected templates output",
    ]
    payload = {
        "forbidden_scope": forbidden,
        "DB1_final_allowed_role": "diagnostic-only replay in later execution reports",
        "DB1_final_affects_gates": False,
        "Week11B_false_accept_pairs_role": "diagnostic_only_not_training_data",
        "candidate_selection_uses_dev_only": True,
        "old_directories_read_only": True,
    }
    _write_json(RESULTS / "r1b_forbidden_scope_registry.json", payload)
    return payload


def _decision() -> dict[str, Any]:
    decision = {
        "phase": "week11c_constrained_r1b_spec",
        "week11c_pass": True,
        "training_run": False,
        "allow_week11d_r1_replay": True,
        "allow_week11d_r1b_a": True,
        "allow_week11d_r1b_b": "conditional_after_R1b_A",
        "allow_week11d_a_plus_b": False,
        "allow_block_level_surrogate": False,
        "allow_r2_r3_r4": False,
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
        "r1b_a_first_line": True,
        "r1b_b_default_mandatory": False,
        "week11b_r1_remains_fail": True,
    }
    _write_json(RESULTS / "week11c_decision.json", decision)
    return decision


def _write_report(decision: dict[str, Any], lineage: dict[str, Any]) -> None:
    lines = [
        "# Week11C Constrained R1b Spec Report",
        "",
        "## Scope / Safety",
        "- training_run: False",
        "- spec_freeze_only: True",
        f"- DB2_accessed: {decision['DB2_accessed']}",
        f"- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}",
        f"- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}",
        f"- diagnostic_db1_final_used_for_decision: {decision['diagnostic_db1_final_used_for_decision']}",
        f"- candidate_selection_uses_dev_only: {decision['candidate_selection_uses_dev_only']}",
        "- R2/R3/R4 are not unlocked.",
        "",
        "## Lineage",
        f"- R0 GAR/FAR: {_fmt(lineage['r0_baseline_GAR'])} / {_fmt(lineage['r0_baseline_FAR'])}",
        f"- Week11A R1 GAR/FAR: {_fmt(lineage['week11a_r1_GAR'])} / {_fmt(lineage['week11a_r1_FAR'])}",
        f"- Week11B dominant failure mode: {lineage['week11b_dominant_failure_mode']}",
        f"- Week11B active modes: `{json.dumps(lineage['week11b_active_failure_modes'])}`",
        "",
        "## Frozen Candidates",
        "- R1b-A Impostor-Guarded: first-line repair.",
        "- R1b-B Geometry-Preserved: conditional second-line / mechanism diagnostic only.",
        "- A+B: disabled for first-pass.",
        "- block-level surrogate: disabled for first-pass.",
        "",
        "## Execution Permissions",
        f"- allow_week11d_r1_replay: {decision['allow_week11d_r1_replay']}",
        f"- allow_week11d_r1b_a: {decision['allow_week11d_r1b_a']}",
        f"- allow_week11d_r1b_b: {decision['allow_week11d_r1b_b']}",
        f"- allow_week11d_a_plus_b: {decision['allow_week11d_a_plus_b']}",
        f"- allow_block_level_surrogate: {decision['allow_block_level_surrogate']}",
        f"- allow_r2_r3_r4: {decision['allow_r2_r3_r4']}",
        "",
        "## Gate Summary",
        "- Full gate: GAR >= 0.23, FAR <= 0.023, wrong/no-key = 0, genuine flip reduction >= 10%, impostor flip >= 0.45, effective rank >= 24, bit corr <= 0.22, block accept-rate delta <= +0.02, worst-fold FAR <= 0.05.",
        "- Provisional gate: FAR reduction vs R1 >= 50%, GAR >= R0, impostor flip >= 0.44, effective rank >= 22, wrong/no-key not degraded.",
        "",
        "## Notes",
        "- Week11B false-accept pairs are diagnostic-only and must not be used as R1b training data.",
        "- Hard pools and teacher caches must be train-fold only.",
        "- DB1 final may appear only as diagnostic-only replay in later execution reports.",
    ]
    path = REPORTS / "week11c_constrained_r1b_spec_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    _resource_audit()
    lineage = _lineage_summary()
    _candidate_registry()
    _r1b_a_registry()
    _r1b_b_registry()
    _metric_gate_registry()
    _execution_order_registry()
    _forbidden_scope_registry()
    decision = _decision()
    _write_report(decision, lineage)
    return decision


if __name__ == "__main__":
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))

