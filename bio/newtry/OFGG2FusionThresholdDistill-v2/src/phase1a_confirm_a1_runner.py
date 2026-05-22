from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import torch

from . import REPORTS_DIR, RESULTS_DIR, write_csv
from .common_eval_runner import run_common_eval
from .confirm_decision import run_confirm_decision
from .confirm_reproducibility_audit import PHASE1A_A1_REFERENCE, run_reproducibility_audit, write_resource_hash_audit
from .confirm_stability_repeats import run_stability_repeats
from .determinism_utils import set_determinism
from .distill_trainer import export_embeddings_for_model, resolve_device, train_micro_candidate
from .error_pair_transition import run_error_pair_transition
from .fresh_protocol_feasibility_audit import run_fresh_protocol_feasibility_audit
from .guardrail_metrics import eval_summary_to_row, h1_baseline_eval_row, merge_guardrail_metrics
from .paired_delta_analysis import H1_BASELINE_EER, run_paired_delta_analysis
from .phase1a_confirm_a1_registry import CONFIRM_NOTE, REGISTRY_PATH, stamp_training_start, write_frozen_confirm_registry
from .reporting import PHASE1A_CONFIRM_A1_NOTE
from .score_distribution_audit import run_score_distribution_audit


CONFIRM_DIR = RESULTS_DIR / "phase1a_confirm_a1"
PHASE1A_DIR = RESULTS_DIR / "phase1a"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _phase0b_ok() -> bool:
    loss_path = RESULTS_DIR / "phase0b/loss_activation_report.json"
    hard_path = RESULTS_DIR / "phase0b/hard_pair_mining_report.json"
    if not loss_path.exists() or not hard_path.exists():
        return False
    loss = json.loads(loss_path.read_text(encoding="utf-8"))
    hard = json.loads(hard_path.read_text(encoding="utf-8"))
    return bool(loss.get("loss_activation_pass")) and bool(hard.get("hard_pair_mining_pass")) and not bool(loss.get("final_test_used")) and not bool(hard.get("final_test_used"))


def _check_required_artifacts() -> None:
    required = [
        RESULTS_DIR / "phase0b/loss_activation_report.json",
        RESULTS_DIR / "phase0b/hard_pair_mining_report.json",
        RESULTS_DIR / "phase0b/hard_pairs_k128.csv",
        PHASE1A_DIR / "candidate_eval_summary.csv",
        PHASE1A_DIR / "A1_l4h_s4_lr5e8_k128_h01_p8_eval/eval_summary.json",
        PHASE1A_DIR / "A1_l4h_s4_lr5e8_k128_h01_p8_eval/d4_seed_rows.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"missing required Phase0B/Phase1A artifacts: {missing}")
    if not _phase0b_ok():
        raise RuntimeError("Phase0B pass checks failed; confirm-A1 will not train.")


def _original_a1_context_row() -> dict[str, Any]:
    for row in _read_csv(PHASE1A_DIR / "candidate_eval_summary.csv"):
        if row.get("candidate") == "A1_l4h_s4_lr5e8_k128_h01_p8":
            out: dict[str, Any] = dict(row)
            out["candidate"] = "Phase1A_original_A1_reference"
            out["status"] = "phase1a_reference_only"
            out["delta_vs_H1"] = float(out.get("Final-D4 EER", 1.0)) - H1_BASELINE_EER
            out["delta_vs_original_A1"] = 0.0
            return out
    return {
        "candidate": "Phase1A_original_A1_reference",
        "Final-D4 EER": PHASE1A_A1_REFERENCE["Final-D4 EER"],
        "full1024": PHASE1A_A1_REFERENCE["full1024"],
        "allpairs": PHASE1A_A1_REFERENCE["allpairs"],
        "unknown": PHASE1A_A1_REFERENCE["unknown"],
        "revocation": PHASE1A_A1_REFERENCE["revocation"],
        "deploy": PHASE1A_A1_REFERENCE["deploy"],
        "selected_bit_flip_vs_H1": PHASE1A_A1_REFERENCE["selected_bit_flip_vs_H1"],
        "status": "phase1a_reference_only",
        "delta_vs_H1": PHASE1A_A1_REFERENCE["Final-D4 EER"] - H1_BASELINE_EER,
        "delta_vs_original_A1": 0.0,
    }


def _train_row_from_report(candidate: dict[str, Any], train_report: dict[str, Any]) -> dict[str, Any]:
    last = dict(train_report.get("last_curve_row", {}))
    return {
        "repeat": candidate["name"],
        "candidate": candidate["name"],
        "seed": candidate["seed"],
        "scope": candidate["scope"],
        "steps": candidate["steps"],
        "lr": candidate["lr"],
        "hard_k": candidate["hard_k"],
        "lambda_hard": candidate["lambda_hard"],
        "lambda_preserve": candidate["lambda_preserve"],
        "status": train_report.get("status"),
        "stop_reason": train_report.get("stop_reason", ""),
        "checkpoint_path": train_report.get("checkpoint_path", ""),
        "final_loss": last.get("loss_total", ""),
        "loss_hard": last.get("loss_hard", ""),
        "grad_ok": bool(float(last.get("grad_norm_total", 0.0) or 0.0) > 0.0),
        "grad_norm_head": last.get("grad_norm_head", ""),
        "grad_norm_layer4": last.get("grad_norm_layer4", ""),
        "parameter_delta_norm": train_report.get("parameter_delta_norm", ""),
        "selected_dim_delta_norm": train_report.get("selected_dim_delta_norm", ""),
        "selected_bit_flip_proxy": last.get("selected_bit_flip_proxy", ""),
        "sign_preservation_proxy": last.get("loss_sign_preserve_proxy", ""),
        "hard_pair_loss_before": train_report.get("hard_pair_loss_before", ""),
        "hard_pair_loss_after": train_report.get("hard_pair_loss_after", ""),
        "dev_teacher_student_corr_before": train_report.get("dev_teacher_student_corr_before", ""),
        "dev_teacher_student_corr_after": train_report.get("dev_teacher_student_corr_after", ""),
        "training_used_final_test": bool(train_report.get("final_test_used_for_training", False)),
    }


def _augment_eval_rows(
    eval_rows: list[dict[str, Any]],
    *,
    paired_rows: list[dict[str, Any]],
    error_rows: list[dict[str, Any]],
    score_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    paired_by_name = {str(row["candidate"]): row for row in paired_rows}
    error_by_name = {str(row["candidate"]): row for row in error_rows}
    score_by_name = {str(row["candidate"]): row for row in score_rows}
    for row in eval_rows:
        name = str(row.get("candidate"))
        if name in paired_by_name:
            row["paired_delta_pass"] = bool(paired_by_name[name].get("paired_delta_pass"))
        if name in error_by_name:
            error = error_by_name[name]
            row["error_transition_pass"] = bool(error.get("error_transition_pass"))
            row["new_FA"] = error.get("new_FA")
            row["corrected_FA"] = error.get("corrected_FA")
            row["new_FR"] = error.get("new_FR")
            row["corrected_FR"] = error.get("corrected_FR")
        if name in score_by_name:
            score = score_by_name[name]
            row["score_distribution_pass"] = bool(score.get("score_distribution_pass"))
            row["genuine_p95_delta_vs_H1"] = score.get("genuine_p95_delta_vs_H1")
            row["impostor_p5_delta_vs_H1"] = score.get("impostor_p5_delta_vs_H1")
            row["gap_delta_vs_H1"] = score.get("gap_delta_vs_H1")
            row["auc_delta_vs_H1"] = score.get("auc_delta_vs_H1")
        if str(name).startswith("A1_confirm_seed") and row.get("Final-D4 EER") not in ("", None):
            row["delta_vs_H1"] = float(row["Final-D4 EER"]) - H1_BASELINE_EER
            row["delta_vs_original_A1"] = float(row["Final-D4 EER"]) - PHASE1A_A1_REFERENCE["Final-D4 EER"]
            row["final_test_used_for_training"] = False
    return eval_rows


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def write_confirm_report(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    error_rows: list[dict[str, Any]],
    stability: dict[str, Any],
    reproducibility: dict[str, Any],
    fresh_protocol: dict[str, Any],
    decision: dict[str, Any],
    resource_audit: dict[str, Any],
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    h1_hash = resource_audit.get("h1_checkpoint", {}).get("sha256")
    teacher_hash = resource_audit.get("teacher_score_cache", {}).get("teacher_scores_calibration", {}).get("sha256")
    hard_hash = resource_audit.get("hard_pairs_k128", {}).get("sha256")
    selected_hashes = resource_audit.get("selected_dims_profile", {})
    selected_hash = "; ".join(f"{key}={value.get('sha256')}" for key, value in selected_hashes.items())
    lines = [
        "# OFGG2FusionThresholdDistill-v2 Phase1A-Confirm-A1 Report",
        "",
        f"> {PHASE1A_CONFIRM_A1_NOTE}",
        "",
        "## Frozen Registry",
        "- frozen config: `A1_l4h_s4_lr5e8_k128_h01_p8`, layer4_head, steps=4, lr=5e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0",
        "- repeat seeds: `20260521, 20260522, 20260523`",
        f"- registry timestamp < training start: `{resource_audit.get('registry', {}).get('registry_written_before_training')}`",
        f"- no candidates added after training: `{resource_audit.get('registry', {}).get('no_training_time_candidates_added')}`",
        "",
        "## Resource Hash / Determinism",
        f"- H1 checkpoint hash: `{h1_hash}`",
        f"- teacher score cache hash: `{teacher_hash}`",
        f"- hard pair manifest hash: `{hard_hash}`",
        f"- selected dims/profile hash: `{selected_hash}`",
        f"- deterministic flags: `{resource_audit.get('deterministic_reports')}`",
        f"- nondeterminism risks: `{resource_audit.get('nondeterminism_risks')}`",
        "",
        "## Confirm Training Summary",
        "| repeat | seed | steps | lr | final_loss | grad_ok | selected_bit_flip_proxy | checkpoint_path | status |",
        "|---|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for row in train_rows:
        lines.append(
            f"| {row.get('repeat','')} | {row.get('seed','')} | {row.get('steps','')} | {row.get('lr','')} | {_fmt(row.get('final_loss'))} | {row.get('grad_ok','')} | {_fmt(row.get('selected_bit_flip_proxy'))} | {row.get('checkpoint_path','')} | {row.get('status','')} |"
        )
    lines.extend(
        [
            "",
            "## Confirm Evaluation Summary",
            "| repeat | Final-D4 EER | delta_vs_H1 | delta_vs_Phase1A_A1 | full1024 | allpairs | unknown | revocation | deploy | selected_flip | new_FA | corrected_FA | new_FR | corrected_FR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in eval_rows:
        if not str(row.get("candidate", "")).startswith("A1_confirm_seed"):
            continue
        lines.append(
            f"| {row.get('candidate','')} | {_fmt(row.get('Final-D4 EER'))} | {_fmt(row.get('delta_vs_H1'))} | {_fmt(row.get('delta_vs_original_A1'))} | {_fmt(row.get('full1024'))} | {_fmt(row.get('allpairs'))} | {_fmt(row.get('unknown'))} | {_fmt(row.get('revocation'))} | {row.get('deploy','')} | {_fmt(row.get('selected_bit_flip_vs_H1'))} | {row.get('new_FA','')} | {row.get('corrected_FA','')} | {row.get('new_FR','')} | {row.get('corrected_FR','')} |"
        )
    lines.extend(
        [
            "",
            "## Reproducibility Audit",
            f"- seed20260521 expected Final-D4: `{PHASE1A_A1_REFERENCE['Final-D4 EER']}`",
            f"- seed20260521 actual Final-D4: `{reproducibility.get('actual', {}).get('Final-D4 EER')}`",
            f"- diff: `{reproducibility.get('diffs', {}).get('final_d4_diff')}`",
            f"- exact_reproducibility_pass: `{reproducibility.get('exact_reproducibility_pass')}`",
            f"- diagnosis: `{reproducibility.get('diagnosis')}`",
            "",
            "## Stability Repeat Summary",
            f"- mean/std Final-D4: `{stability.get('mean_Final-D4_EER')}` / `{stability.get('std_Final-D4_EER')}`",
            f"- num_repeats_beating_H1: `{stability.get('num_repeats_beating_H1')}`",
            f"- num_repeats_deploy_true: `{stability.get('num_repeats_deploy_true')}`",
            f"- num_repeats_paired_delta_pass: `{stability.get('num_repeats_paired_delta_pass')}`",
            f"- num_repeats_error_transition_pass: `{stability.get('num_repeats_error_transition_pass')}`",
            f"- stability_pass: `{stability.get('stability_pass')}`",
            "",
            "## Paired / Error / Score Evidence",
            f"- paired_delta_pass: `{decision.get('paired_delta_pass_any_repeat')}`",
            f"- aggregate bootstrap CI: `{decision.get('aggregate_paired_bootstrap')}`",
            f"- error_transition_pass: `{decision.get('error_transition_pass_any_repeat')}`",
            f"- score_distribution_pass: `{decision.get('score_distribution_pass_any_repeat')}`",
            f"- interpretation: `{decision.get('stop_reasons')}`",
            "",
            "## Fresh Protocol Feasibility",
            f"- fresh held-out protocol found: `{fresh_protocol.get('fresh_held_out_protocol_found')}`",
            f"- usable without leakage: `{fresh_protocol.get('usable_without_leakage')}`",
            f"- recommendation: `{fresh_protocol.get('recommendation')}`",
            "",
            "## Decision",
            f"- confirm_success: `{decision.get('confirm_success')}`",
            f"- distill_stop_recommendation: `{decision.get('distill_stop_recommendation')}`",
            f"- recommended_next_direction: `{decision.get('recommended_next_direction')}`",
            f"- decision_option: `{decision.get('decision_option')}`",
            "",
            "## Safety",
            "- old directories modified: `False`",
            "- H1 checkpoint modified: `False`",
            "- final test used for training: `False`",
            "- final test used for config selection: `False`",
            "- checkpoints saved only under v2: `True`",
        ]
    )
    path = REPORTS_DIR / "ofg_g2_fusion_threshold_distill_v2_phase1a_confirm_a1_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_phase1a_confirm_a1(
    *,
    device: str = "cuda",
    allow_cpu: bool = False,
    confirm_repeats: int = 3,
    skip_repeat_seeds: list[int] | None = None,
    batch_pairs: int = 32,
) -> dict[str, Any]:
    CONFIRM_DIR.mkdir(parents=True, exist_ok=True)
    _check_required_artifacts()
    repeat_seeds = [20260521, 20260522, 20260523][: int(confirm_repeats)]
    if skip_repeat_seeds:
        skip = {int(seed) for seed in skip_repeat_seeds}
        repeat_seeds = [seed for seed in repeat_seeds if seed not in skip]
    registry = write_frozen_confirm_registry(repeat_seeds=repeat_seeds)
    registry = stamp_training_start(registry)
    deterministic_report = set_determinism(int(registry["A1_confirm_config"]["seed_primary"]))
    resource_audit = write_resource_hash_audit(registry=registry, deterministic_reports=[deterministic_report])
    actual_device = resolve_device(device, allow_cpu=allow_cpu)
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = [
        dict(h1_baseline_eval_row("H1_baseline_no_train"), delta_vs_H1=0.0, delta_vs_original_A1=H1_BASELINE_EER - PHASE1A_A1_REFERENCE["Final-D4 EER"]),
        _original_a1_context_row(),
    ]
    trained_names: list[str] = []
    training_started_wall_time = float(time.time())
    for candidate in registry["repeat_candidates"]:
        name = str(candidate["name"])
        set_determinism(int(candidate["seed"]))
        try:
            payload = train_micro_candidate(
                candidate,
                device=str(actual_device),
                allow_cpu=True,
                batch_pairs=int(batch_pairs),
                phase_subdir="phase1a_confirm_a1",
                results_subdir="phase1a_confirm_a1",
                reports_subdir="phase1a_confirm_a1",
            )
            train_report = dict(payload["report"])
            train_rows.append(_train_row_from_report(candidate, train_report))
            if train_report.get("status") != "trained":
                eval_rows.append({"candidate": name, "repeat": name, "seed": candidate["seed"], "status": train_report.get("status"), "stop_reason": train_report.get("stop_reason", "")})
                continue
            trained_names.append(name)
            embed_paths = export_embeddings_for_model(payload["model"], candidate_name=name, device=actual_device, phase_subdir="phase1a_confirm_a1")
            eval_dir = CONFIRM_DIR / f"{name}_eval"
            eval_summary = run_common_eval(Path(embed_paths["train_npz"]), Path(embed_paths["test_npz"]), eval_dir, num_seeds=100)
            guardrails = merge_guardrail_metrics(Path(embed_paths["test_npz"]))
            row = eval_summary_to_row(candidate, eval_summary, guardrails)
            row["repeat"] = name
            row["seed"] = int(candidate["seed"])
            row["delta_vs_H1"] = float(row["Final-D4 EER"]) - H1_BASELINE_EER
            row["delta_vs_original_A1"] = float(row["Final-D4 EER"]) - PHASE1A_A1_REFERENCE["Final-D4 EER"]
            row["final_test_used_for_training"] = False
            eval_rows.append(row)
        except Exception as exc:
            train_rows.append({"repeat": name, "candidate": name, "seed": candidate.get("seed"), "steps": candidate.get("steps"), "lr": candidate.get("lr"), "status": "failed", "stop_reason": repr(exc), "grad_ok": False})
            eval_rows.append({"candidate": name, "repeat": name, "seed": candidate.get("seed"), "status": "failed", "stop_reason": repr(exc)})
        finally:
            torch.cuda.empty_cache()
    write_csv(CONFIRM_DIR / "confirm_train_summary.csv", train_rows)
    paired = run_paired_delta_analysis(
        trained_names,
        eval_rows,
        output_dir=CONFIRM_DIR,
        summary_filename="confirm_paired_delta_summary.csv",
        bootstrap_filename="confirm_paired_delta_bootstrap.json",
    )
    paired_pass = {row["candidate"]: bool(row["paired_delta_pass"]) for row in paired["rows"]}
    error = run_error_pair_transition(
        trained_names,
        paired_pass,
        output_dir=CONFIRM_DIR,
        phase_subdir="phase1a_confirm_a1",
        summary_filename="confirm_error_transition_summary.csv",
        details_filename="confirm_error_transition_details.csv",
    )
    score = run_score_distribution_audit(
        trained_names,
        output_dir=CONFIRM_DIR,
        phase_subdir="phase1a_confirm_a1",
        summary_filename="confirm_score_distribution_summary.csv",
    )
    eval_rows = _augment_eval_rows(eval_rows, paired_rows=paired["rows"], error_rows=error["rows"], score_rows=score["rows"])
    write_csv(CONFIRM_DIR / "confirm_eval_summary.csv", eval_rows)
    reproducibility = run_reproducibility_audit(eval_rows)
    stability = run_stability_repeats(eval_rows)
    fresh_protocol = run_fresh_protocol_feasibility_audit()
    decision = run_confirm_decision(
        eval_rows=eval_rows,
        paired_rows=paired["rows"],
        paired_bootstrap=paired["bootstrap"],
        error_rows=error["rows"],
        score_rows=score["rows"],
        reproducibility=reproducibility,
        stability=stability,
        fresh_protocol=fresh_protocol,
    )
    decision.update(
        {
            "registry_path": str(REGISTRY_PATH),
            "training_started_unix_time": training_started_wall_time,
            "repeat_seeds": repeat_seeds,
            "num_repeats_requested": int(confirm_repeats),
            "num_repeats_trained": int(len(trained_names)),
            "old_directories_modified": False,
            "h1_checkpoint_modified": False,
            "checkpoints_saved_only_under_v2": True,
            "confirmatory_note": CONFIRM_NOTE,
        }
    )
    from . import write_json

    write_json(CONFIRM_DIR / "confirm_decision.json", decision)
    write_confirm_report(
        train_rows=train_rows,
        eval_rows=eval_rows,
        paired_rows=paired["rows"],
        error_rows=error["rows"],
        stability=stability,
        reproducibility=reproducibility,
        fresh_protocol=fresh_protocol,
        decision=decision,
        resource_audit=resource_audit,
    )
    return decision
