from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from . import RESULTS_DIR, write_csv, write_json
from .common_eval_runner import run_common_eval
from .distill_trainer import export_embeddings_for_model, resolve_device, train_micro_candidate
from .error_pair_transition import run_error_pair_transition
from .guardrail_metrics import eval_summary_to_row, h1_baseline_eval_row, merge_guardrail_metrics
from .paired_delta_analysis import H1_BASELINE_EER, run_paired_delta_analysis
from .phase1a_candidate_registry import load_phase1a_registry, write_phase1a_registry
from .phase1a_reporting import write_phase1a_report
from .score_distribution_audit import run_score_distribution_audit
from .stability_bootstrap import run_dev_ranking


PHASE1A_DIR = RESULTS_DIR / "phase1a"


def phase0b_passed() -> tuple[bool, dict[str, Any], dict[str, Any]]:
    loss_path = RESULTS_DIR / "phase0b/loss_activation_report.json"
    hard_path = RESULTS_DIR / "phase0b/hard_pair_mining_report.json"
    if not loss_path.exists() or not hard_path.exists():
        return False, {}, {}
    loss = json.loads(loss_path.read_text(encoding="utf-8"))
    hard = json.loads(hard_path.read_text(encoding="utf-8"))
    ok = bool(loss.get("loss_activation_pass")) and bool(hard.get("hard_pair_mining_pass")) and not bool(loss.get("final_test_used")) and not bool(hard.get("final_test_used"))
    return ok, loss, hard


def phase1_success_flags(row: dict[str, Any]) -> dict[str, bool]:
    deploy = bool(row.get("deploy"))
    final_eer = float(row.get("Final-D4 EER", 1.0))
    unknown = float(row.get("unknown", 1.0))
    revocation = float(row.get("revocation", 0.0))
    full1024 = float(row.get("full1024", 1.0))
    allpairs = float(row.get("allpairs", 1.0))
    selected_flip = float(row.get("selected_bit_flip_vs_H1", 1.0))
    paired = bool(row.get("paired_delta_pass"))
    error = bool(row.get("error_transition_pass"))
    weak = (
        final_eer < H1_BASELINE_EER
        and deploy
        and unknown <= 0.001
        and revocation >= 0.396
        and full1024 <= 0.07816 + 1e-12
        and allpairs <= 0.09278 + 1e-12
        and selected_flip <= 0.00025
        and (paired or error)
    )
    strong = final_eer <= 0.0718 and deploy and unknown <= 0.001 and revocation >= 0.396 and paired and allpairs <= 0.09195
    target = final_eer < 0.070 and deploy and unknown <= 0.001 and revocation >= 0.396 and full1024 <= 0.07816 + 1e-12 and allpairs <= 0.09278 + 1e-12
    return {"weak_success": bool(weak), "strong_success": bool(strong), "target_success": bool(target)}


def run_phase1a(
    *,
    device: str = "cuda",
    allow_cpu: bool = False,
    max_candidates: int | None = None,
    candidate_registry: Path | None = None,
    skip_final_reference_eval: bool = False,
    batch_pairs: int = 32,
) -> dict[str, Any]:
    PHASE1A_DIR.mkdir(parents=True, exist_ok=True)
    ok, loss_report, hard_report = phase0b_passed()
    if not ok:
        decision = {
            "phase1a_run": False,
            "reason": "phase0b did not pass",
            "loss_activation_pass": bool(loss_report.get("loss_activation_pass")),
            "hard_pair_mining_pass": bool(hard_report.get("hard_pair_mining_pass")),
            "final_test_used_for_training": False,
        }
        write_json(PHASE1A_DIR / "phase1a_decision.json", decision)
        return decision

    registry = load_phase1a_registry(candidate_registry) if candidate_registry else write_phase1a_registry(max_candidates=max_candidates)
    training_start = float(time.time())
    candidates = list(registry["candidates"])
    actual_device = resolve_device(device, allow_cpu=allow_cpu)
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = [dict(h1_baseline_eval_row(), candidate="B0_H1_baseline_no_train")]
    trained_names: list[str] = []
    for candidate in candidates:
        if candidate.get("is_baseline"):
            continue
        name = str(candidate["name"])
        try:
            payload = train_micro_candidate(
                candidate,
                device=str(actual_device),
                allow_cpu=True,
                batch_pairs=int(batch_pairs),
                phase_subdir="phase1a",
                results_subdir="phase1a",
                reports_subdir="phase1a",
            )
            train_report = dict(payload["report"])
            last = dict(train_report.get("last_curve_row", {}))
            train_row = {
                "candidate": name,
                "scope": candidate["scope"],
                "steps": candidate["steps"],
                "lr": candidate["lr"],
                "hard_k": candidate["hard_k"],
                "lambda_hard": candidate["lambda_hard"],
                "lambda_preserve": candidate["lambda_preserve"],
                "seed": candidate.get("seed"),
                "status": train_report["status"],
                "stop_reason": train_report.get("stop_reason", ""),
                "checkpoint_path": train_report.get("checkpoint_path", ""),
                "parameter_delta_norm": train_report.get("parameter_delta_norm", ""),
                "selected_dim_delta_norm": train_report.get("selected_dim_delta_norm", ""),
                "final_loss": last.get("loss_total", ""),
                "final_loss_hard": last.get("loss_hard", ""),
                "grad_ok": bool(float(last.get("grad_norm_total", 0.0) or 0.0) > 0.0),
                "grad_norm_head": last.get("grad_norm_head", ""),
                "grad_norm_layer4": last.get("grad_norm_layer4", ""),
                "selected_bit_flip_proxy": last.get("selected_bit_flip_proxy", ""),
                "loss_sign_preserve_proxy": last.get("loss_sign_preserve_proxy", ""),
                "hard_pair_loss_before": train_report.get("hard_pair_loss_before", ""),
                "hard_pair_loss_after": train_report.get("hard_pair_loss_after", ""),
                "hard_pair_loss_delta": float(train_report.get("hard_pair_loss_after", 0.0)) - float(train_report.get("hard_pair_loss_before", 0.0)),
                "dev_teacher_student_corr_before": train_report.get("dev_teacher_student_corr_before", ""),
                "dev_teacher_student_corr_after": train_report.get("dev_teacher_student_corr_after", ""),
                "dev_teacher_student_corr_delta": float(train_report.get("dev_teacher_student_corr_after", 0.0)) - float(train_report.get("dev_teacher_student_corr_before", 0.0)),
            }
            train_rows.append(train_row)
            if train_report["status"] != "trained":
                eval_rows.append({"candidate": name, "scope": candidate["scope"], "steps": candidate["steps"], "lr": candidate["lr"], "status": train_report["status"], "stop_reason": train_report.get("stop_reason", "")})
                continue
            trained_names.append(name)
            if skip_final_reference_eval:
                eval_rows.append({"candidate": name, "scope": candidate["scope"], "steps": candidate["steps"], "lr": candidate["lr"], "status": "trained_not_evaluated"})
                continue
            embed_paths = export_embeddings_for_model(payload["model"], candidate_name=name, device=actual_device, phase_subdir="phase1a")
            eval_dir = PHASE1A_DIR / f"{name}_eval"
            eval_summary = run_common_eval(Path(embed_paths["train_npz"]), Path(embed_paths["test_npz"]), eval_dir, num_seeds=100)
            guardrails = merge_guardrail_metrics(Path(embed_paths["test_npz"]))
            row = eval_summary_to_row(candidate, eval_summary, guardrails)
            eval_rows.append(row)
        except Exception as exc:
            train_rows.append({"candidate": name, "scope": candidate.get("scope"), "steps": candidate.get("steps"), "lr": candidate.get("lr"), "hard_k": candidate.get("hard_k"), "lambda_hard": candidate.get("lambda_hard"), "lambda_preserve": candidate.get("lambda_preserve"), "status": "failed", "stop_reason": repr(exc), "grad_ok": False})
            eval_rows.append({"candidate": name, "scope": candidate.get("scope"), "steps": candidate.get("steps"), "lr": candidate.get("lr"), "status": "failed", "stop_reason": repr(exc)})
        finally:
            torch.cuda.empty_cache()

    write_csv(PHASE1A_DIR / "candidate_train_summary.csv", train_rows)
    if not skip_final_reference_eval:
        paired = run_paired_delta_analysis(trained_names, eval_rows)
        paired_pass = {row["candidate"]: bool(row["paired_delta_pass"]) for row in paired["rows"]}
        error = run_error_pair_transition(trained_names, paired_pass)
        error_pass = {row["candidate"]: bool(row["error_transition_pass"]) for row in error["rows"]}
        score_dist = run_score_distribution_audit(trained_names)
        _ = score_dist
        for row in eval_rows:
            name = str(row.get("candidate"))
            if name in paired_pass:
                row["paired_delta_pass"] = paired_pass[name]
            if name in error_pass:
                row["error_transition_pass"] = error_pass[name]
            if name != "B0_H1_baseline_no_train" and row.get("Final-D4 EER") not in (None, ""):
                row.update(phase1_success_flags(row))
    else:
        paired = {"rows": []}
        error = {"rows": []}

    dev_ranking = run_dev_ranking(train_rows)
    reference_candidates = [row for row in eval_rows if row.get("candidate") != "B0_H1_baseline_no_train" and row.get("Final-D4 EER") not in ("", None)]
    reference_best = min(reference_candidates, key=lambda row: float(row["Final-D4 EER"])) if reference_candidates else None
    write_csv(PHASE1A_DIR / "candidate_eval_summary.csv", eval_rows)
    write_csv(
        PHASE1A_DIR / "reference_final_summary.csv",
        [
            {
                "reference_best_final_candidate": reference_best.get("candidate") if reference_best else "",
                "reference_best_final_d4_eer": reference_best.get("Final-D4 EER") if reference_best else "",
                "diagnostic_reference_only": True,
                "final_test_used_for_training": False,
                "final_test_used_for_matrix_selection": False,
            }
        ],
    )
    decision = {
        "phase1a_run": True,
        "phase1a_is_exploratory_diagnostic": True,
        "confirmatory_note": "Phase1A is exploratory diagnostic. Any final deploy claim requires a later frozen single-candidate confirmatory run or a fresh held-out protocol.",
        "registry_created_unix_time": registry.get("created_unix_time"),
        "training_started_unix_time": training_start,
        "registry_written_before_training": bool(float(registry.get("created_unix_time", training_start + 1.0)) <= training_start),
        "num_train_candidates": int(len([row for row in candidates if not row.get("is_baseline")])),
        "dev_selected_candidate": dev_ranking.get("dev_selected_candidate"),
        "dev_selection_basis": dev_ranking.get("selection_basis"),
        "reference_best_final_candidate": reference_best.get("candidate") if reference_best else None,
        "reference_best_final_d4_eer": reference_best.get("Final-D4 EER") if reference_best else None,
        "reference_best_flags": phase1_success_flags(reference_best) if reference_best else {},
        "exceeds_H1": bool(reference_best and float(reference_best.get("Final-D4 EER", 1.0)) < H1_BASELINE_EER),
        "final_test_used_for_training": False,
        "final_test_used_for_matrix_selection": False,
        "final_test_used_for_dev_selection": False,
        "checkpoints_saved_only_under_v2": True,
        "skip_final_reference_eval": bool(skip_final_reference_eval),
    }
    write_json(PHASE1A_DIR / "phase1a_decision.json", decision)
    write_phase1a_report(train_rows=train_rows, eval_rows=eval_rows, paired_rows=paired["rows"], error_rows=error["rows"], dev_rows=dev_ranking["rows"], decision=decision)
    return decision

