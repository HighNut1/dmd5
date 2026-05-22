from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from . import EMBEDDINGS_DIR, REPORTS_DIR, RESULTS_DIR, write_csv, write_json
from .candidate_registry import load_candidate_registry, write_candidate_registry
from .common_eval_runner import run_common_eval
from .distill_trainer import export_embeddings_for_model, resolve_device, train_micro_candidate
from .guardrail_metrics import eval_summary_to_row, h1_baseline_eval_row, merge_guardrail_metrics


MICRO_DIR = RESULTS_DIR / "micro_matrix"
H1_BASELINE_EER = 0.07242364532019703


def phase0b_passed() -> tuple[bool, dict[str, Any], dict[str, Any]]:
    loss_path = RESULTS_DIR / "phase0b/loss_activation_report.json"
    hard_path = RESULTS_DIR / "phase0b/hard_pair_mining_report.json"
    if not loss_path.exists() or not hard_path.exists():
        return False, {}, {}
    loss = json.loads(loss_path.read_text(encoding="utf-8"))
    hard = json.loads(hard_path.read_text(encoding="utf-8"))
    ok = bool(loss.get("loss_activation_pass")) and bool(hard.get("hard_pair_mining_pass")) and not bool(loss.get("final_test_used")) and not bool(hard.get("final_test_used"))
    return ok, loss, hard


def success_flags(row: dict[str, Any]) -> dict[str, bool]:
    deploy = bool(row.get("deploy"))
    final_eer = float(row.get("Final-D4 EER", 1.0))
    unknown = float(row.get("unknown", 1.0))
    revocation = float(row.get("revocation", 0.0))
    full1024 = float(row.get("full1024", 1.0))
    allpairs = float(row.get("allpairs", 1.0))
    new_fa = int(row.get("new_FA_count", 10**9))
    corrected_fa = int(row.get("corrected_FA_count", -1))
    weak = (
        final_eer < H1_BASELINE_EER
        and deploy
        and unknown <= 0.001
        and revocation >= 0.396
        and full1024 <= 0.07816 + 1e-8
        and allpairs <= 0.09278 + 1e-8
        and new_fa <= corrected_fa
    )
    strong = final_eer <= 0.0718 and deploy and unknown <= 0.001 and revocation >= 0.396
    target = final_eer < 0.070 and deploy and unknown <= 0.001 and revocation >= 0.396
    return {"weak_success": bool(weak), "strong_success": bool(strong), "target_success": bool(target)}


def run_micro_matrix(
    *,
    device: str = "cuda",
    allow_cpu: bool = False,
    max_candidates: int | None = None,
    candidate_registry: Path | None = None,
    no_final_reference_eval: bool = False,
    batch_pairs: int = 32,
) -> dict[str, Any]:
    ok, loss_report, hard_report = phase0b_passed()
    if not ok:
        decision = {
            "micro_matrix_run": False,
            "reason": "phase0b did not pass",
            "loss_activation_pass": bool(loss_report.get("loss_activation_pass")),
            "hard_pair_mining_pass": bool(hard_report.get("hard_pair_mining_pass")),
            "final_test_used_for_training": False,
        }
        MICRO_DIR.mkdir(parents=True, exist_ok=True)
        write_json(MICRO_DIR / "micro_matrix_decision.json", decision)
        return decision

    registry = load_candidate_registry(candidate_registry) if candidate_registry else write_candidate_registry(max_candidates=max_candidates)
    candidates = list(registry["candidates"])
    actual_device = resolve_device(device, allow_cpu=allow_cpu)
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = [h1_baseline_eval_row()]
    for candidate in candidates:
        if candidate.get("is_baseline"):
            continue
        name = str(candidate["name"])
        try:
            train_payload = train_micro_candidate(candidate, device=str(actual_device), allow_cpu=True, batch_pairs=int(batch_pairs))
            train_report = dict(train_payload["report"])
            train_rows.append(
                {
                    "candidate": name,
                    "scope": candidate["scope"],
                    "steps": candidate["steps"],
                    "lr": candidate["lr"],
                    "hard_k": candidate["hard_k"],
                    "status": train_report["status"],
                    "stop_reason": train_report.get("stop_reason", ""),
                    "checkpoint_path": train_report.get("checkpoint_path", ""),
                    "parameter_delta_norm": train_report.get("parameter_delta_norm", ""),
                    "selected_dim_delta_norm": train_report.get("selected_dim_delta_norm", ""),
                    "final_loss_total": train_report.get("last_curve_row", {}).get("loss_total", ""),
                    "final_loss_hard": train_report.get("last_curve_row", {}).get("loss_hard", ""),
                    "selected_bit_flip_proxy_train": train_report.get("last_curve_row", {}).get("selected_bit_flip_proxy", ""),
                }
            )
            if train_report["status"] != "trained":
                eval_rows.append(
                    {
                        "candidate": name,
                        "scope": candidate["scope"],
                        "steps": candidate["steps"],
                        "lr": candidate["lr"],
                        "status": train_report["status"],
                    }
                )
                continue
            if no_final_reference_eval:
                eval_rows.append(
                    {
                        "candidate": name,
                        "scope": candidate["scope"],
                        "steps": candidate["steps"],
                        "lr": candidate["lr"],
                        "status": "trained_not_evaluated",
                    }
                )
                continue
            embed_paths = export_embeddings_for_model(train_payload["model"], candidate_name=name, device=actual_device)
            eval_dir = RESULTS_DIR / f"{name}_eval"
            eval_summary = run_common_eval(Path(embed_paths["train_npz"]), Path(embed_paths["test_npz"]), eval_dir, num_seeds=100)
            guardrails = merge_guardrail_metrics(Path(embed_paths["test_npz"]))
            row = eval_summary_to_row(candidate, eval_summary, guardrails)
            row.update(success_flags(row))
            eval_rows.append(row)
        except Exception as exc:  # keep the matrix moving; report the failed candidate.
            train_rows.append(
                {
                    "candidate": name,
                    "scope": candidate.get("scope"),
                    "steps": candidate.get("steps"),
                    "lr": candidate.get("lr"),
                    "hard_k": candidate.get("hard_k"),
                    "status": "failed",
                    "stop_reason": repr(exc),
                }
            )
            eval_rows.append(
                {
                    "candidate": name,
                    "scope": candidate.get("scope"),
                    "steps": candidate.get("steps"),
                    "lr": candidate.get("lr"),
                    "status": "failed",
                    "stop_reason": repr(exc),
                }
            )
        finally:
            torch.cuda.empty_cache()

    write_csv(MICRO_DIR / "candidate_train_summary.csv", train_rows)
    write_csv(MICRO_DIR / "candidate_eval_summary.csv", eval_rows)
    dev_candidates = [row for row in train_rows if row.get("status") == "trained" and row.get("final_loss_total") not in ("", None)]
    dev_selected = min(dev_candidates, key=lambda row: float(row["final_loss_total"])) if dev_candidates else None
    reference_candidates = [row for row in eval_rows if row.get("candidate") != "H1_baseline_no_train" and row.get("Final-D4 EER") not in ("", None)]
    reference_best = min(reference_candidates, key=lambda row: float(row["Final-D4 EER"])) if reference_candidates else None
    dev_summary = [
        {
            "dev_selected_candidate": dev_selected.get("candidate") if dev_selected else "",
            "selection_basis": "development-only final micro-train total loss",
            "final_test_used_for_selection": False,
        }
    ]
    reference_summary = [
        {
            "reference_best_final_candidate": reference_best.get("candidate") if reference_best else "",
            "reference_best_final_d4_eer": reference_best.get("Final-D4 EER") if reference_best else "",
            "diagnostic_reference_only": True,
            "final_test_used_for_training": False,
            "final_test_used_for_matrix_selection": False,
        }
    ]
    write_csv(MICRO_DIR / "dev_selection_summary.csv", dev_summary)
    write_csv(MICRO_DIR / "reference_final_summary.csv", reference_summary)
    decision = {
        "micro_matrix_run": True,
        "num_train_candidates": int(len([row for row in candidates if not row.get("is_baseline")])),
        "dev_selected_candidate": dev_selected.get("candidate") if dev_selected else None,
        "reference_best_final_candidate": reference_best.get("candidate") if reference_best else None,
        "reference_best_final_d4_eer": reference_best.get("Final-D4 EER") if reference_best else None,
        "reference_best_flags": success_flags(reference_best) if reference_best else {},
        "exceeds_H1": bool(reference_best and float(reference_best.get("Final-D4 EER", 1.0)) < H1_BASELINE_EER),
        "deploy": bool(reference_best.get("deploy")) if reference_best else False,
        "final_test_used_for_training": False,
        "final_test_used_for_matrix_selection": False,
        "checkpoints_saved_only_under_v2": True,
        "no_final_reference_eval": bool(no_final_reference_eval),
    }
    write_json(MICRO_DIR / "micro_matrix_decision.json", decision)
    write_micro_matrix_report(train_rows, eval_rows, decision)
    return decision


def write_micro_matrix_report(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], decision: dict[str, Any]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# OFGG2FusionThresholdDistill-v2 Micro Matrix Report",
        "",
        "## Safety",
        f"- final_test_used_for_training: `{decision['final_test_used_for_training']}`",
        f"- final_test_used_for_matrix_selection: `{decision['final_test_used_for_matrix_selection']}`",
        "",
        "## Development Selection",
        f"- dev_selected_candidate: `{decision.get('dev_selected_candidate')}`",
        "",
        "## Reference Final Evaluation",
        f"- reference_best_final_candidate: `{decision.get('reference_best_final_candidate')}`",
        f"- reference_best_final_d4_eer: `{decision.get('reference_best_final_d4_eer')}`",
        "",
        "## Candidate Rows",
        "",
        "| candidate | scope | steps | lr | Final-D4 EER | full1024 | allpairs | unknown | revocation | deploy | status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in eval_rows:
        lines.append(
            "| {candidate} | {scope} | {steps} | {lr} | {d4} | {full} | {allpairs} | {unknown} | {revocation} | {deploy} | {status} |".format(
                candidate=row.get("candidate", ""),
                scope=row.get("scope", ""),
                steps=row.get("steps", ""),
                lr=row.get("lr", ""),
                d4=row.get("Final-D4 EER", ""),
                full=row.get("full1024", ""),
                allpairs=row.get("allpairs", ""),
                unknown=row.get("unknown", ""),
                revocation=row.get("revocation", ""),
                deploy=row.get("deploy", ""),
                status=row.get("status", ""),
            )
        )
    path = REPORTS_DIR / "ofg_g2_fusion_threshold_distill_v2_micro_matrix_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

