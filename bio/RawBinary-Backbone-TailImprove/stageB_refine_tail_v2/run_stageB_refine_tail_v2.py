from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from checkpoint_interpolation import maybe_build_fine_alphas, prepare_interpolated_checkpoints
from checkpoint_trace_eval_v2 import evaluate_checkpoint_entries
from d4_selected_preservation import compute_d4_selected_bit_drift, load_d4_selected_mask
from drift_metrics import compute_split_drift_metrics
from evaluate_tail_v2 import evaluate_embedding_group, write_eval_tables
from hard_negative_miner import build_hard_negative_pool
from locate_v2_inputs import write_input_audit
from micro_tail_train_v2 import run_training_group
from pareto_v1_1_adapter import write_pareto_append
from select_best_tail_v2 import annotate_candidate_rows, build_decision_report, choose_best_candidate
from safety_utils import (
    MODE_LINE,
    RESULTS_DIR,
    ensure_stage_dirs,
    list_stage_files,
    load_stage_config,
    now_utc_iso,
    remove_local_pycache,
    set_no_bytecode,
    write_csv,
    write_json,
)
from summarize_tail_v2 import SUMMARY_COLUMNS, write_report, write_stage_summary


def _metric_close(observed: float, target: float, tolerance: float) -> bool:
    return abs(float(observed) - float(target)) <= float(tolerance)


def _trace_row_from_result(
    *,
    group_name: str,
    checkpoint_tag: str,
    source_kind: str,
    result: dict[str, Any],
    test_drift: dict[str, Any],
    selected_drift: dict[str, Any],
    checkpoint_path: str | None,
    init_checkpoint: str | None,
    alpha: float | None,
    lr: float | None,
    notes: str,
) -> dict[str, Any]:
    return {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "source_kind": source_kind,
        "alpha": alpha,
        "checkpoint_path": checkpoint_path,
        "init_checkpoint": init_checkpoint,
        "lr": lr,
        "full1024_gate_eer": result["full_row"]["eer"],
        "allpairs_eer": result["allpairs_row"]["eer"],
        "genuine_p95": result["allpairs_row"]["genuine_p95"],
        "impostor_p5": result["allpairs_row"]["impostor_p5"],
        "overlap_proxy": result["allpairs_row"]["overlap_proxy"],
        "frozen_ctm_stolen_key_eer": result["frozen_row"]["large_100_stolen_key_eer"],
        "recomputed_ctm_stolen_key_eer": result["recomputed_row"]["large_100_stolen_key_eer"],
        "unknown_key_eer": result["frozen_row"]["unknown_key_eer"],
        "revocation": result["frozen_row"]["revocation"],
        "bit_flip_vs_R0": test_drift.get("bit_flip_vs_R0"),
        "high_conf_bit_flip_020_vs_R0": test_drift.get("high_conf_bit_flip_020_vs_R0"),
        "d4_selected_bit_flip_vs_R0": selected_drift.get("d4_selected_bit_flip_vs_R0"),
        "d4_selected_high_conf_flip_vs_R0": selected_drift.get("d4_selected_high_conf_flip_vs_R0"),
        "notes": notes,
        "candidate_status": "reference" if group_name == "R0_eval" else "other",
    }


def _r0_reproduced(result: dict[str, Any], config: dict[str, Any]) -> bool:
    exp = config["r0_expected"]
    tol = config["tolerances"]
    return bool(
        _metric_close(result["full_row"]["eer"], exp["full1024_gate_eer"], tol["r0_gate_tolerance"])
        and _metric_close(result["allpairs_row"]["eer"], exp["allpairs_eer"], tol["r0_allpairs_tolerance"])
        and _metric_close(result["allpairs_row"]["overlap_proxy"], exp["overlap_proxy"], tol["r0_overlap_tolerance"])
        and _metric_close(result["frozen_row"]["large_100_stolen_key_eer"], exp["frozen_ctm_stolen_key_eer"], tol["r0_d4_tolerance"])
        and float(result["frozen_row"]["unknown_key_eer"]) <= float(tol["unknown_key_max"])
        and float(result["frozen_row"]["revocation"]) >= float(tol["revocation_min"])
    )


def _ab_reproduced(row: dict[str, Any], expected: dict[str, Any], config: dict[str, Any]) -> bool:
    tol = config["tolerances"]
    return bool(
        _metric_close(row["full1024_gate_eer"], expected["full1024_gate_eer"], tol["eval_eer_tolerance"])
        and _metric_close(row["allpairs_eer"], expected["allpairs_eer"], tol["eval_eer_tolerance"])
        and _metric_close(row["overlap_proxy"], expected["overlap_proxy"], tol["eval_overlap_tolerance"])
        and _metric_close(row["frozen_ctm_stolen_key_eer"], expected["frozen_ctm_stolen_key_eer"], tol["eval_eer_tolerance"])
        and _metric_close(row["bit_flip_vs_R0"], expected["bit_flip_vs_R0"], tol["eval_bitflip_tolerance"])
        and float(row["unknown_key_eer"]) <= float(tol["unknown_key_max"])
        and float(row["revocation"]) >= float(tol["revocation_min"])
    )


def _entry(
    *,
    group_name: str,
    checkpoint_tag: str,
    checkpoint_path: str,
    source_kind: str,
    alpha: float | None = None,
    init_checkpoint: str | None = None,
    notes: str = "",
    lr: float | None = None,
    loss_config: str | None = None,
) -> dict[str, Any]:
    return {
        "group_name": group_name,
        "checkpoint_tag": checkpoint_tag,
        "batch_idx": None,
        "checkpoint_path": checkpoint_path,
        "lr": lr,
        "loss_config": loss_config,
        "freeze_bn": True,
        "init_checkpoint": init_checkpoint,
        "notes": notes,
        "source_kind": source_kind,
        "alpha": alpha,
    }


def _best_interpolation_alpha(rows: list[dict[str, Any]]) -> float | None:
    candidates = [row for row in rows if row.get("source_kind") == "interpolation" and row.get("candidate_status") != "eval_failed"]
    if not candidates:
        return None
    best = choose_best_candidate(candidates)
    return best.get("alpha") if best else None


def _near_deploy_found(rows: list[dict[str, Any]]) -> bool:
    return any(row.get("near_deploy_candidate", False) for row in rows if row.get("source_kind") == "interpolation")


def _build_micro_entries(training_report: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for checkpoint_tag, checkpoint_path in training_report.get("saved_checkpoint_paths", {}).items():
        entries.append(
            _entry(
                group_name=str(training_report["group_name"]),
                checkpoint_tag=str(checkpoint_tag),
                checkpoint_path=str(checkpoint_path),
                source_kind="microtrain",
                init_checkpoint=str(training_report.get("init_checkpoint_path")),
                notes=str(training_report.get("notes", "")),
                lr=training_report.get("group_config", {}).get("lr"),
                loss_config=training_report.get("group_config", {}).get("loss_config"),
            )
        )
    return entries


def _write_aux_tables(drift_rows: list[dict[str, Any]], selected_drift_rows: list[dict[str, Any]]) -> None:
    write_csv(RESULTS_DIR / "bit_drift_eval.csv", drift_rows)
    write_csv(RESULTS_DIR / "d4_selected_bit_drift.csv", selected_drift_rows)


def _run_py_compile() -> bool:
    command = [
        sys.executable,
        "-m",
        "py_compile",
        "run_stageB_refine_tail_v2.py",
        "locate_v2_inputs.py",
        "checkpoint_interpolation.py",
        "micro_tail_train_v2.py",
        "export_embeddings_v2.py",
        "evaluate_tail_v2.py",
        "pareto_v1_1_adapter.py",
        "select_best_tail_v2.py",
        "summarize_tail_v2.py",
    ]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parent, check=False)
    return result.returncode == 0


def main() -> None:
    set_no_bytecode()
    ensure_stage_dirs()
    config = load_stage_config()
    if str(config["runtime"]["device"]).lower() in {"", "auto"}:
        config["runtime"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    print(MODE_LINE, flush=True)

    input_audit = write_input_audit(config)
    a_path = input_audit["a_checkpoint_selection"]["selected_checkpoint_path"]
    b_path = input_audit["b_checkpoint_selection"]["selected_checkpoint_path"]

    selected_mask, selected_mask_meta = load_d4_selected_mask(config)

    r0_result = evaluate_embedding_group(
        group_name="R0_eval",
        checkpoint_tag="baseline",
        train_embedding_path=config["input_paths"]["baseline_train_embedding_path"],
        test_embedding_path=config["input_paths"]["baseline_test_embedding_path"],
        config=config,
        frozen_reliability=None,
        frozen_pack_cache=None,
    )
    frozen_reliability = np.asarray(r0_result["train_reliability"], dtype=np.float32)
    frozen_pack_cache = r0_result["frozen_pack_cache"]
    r0_train_drift = compute_split_drift_metrics(
        group_name="R0_eval",
        checkpoint_tag="baseline",
        split_name="train",
        current_split=r0_result["train_split"],
        baseline_split=r0_result["train_split"],
    )
    r0_test_drift = compute_split_drift_metrics(
        group_name="R0_eval",
        checkpoint_tag="baseline",
        split_name="test",
        current_split=r0_result["test_split"],
        baseline_split=r0_result["test_split"],
    )
    r0_selected_drift = compute_d4_selected_bit_drift(
        group_name="R0_eval",
        checkpoint_tag="baseline",
        current_split=r0_result["test_split"],
        baseline_split=r0_result["test_split"],
        selected_mask=selected_mask,
    )
    r0_trace = _trace_row_from_result(
        group_name="R0_eval",
        checkpoint_tag="baseline",
        source_kind="R0_eval",
        result=r0_result,
        test_drift=r0_test_drift,
        selected_drift=r0_selected_drift,
        checkpoint_path=None,
        init_checkpoint=None,
        alpha=None,
        lr=None,
        notes="baseline embeddings only",
    )
    r0_reproduced = _r0_reproduced(r0_result, config)

    eval_results = [r0_result]
    drift_rows = [r0_train_drift, r0_test_drift]
    selected_drift_rows = [r0_selected_drift]
    summary_rows = [r0_trace]

    gate_eval_entries: list[dict[str, Any]] = []
    if a_path:
        gate_eval_entries.append(
            _entry(
                group_name="A_eval",
                checkpoint_tag="A",
                checkpoint_path=a_path,
                source_kind="A_eval",
                notes="FreezeBN short-step best checkpoint gate eval",
            )
        )
    if b_path:
        gate_eval_entries.append(
            _entry(
                group_name="B_eval",
                checkpoint_tag="B",
                checkpoint_path=b_path,
                source_kind="B_eval",
                notes="Rank+Imp checkpoint gate eval",
            )
        )

    gate_eval_bundle = evaluate_checkpoint_entries(
        gate_eval_entries,
        config=config,
        baseline_eval_result=r0_result,
        frozen_reliability=frozen_reliability,
        frozen_pack_cache=frozen_pack_cache,
        selected_mask=selected_mask,
    )
    eval_results.extend(gate_eval_bundle["eval_results"])
    drift_rows.extend(gate_eval_bundle["drift_rows"])
    selected_drift_rows.extend(gate_eval_bundle["selected_drift_rows"])
    for row in gate_eval_bundle["trace_rows"]:
        row["frozen_ctm_stolen_key_eer"] = row.pop("frozen_d4_stolen_eer", None)
        row["recomputed_ctm_stolen_key_eer"] = row.pop("recomputed_d4_stolen_eer", None)
        summary_rows.append(row)

    a_row = next((row for row in summary_rows if row["group_name"] == "A_eval"), None)
    b_row = next((row for row in summary_rows if row["group_name"] == "B_eval"), None)
    a_eval_reproduced = bool(a_row and _ab_reproduced(a_row, config["a_expected"], config))
    b_eval_reproduced = bool(b_row and _ab_reproduced(b_row, config["b_expected"], config))

    interpolation_rows: list[dict[str, Any]] = []
    interpolation_completed = False
    best_interpolation_path = None
    if a_eval_reproduced and b_path and b_eval_reproduced:
        coarse_rows, coarse_entries = prepare_interpolated_checkpoints(
            a_path,
            b_path,
            alphas=config["interpolation"]["coarse_alphas"],
            group_name_prefix="Interp_AB",
            interpolation_mode=config["interpolation"]["mode"],
            phase="coarse",
        )
        coarse_bundle = evaluate_checkpoint_entries(
            coarse_entries,
            config=config,
            baseline_eval_result=r0_result,
            frozen_reliability=frozen_reliability,
            frozen_pack_cache=frozen_pack_cache,
            selected_mask=selected_mask,
        )
        eval_results.extend(coarse_bundle["eval_results"])
        drift_rows.extend(coarse_bundle["drift_rows"])
        selected_drift_rows.extend(coarse_bundle["selected_drift_rows"])
        for row in coarse_bundle["trace_rows"]:
            row["frozen_ctm_stolen_key_eer"] = row.pop("frozen_d4_stolen_eer", None)
            row["recomputed_ctm_stolen_key_eer"] = row.pop("recomputed_d4_stolen_eer", None)
            summary_rows.append(row)
            interpolation_rows.append(row)
        interpolation_completed = True

        temp_annotated = annotate_candidate_rows(interpolation_rows, config["guardrails"])
        if _near_deploy_found(temp_annotated):
            best_alpha = _best_interpolation_alpha(temp_annotated)
            if best_alpha is not None:
                fine_alphas = maybe_build_fine_alphas(best_alpha, config["interpolation"]["fine_deltas"])
                fine_rows, fine_entries = prepare_interpolated_checkpoints(
                    a_path,
                    b_path,
                    alphas=fine_alphas,
                    group_name_prefix="Interp_AB",
                    interpolation_mode=config["interpolation"]["mode"],
                    phase="fine",
                )
                fine_bundle = evaluate_checkpoint_entries(
                    fine_entries,
                    config=config,
                    baseline_eval_result=r0_result,
                    frozen_reliability=frozen_reliability,
                    frozen_pack_cache=frozen_pack_cache,
                    selected_mask=selected_mask,
                )
                eval_results.extend(fine_bundle["eval_results"])
                drift_rows.extend(fine_bundle["drift_rows"])
                selected_drift_rows.extend(fine_bundle["selected_drift_rows"])
                for row in fine_bundle["trace_rows"]:
                    row["frozen_ctm_stolen_key_eer"] = row.pop("frozen_d4_stolen_eer", None)
                    row["recomputed_ctm_stolen_key_eer"] = row.pop("recomputed_d4_stolen_eer", None)
                    summary_rows.append(row)
                    interpolation_rows.append(row)

    annotated_interpolation_rows = annotate_candidate_rows(interpolation_rows, config["guardrails"]) if interpolation_rows else []
    if annotated_interpolation_rows:
        best_interp = choose_best_candidate(annotated_interpolation_rows)
        best_interpolation_path = best_interp.get("checkpoint_path") if best_interp else None

    microtrain_rows: list[dict[str, Any]] = []
    microtrain_completed = False
    microtrain_skipped_reason = ""
    if not a_eval_reproduced:
        microtrain_skipped_reason = "A_eval_not_reproduced"
    else:
        try:
            _ = build_hard_negative_pool()
            for group_cfg in config["microtrain_groups"]:
                if not bool(group_cfg.get("enabled", True)):
                    continue
                run_cfg = dict(group_cfg)
                init_source = str(run_cfg.get("init_source", "A"))
                if init_source == "A":
                    init_checkpoint = a_path
                else:
                    init_checkpoint = best_interpolation_path or a_path
                run_cfg["init_checkpoint_path"] = init_checkpoint
                run_cfg["teacher_checkpoint_path"] = init_checkpoint
                training_report = run_training_group(
                    run_cfg,
                    config,
                    hard_negative_pool=None,
                    selected_mask=selected_mask,
                    selected_mask_meta=selected_mask_meta,
                )
                micro_entries = _build_micro_entries(training_report)
                if not micro_entries:
                    continue
                bundle = evaluate_checkpoint_entries(
                    micro_entries,
                    config=config,
                    baseline_eval_result=r0_result,
                    frozen_reliability=frozen_reliability,
                    frozen_pack_cache=frozen_pack_cache,
                    selected_mask=selected_mask,
                )
                eval_results.extend(bundle["eval_results"])
                drift_rows.extend(bundle["drift_rows"])
                selected_drift_rows.extend(bundle["selected_drift_rows"])
                for row in bundle["trace_rows"]:
                    row["frozen_ctm_stolen_key_eer"] = row.pop("frozen_d4_stolen_eer", None)
                    row["recomputed_ctm_stolen_key_eer"] = row.pop("recomputed_d4_stolen_eer", None)
                    summary_rows.append(row)
                    microtrain_rows.append(row)
            microtrain_completed = bool(microtrain_rows)
        except Exception as exc:
            microtrain_skipped_reason = f"skipped_training_resource_unavailable:{type(exc).__name__}:{exc}"

    write_eval_tables(eval_results, results_dir=RESULTS_DIR)
    _write_aux_tables(drift_rows, selected_drift_rows)

    annotated_rows = annotate_candidate_rows(summary_rows, config["guardrails"])
    annotated_map = {
        (row["group_name"], row["checkpoint_tag"], row.get("source_kind")): row
        for row in annotated_rows
    }
    interpolation_rows = [
        annotated_map[(row["group_name"], row["checkpoint_tag"], row.get("source_kind"))]
        for row in interpolation_rows
        if (row["group_name"], row["checkpoint_tag"], row.get("source_kind")) in annotated_map
    ]
    microtrain_rows = [
        annotated_map[(row["group_name"], row["checkpoint_tag"], row.get("source_kind"))]
        for row in microtrain_rows
        if (row["group_name"], row["checkpoint_tag"], row.get("source_kind")) in annotated_map
    ]

    write_csv(RESULTS_DIR / "interpolation_summary.csv", interpolation_rows, SUMMARY_COLUMNS)
    write_csv(RESULTS_DIR / "microtrain_summary.csv", microtrain_rows, SUMMARY_COLUMNS)

    summary_csv_path, summary_json_path = write_stage_summary(annotated_rows)
    pareto_append_path = write_pareto_append(annotated_rows, summary_csv_path)
    best_candidate = choose_best_candidate(annotated_rows)
    write_json(RESULTS_DIR / "best_tail_v2_candidate.json", best_candidate or {})

    decision_report = build_decision_report(
        rows=annotated_rows,
        r0_reproduced=r0_reproduced,
        a_eval_reproduced=a_eval_reproduced,
        b_eval_reproduced=b_eval_reproduced,
        interpolation_completed=interpolation_completed,
        microtrain_completed=microtrain_completed,
        interpolation_skipped_missing_B=bool(input_audit.get("interpolation_skipped_missing_B", False)),
        microtrain_skipped_reason=microtrain_skipped_reason,
    )
    decision_report["generated_utc"] = now_utc_iso()
    decision_report["need_input_fix"] = not a_eval_reproduced
    decision_report["best_candidate_summary"] = best_candidate or {}
    write_json(RESULTS_DIR / "stageB_refine_tail_v2_decision_report.json", decision_report)

    report_path = write_report(
        input_audit=input_audit,
        gate_checks={
            "r0_reproduced": r0_reproduced,
            "a_eval_reproduced": a_eval_reproduced,
            "b_eval_reproduced": b_eval_reproduced,
        },
        interpolation_rows=interpolation_rows,
        microtrain_rows=microtrain_rows,
        decision_report=decision_report,
        best_candidate=best_candidate,
    )

    py_compile_passed = _run_py_compile()
    remove_local_pycache()

    best_alpha = decision_report.get("best_alpha")
    print("new files:")
    for item in list_stage_files():
        print(f"- {item}")
    print(f"R0 reproduced: {str(bool(r0_reproduced)).lower()}")
    print(f"A_eval reproduced: {str(bool(a_eval_reproduced)).lower()}")
    print(f"B_eval reproduced: {str(bool(b_eval_reproduced)).lower()}")
    print(f"interpolation completed: {str(bool(interpolation_completed)).lower()}")
    print(f"microtrain completed: {str(bool(microtrain_completed)).lower()}")
    print(f"best interpolation alpha: {best_alpha}")
    print(f"deploy_candidate_available: {str(bool(decision_report['deploy_candidate_available'])).lower()}")
    print(f"near_deploy_candidate_available: {str(bool(decision_report['near_deploy_candidate_available'])).lower()}")
    print(f"best candidate summary: {best_candidate}")
    print(f"recommend_stageC_small_full_training: {str(bool(decision_report['recommend_stageC_small_full_training'])).lower()}")
    print(f"recommend_tail_v3: {str(bool(decision_report['recommend_tail_v3'])).lower()}")
    print(f"recommend_stop_tail_refine: {str(bool(decision_report['recommend_stop_tail_refine'])).lower()}")
    print(f"pareto append path: {pareto_append_path}")
    print(f"report path: {report_path}")
    print(f"py_compile passed: {str(bool(py_compile_passed)).lower()}")
    print(
        "结论: "
        + (
            "本轮已经出现 deploy 候选，可谨慎进入更小规模的 StageC 验证。"
            if decision_report["deploy_candidate_available"]
            else "本轮仍以 tradeoff/near-deploy 为主，新点应先并入 Pareto V1.1，再决定是否继续 Tail-v3。"
        )
    )


if __name__ == "__main__":
    main()
