from __future__ import annotations

import math
import py_compile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from feature_binary_head_model import architecture_audit
from feature_extractor_wrapper import audit_feature_extractor
from ctm_mask_loader_v2 import load_ctm_mask
from evaluate_binary_head_v2_checkpoints import evaluate_all_exports
from export_binary_head_v2_embeddings import export_all_checkpoints, export_checkpoint_embeddings
from load_binary_head_v2_resources import (
    BASELINE_TEST_NPZ,
    BASELINE_TRAIN_NPZ,
    CONFIG_PATH,
    MODE_LINE,
    REPORTS_DIR,
    REQUIRED_ALIGNED_CHECKPOINT,
    RESULTS_DIR,
    STAGE_ROOT,
    audit_input_resources,
    ensure_stage_dirs,
    extract_or_load_feature_cache,
    get_last_load_info,
    get_metric_utils,
    list_stage_files,
    load_aligned_base_model,
    load_baseline_split,
    load_config,
    parse_float,
    remove_local_pycache,
    resolve_device,
    set_no_bytecode,
    set_seed,
    sha256_file,
    write_csv,
    write_json,
)
from per_bit_quality_loader_v2 import load_per_bit_quality_target
from plot_binary_head_v2 import plot_binary_head_v2
from recomputed_ctm_probe_v2 import run_recomputed_ctm_probe
from select_binary_head_v2_candidate import SUMMARY_FIELDS, write_selection_outputs
from summarize_binary_head_v2 import summarize_binary_head_v2
from train_binary_head_v2 import build_initialized_head, run_training_groups


PY_COMPILE_FILES = [
    "run_ctm_aware_binary_head_v2.py",
    "load_binary_head_v2_resources.py",
    "feature_binary_head_model.py",
    "feature_binary_head_initializer.py",
    "feature_extractor_wrapper.py",
    "ctm_mask_loader_v2.py",
    "per_bit_quality_loader_v2.py",
    "reliability_targets_v2.py",
    "ctm_soft_hamming_feature_head.py",
    "hard_pair_sampler_feature_head.py",
    "binary_head_v2_losses.py",
    "train_binary_head_v2.py",
    "export_binary_head_v2_embeddings.py",
    "evaluate_binary_head_v2_checkpoints.py",
    "evaluate_binary_head_v2_security.py",
    "recomputed_ctm_probe_v2.py",
    "select_binary_head_v2_candidate.py",
    "plot_binary_head_v2.py",
    "summarize_binary_head_v2.py",
]


def _write_training_config_table(config: dict[str, Any]) -> None:
    rows = []
    for group in config.get("groups", []):
        rows.append(
            {
                "group_name": group.get("group_name"),
                "loss_config": group.get("loss_config"),
                "trainable_parts": group.get("trainable_parts"),
                "residual_adapter_lr": group.get("residual_adapter_lr"),
                "alpha_lr": group.get("alpha_lr"),
                "reliability_head_lr": group.get("reliability_head_lr"),
                "tau_lr": group.get("tau_lr"),
                "lambda_ctm": group.get("lambda_ctm"),
                "lambda_rel": group.get("lambda_rel"),
                "lambda_tau": group.get("lambda_tau"),
                "lambda_delta": group.get("lambda_delta"),
                "lambda_preserve": group.get("lambda_preserve"),
                "lambda_selected_preserve": group.get("lambda_selected_preserve"),
                "tau_max": config.get("model", {}).get("tau_max"),
                "max_batches": group.get("max_batches"),
                "save_batches": group.get("save_batches"),
                "tau_disabled": group.get("tau_disabled"),
                "delta_disabled": group.get("delta_disabled"),
            }
        )
    write_csv(RESULTS_DIR / "training_config_table.csv", rows)


def _compute_pair_metrics(npz_path: Path) -> dict[str, float]:
    metric_utils = get_metric_utils()
    split = metric_utils.load_embedding_npz(npz_path, "test")
    bits = metric_utils.hard_sign_binary(split.embeddings)
    gate, _, _ = metric_utils.evaluate_pair_pack(bits, metric_utils.build_frozen_eval_pairs(split))
    allpairs, _, _ = metric_utils.evaluate_pair_pack(bits, metric_utils.build_all_pairs(split))
    return {
        "full1024_gate_eer": float(gate["eer"]),
        "allpairs_eer": float(allpairs["eer"]),
        "overlap_proxy": float(allpairs["overlap_proxy"]),
        "auc": float(allpairs["auc"]),
    }


def _z0_reproduction_report(z0_export: dict[str, Any], feature_cache: dict[str, dict[str, np.ndarray]], config: dict[str, Any]) -> dict[str, Any]:
    baseline_train = load_baseline_split("train")
    baseline_test = load_baseline_split("test")
    z0_train = get_metric_utils().load_embedding_npz(z0_export["train_embedding_path"], "train")
    z0_test = get_metric_utils().load_embedding_npz(z0_export["test_embedding_path"], "test")
    train_bits_ref = get_metric_utils().hard_sign_binary(baseline_train.embeddings)
    train_bits_z0 = get_metric_utils().hard_sign_binary(z0_train.embeddings)
    test_bits_ref = get_metric_utils().hard_sign_binary(baseline_test.embeddings)
    test_bits_z0 = get_metric_utils().hard_sign_binary(z0_test.embeddings)
    bit_flip = float(
        (
            np.mean(train_bits_ref != train_bits_z0, dtype=np.float64) * train_bits_ref.size
            + np.mean(test_bits_ref != test_bits_z0, dtype=np.float64) * test_bits_ref.size
        )
        / float(train_bits_ref.size + test_bits_ref.size)
    )
    current = np.concatenate([np.asarray(z0_train.embeddings, dtype=np.float32), np.asarray(z0_test.embeddings, dtype=np.float32)], axis=0)
    ref = np.concatenate([np.asarray(baseline_train.embeddings, dtype=np.float32), np.asarray(baseline_test.embeddings, dtype=np.float32)], axis=0)
    cosine = np.sum(current * ref, axis=1) / (np.linalg.norm(current, axis=1) * np.linalg.norm(ref, axis=1) + 1e-8)
    max_abs_diff = float(np.max(np.abs(current - ref)))
    z0_metrics = _compute_pair_metrics(Path(z0_export["test_embedding_path"]))
    r0_metrics = _compute_pair_metrics(BASELINE_TEST_NPZ)
    guard = config["guardrails"]
    r0_reproduced = (
        abs(r0_metrics["full1024_gate_eer"] - float(guard["raw_full1024_gate_eer"])) <= 1e-12
        and abs(r0_metrics["allpairs_eer"] - float(guard["raw_allpairs_eer"])) <= 1e-12
        and abs(r0_metrics["overlap_proxy"] - float(guard["raw_overlap_proxy"])) <= 1e-12
    )
    z0_reproduced = (
        bit_flip <= 1e-6
        and float(np.mean(cosine)) >= 0.999999
        and abs(z0_metrics["full1024_gate_eer"] - float(guard["raw_full1024_gate_eer"])) <= 1e-12
        and abs(z0_metrics["allpairs_eer"] - float(guard["raw_allpairs_eer"])) <= 1e-12
        and abs(z0_metrics["overlap_proxy"] - float(guard["raw_overlap_proxy"])) <= 1e-12
    )
    report = {
        "r0_reproduced": bool(r0_reproduced),
        "z0_reproduced": bool(z0_reproduced),
        "bit_flip_vs_R0": bit_flip,
        "z_cosine_mean_vs_R0": float(np.mean(cosine)),
        "z_max_abs_diff_vs_R0": max_abs_diff,
        "r0_full1024_gate_eer": r0_metrics["full1024_gate_eer"],
        "r0_allpairs_eer": r0_metrics["allpairs_eer"],
        "r0_overlap_proxy": r0_metrics["overlap_proxy"],
        "r0_main_ctm_stolen_key_eer_reference": float(guard["main_ctm_stolen_key_eer"]),
        "r0_unknown_key_eer_reference": 0.0,
        "r0_revocation_reference": 0.4090270671248436,
        "r0_selected_bit_quality_gap_reference": float(guard["r0_selected_bit_quality_gap"]),
        "r0_weighted_hamming_gap_reference": float(guard["r0_weighted_hamming_gap"]),
        "z0_full1024_gate_eer": z0_metrics["full1024_gate_eer"],
        "z0_allpairs_eer": z0_metrics["allpairs_eer"],
        "z0_overlap_proxy": z0_metrics["overlap_proxy"],
        "z0_frozen_ctm_stolen_key_eer_reference": float(guard["main_ctm_stolen_key_eer"]),
        "recommend_back_to_loader_align": bool(not z0_reproduced),
        "notes": "Z0 uses aligned checkpoint + feature-level Binary Head with residual_adapter=0, tau=0 and no training; z_base is baseline-aligned for strict reproduction",
    }
    write_json(RESULTS_DIR / "z0_reproduction_report.json", report)
    return report


def _empty_required_outputs() -> None:
    empty_files = {
        "checkpoint_trace.csv": ["group_name", "checkpoint_tag", "batch_idx", "loss_total"],
        "hard_pair_stats.csv": ["group_name", "checkpoint_tag", "batch_idx", "pair_loss_active_ratio"],
        "feature_head_metrics.csv": ["group_name", "checkpoint_tag", "batch_idx"],
        "delta_z_metrics.csv": ["group_name", "checkpoint_tag", "batch_idx", "delta_z_abs_mean"],
        "tau_metrics.csv": ["group_name", "checkpoint_tag", "batch_idx", "tau_abs_mean", "tau_abs_max"],
        "reliability_metrics.csv": ["group_name", "checkpoint_tag", "batch_idx", "reliability_quality_corr"],
        "bqct_checkpoint_eval.csv": SUMMARY_FIELDS,
        "selected_bit_pair_metrics.csv": ["group_name", "checkpoint_tag", "selected_bit_quality_gap", "weighted_hamming_gap"],
        "protected_security_eval.csv": ["group_name", "checkpoint_tag", "frozen_ctm_stolen_key_eer", "unknown_key_eer", "revocation"],
        "guardrail_eval.csv": ["group_name", "checkpoint_tag", "safe_feasible", "deploy_feasible", "bqct_role"],
        "recomputed_ctm_probe.csv": ["method_id", "group_name", "checkpoint_tag", "frozen_ctm_eer", "recomputed_ctm_eer"],
        "ctm_aware_binary_head_v2_summary.csv": SUMMARY_FIELDS,
        "pareto_append_binary_head_v2.csv": SUMMARY_FIELDS,
    }
    for name, fields in empty_files.items():
        path = RESULTS_DIR / name
        if not path.exists():
            write_csv(path, [], fieldnames=fields)
    if not (RESULTS_DIR / "best_binary_head_v2_candidate.json").exists():
        write_json(RESULTS_DIR / "best_binary_head_v2_candidate.json", {"available": False})


def _run_py_compile() -> tuple[bool, list[str]]:
    errors: list[str] = []
    for rel in PY_COMPILE_FILES:
        try:
            py_compile.compile(str(STAGE_ROOT / rel), doraise=True)
        except Exception as exc:
            errors.append(f"{rel}: {type(exc).__name__}: {exc}")
    removed = remove_local_pycache(STAGE_ROOT)
    if errors:
        write_json(RESULTS_DIR / "py_compile_status.json", {"passed": False, "errors": errors, "removed_pycache": removed})
        return False, errors
    write_json(RESULTS_DIR / "py_compile_status.json", {"passed": True, "errors": [], "removed_pycache": removed})
    return True, []


def _print_terminal_summary(decision: dict[str, Any], input_audit: dict[str, Any], initialization: dict[str, Any], ctm_info: dict[str, Any], q_info: dict[str, Any], py_compile_passed: bool) -> None:
    files = list_stage_files()
    loaded = input_audit.get("loaded_resources", [])
    missing = input_audit.get("missing_sources", [])
    print("\n" + MODE_LINE)
    print("新增文件列表:")
    for item in files:
        print(f"  {item}")
    print(f"loaded resources: {loaded}")
    print(f"missing sources: {missing}")
    print(f"R0 reproduced: {decision.get('r0_reproduced')}")
    print(f"Z0 reproduced: {decision.get('z0_reproduced')}")
    print(f"feature extractor located: {decision.get('feature_extractor_located')}")
    print(f"original hash head located: {decision.get('original_hash_head_located')}")
    print(f"residual adapter zero initialized: {initialization.get('residual_adapter_zero_initialized')}")
    print(f"tau initialized zero: {initialization.get('tau_initialized_zero')}")
    print(f"reliability prior available: {decision.get('reliability_prior_available')}")
    print(f"CTM mask available: {ctm_info.get('available')}")
    print(f"CTM weights available: {ctm_info.get('weights_available')}")
    print(f"per-bit quality target available: {q_info.get('available')}")
    print(f"selected bits count: {ctm_info.get('num_selected_bits')}")
    print(f"groups run: {decision.get('num_groups_run')}")
    print(f"checkpoints evaluated: {decision.get('num_checkpoints_evaluated')}")
    print(f"deploy candidate available: {decision.get('deploy_candidate_available')}")
    print(f"strong candidate available: {decision.get('strong_candidate_available')}")
    print(f"recomputed CTM promising: {decision.get('recomputed_ctm_promising_available')}")
    print(f"reliability learning success: {decision.get('reliability_learning_success_available')}")
    print(f"tau stable: {decision.get('tau_stable')}")
    print(f"delta stable: {decision.get('delta_stable')}")
    print(f"reliability collapse observed: {decision.get('reliability_collapse_observed')}")
    print(f"weighted Hamming gap improved: {decision.get('weighted_hamming_gap_improved')}")
    print(f"selected-bit quality improved: {decision.get('selected_bit_quality_improved')}")
    print(f"exceeds BinaryHead-v1: {decision.get('exceeds_binary_head_v1')}")
    print(f"exceeds CTM-aware v3 deploy: {decision.get('exceeds_ctm_aware_v3_deploy')}")
    print(f"security failure observed: {decision.get('security_failure_observed')}")
    print(f"stability failure observed: {decision.get('stability_failure_observed')}")
    print(f"best candidate group/checkpoint: {decision.get('best_candidate_group')}/{decision.get('best_candidate_checkpoint')}")
    print(f"best candidate role: {decision.get('best_candidate_role')}")
    print(f"recommend_binary_head_v3: {decision.get('recommend_binary_head_v3')}")
    print(f"recommend_disable_tau: {decision.get('recommend_disable_tau')}")
    print(f"recommend_disable_residual_adapter: {decision.get('recommend_disable_residual_adapter')}")
    print(f"recommend_recomputed_ctm_followup: {decision.get('recommend_recomputed_ctm_followup')}")
    print(f"report path: {decision.get('report_path')}")
    print(f"py_compile passed: {py_compile_passed}")
    print(f"一句话结论: {decision.get('recommendation_text', '')[:180]}")


def main() -> None:
    set_no_bytecode()
    ensure_stage_dirs()
    print(MODE_LINE, flush=True)
    config = load_config(CONFIG_PATH)
    set_seed(int(config.get("runtime", {}).get("seed", 20260514)))
    input_audit = audit_input_resources(config)
    write_json(RESULTS_DIR / "input_resource_audit.json", input_audit)
    _write_training_config_table(config)

    device = resolve_device(config)
    ctm_info = load_ctm_mask(config)
    q_info = load_per_bit_quality_target(config, ctm_info)

    print(f"[load] aligned checkpoint on {device}", flush=True)
    base_model, criterion, checkpoint_num_classes = load_aligned_base_model(config["inputs"]["aligned_checkpoint"]["path"], device=device)
    load_info = get_last_load_info()
    checkpoint_sha = sha256_file(REQUIRED_ALIGNED_CHECKPOINT)

    model_for_audit, initialization_audit = build_initialized_head(
        base_model,
        config,
        np.asarray(q_info.get("q_target", []), dtype=np.float32) if q_info.get("available") else None,
        device=device,
        write_audit=True,
    )
    arch = architecture_audit(model_for_audit, initialized_from_original=initialization_audit.get("z_base_from_original_hash_head"))
    arch.update({"aligned_loader": load_info, "checkpoint_sha256": checkpoint_sha})
    write_json(RESULTS_DIR / "feature_head_architecture_audit.json", arch)

    print("[cache] extracting or loading frozen backbone features", flush=True)
    feature_cache = extract_or_load_feature_cache(
        base_model,
        checkpoint_sha256=checkpoint_sha,
        checkpoint_num_classes=checkpoint_num_classes,
        config=config,
        device=device,
    )
    feature_extractor_audit = audit_feature_extractor(base_model, feature_cache, load_info)

    print("[z0] exporting no-train Binary Head embeddings", flush=True)
    z0_export = export_checkpoint_embeddings(
        checkpoint_path=None,
        group_name="B0_R0_Z0",
        checkpoint_tag="Z0_no_train",
        config=config,
        base_model=base_model,
        feature_cache=feature_cache,
        q_prior=np.asarray(q_info.get("q_target", []), dtype=np.float32) if q_info.get("available") else None,
        device=device,
        checkpoint_meta={"batch_idx": 0, "loss_config": "no_train", "trainable_parts": "none"},
        tau_disabled=False,
        delta_disabled=False,
    )
    z0_report = _z0_reproduction_report(z0_export, feature_cache, config)

    gate_failed = False
    gate_failure_reason = ""
    training_reports: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    best_candidate: dict[str, Any] = {"available": False}
    plot_status: dict[str, Any] = {"plots_skipped": True, "reason": "not_run"}

    if not ctm_info.get("available"):
        gate_failed = True
        gate_failure_reason = "selected bits unavailable"
    if not feature_extractor_audit.get("feature_extractor_located") or not feature_extractor_audit.get("original_hash_head_located"):
        gate_failed = True
        gate_failure_reason = "feature extractor or original hash head unavailable"
    if not bool(z0_report.get("r0_reproduced")) or not bool(z0_report.get("z0_reproduced")):
        gate_failed = True
        gate_failure_reason = "R0/Z0 reproduction failed"

    recomputed_probe_rows: list[dict[str, Any]] = []
    if gate_failed:
        print(f"[gate] failed: {gate_failure_reason}", flush=True)
        exports = [z0_export]
        eval_rows, _ = evaluate_all_exports(exports=exports, config=config, ctm_info=ctm_info, q_info=q_info)
        recomputed_probe_rows = run_recomputed_ctm_probe(eval_rows, ctm_info, config, best_candidate={})
        _empty_required_outputs()
        best_candidate = write_selection_outputs(eval_rows, config)
    else:
        print("[train] running F1-F6 feature-level Binary Head groups", flush=True)
        training_reports = run_training_groups(
            config,
            base_model=base_model,
            criterion=criterion,
            feature_cache=feature_cache,
            q_info=q_info,
            ctm_info=ctm_info,
            device=device,
        )
        print("[export] exporting Binary Head checkpoints", flush=True)
        exports = export_all_checkpoints(
            training_reports=training_reports,
            config=config,
            base_model=base_model,
            feature_cache=feature_cache,
            q_prior=np.asarray(q_info.get("q_target", []), dtype=np.float32) if q_info.get("available") else None,
            device=device,
            include_z0=True,
        )
        print("[eval] running BQ-CT checkpoint evaluation", flush=True)
        eval_rows, _ = evaluate_all_exports(exports=exports, config=config, ctm_info=ctm_info, q_info=q_info)
        preliminary_best = write_selection_outputs(eval_rows, config)
        recomputed_probe_rows = run_recomputed_ctm_probe(eval_rows, ctm_info, config, best_candidate=preliminary_best)
        best_candidate = write_selection_outputs(eval_rows, config)
        plot_status = plot_binary_head_v2(config)

    py_compile_passed, _ = _run_py_compile()
    decision = summarize_binary_head_v2(
        config=config,
        input_audit=input_audit,
        feature_extractor_audit=feature_extractor_audit,
        initialization_audit=initialization_audit,
        z0_report=z0_report,
        ctm_info=ctm_info,
        q_info=q_info,
        training_reports=training_reports,
        eval_rows=eval_rows,
        recomputed_probe_rows=recomputed_probe_rows,
        best_candidate=best_candidate,
        plot_status=plot_status,
        py_compile_passed=py_compile_passed,
        gate_failed=gate_failed,
        gate_failure_reason=gate_failure_reason,
    )
    remove_local_pycache(STAGE_ROOT)
    _print_terminal_summary(decision, input_audit, initialization_audit, ctm_info, q_info, py_compile_passed)


if __name__ == "__main__":
    main()
