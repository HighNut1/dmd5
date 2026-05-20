from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from checkpoint_trace_eval import evaluate_checkpoint_entries
from drift_metrics import compute_split_drift_metrics
from eval_freezebn_v3 import evaluate_embedding_group, write_eval_tables
from extract_embeddings_freezebn_v3 import extract_group_embeddings
from safety_utils import (
    MODE_LINE,
    RESULTS_DIR,
    ensure_stage_dirs,
    list_stage_files,
    load_stage_config,
    read_json,
    remove_local_pycache,
    set_no_bytecode,
    write_csv,
)
from summarize_freezebn_v3 import build_freezebn_outputs
from train_freezebn_v3 import run_training_group


TRAINING_CURVE_FIELDS = [
    "group_name",
    "epoch",
    "batch_index",
    "global_step",
    "loss_total",
    "loss_original",
    "loss_cls",
    "loss_quant",
    "loss_balance",
    "loss_preserve",
    "loss_cos",
    "loss_sign",
    "loss_scale",
    "loss_genuine",
    "loss_imp",
    "loss_rank",
    "d_ap_mean",
    "d_an_mean",
    "beta",
    "lr",
    "num_pairs",
    "num_triplets",
    "num_positive_pairs",
    "num_negative_pairs",
    "num_users_seen",
    "sampler_status",
    "hard_negative_fraction",
    "freeze_mode",
    "bn_eval_mode",
    "freeze_bn",
    "bn_affine_trainable",
]


def _load_refs(paths: dict[str, str]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, path in paths.items():
        payload[key] = read_json(path) if str(path).endswith(".json") and Path(path).exists() else str(path)
    return payload


def _metric_target_hit(value: Any, target: float, tolerance: float) -> bool:
    try:
        observed = float(value)
    except Exception:
        return False
    return abs(observed - float(target)) <= float(tolerance)


def _r0_reproduced(result: dict[str, Any], config: dict[str, Any]) -> bool:
    targets = config["targets"]
    tol = config["tolerances"]
    return bool(
        result["full_row"]["reproduced"]
        and result["allpairs_row"]["reproduced"]
        and _metric_target_hit(result["allpairs_row"]["overlap_proxy"], targets["overlap_proxy"], tol["overlap_tolerance"])
        and result["frozen_row"]["reproduced"]
        and result["recomputed_row"]["reproduced"]
        and float(result["frozen_row"]["unknown_key_eer"]) <= float(tol["unknown_key_max"])
        and float(result["frozen_row"]["revocation"]) >= float(tol["revocation_min"])
    )


def _z0_reproduced(result: dict[str, Any], train_drift: dict[str, Any], test_drift: dict[str, Any], config: dict[str, Any]) -> bool:
    tol = config["tolerances"]
    return bool(
        _r0_reproduced(result, config)
        and float(train_drift.get("bit_flip_vs_R0", 1.0)) <= float(tol["bit_flip_max"])
        and float(test_drift.get("bit_flip_vs_R0", 1.0)) <= float(tol["bit_flip_max"])
        and float(train_drift.get("z_cosine_mean_vs_R0", 0.0)) >= float(tol["z_cosine_min"])
        and float(test_drift.get("z_cosine_mean_vs_R0", 0.0)) >= float(tol["z_cosine_min"])
    )


def _checkpoint_entry(report: dict[str, Any], checkpoint_tag: str, checkpoint_path: str) -> dict[str, Any]:
    batch_idx = int(str(checkpoint_tag).replace("batch", "")) if str(checkpoint_tag).startswith("batch") else int(report.get("train_batches_run", 0))
    group_cfg = report.get("group_config", {})
    return {
        "group_name": report["group_name"],
        "checkpoint_tag": str(checkpoint_tag),
        "batch_idx": int(batch_idx),
        "checkpoint_path": str(checkpoint_path),
        "lr": group_cfg.get("lr"),
        "beta_mode": group_cfg.get("beta_mode", "fixed"),
        "loss_config": group_cfg.get("loss_config"),
        "freeze_bn": bool(group_cfg.get("freeze_bn", False)),
        "bn_eval_mode": bool(group_cfg.get("bn_eval_mode", False)),
        "bn_affine_trainable": bool(group_cfg.get("bn_affine_trainable", False)),
        "notes": report.get("notes", ""),
    }


def _print_terminal(summary_payload: dict[str, Any], aligned_candidate: dict[str, Any]) -> None:
    print(MODE_LINE)
    print("\n新增文件列表:")
    for item in list_stage_files():
        print(f"- {item}")
    flags = summary_payload["decision_flags"]
    print(f"\naligned checkpoint path: {aligned_candidate['best_checkpoint_path']}")
    print(f"R0 reproduced: {flags['r0_reproduced']}")
    print(f"Z0 aligned reproduced: {flags['z0_aligned_reproduced']}")
    trace_best = summary_payload["group_best_rows"].get("Trace_S4_like")
    print(
        "Trace_S4_like 最佳 checkpoint: "
        f"{None if trace_best is None else trace_best.get('checkpoint_tag')}"
    )
    print("每组 best/last gate EER:")
    for group_name in sorted(summary_payload["group_last_rows"].keys()):
        best_row = summary_payload["group_best_rows"].get(group_name)
        last_row = summary_payload["group_last_rows"].get(group_name)
        print(f"- {group_name}: best={None if best_row is None else best_row.get('full1024_gate_eer')} last={None if last_row is None else last_row.get('full1024_gate_eer')}")
    print("每组 best/last frozen D4:")
    for group_name in sorted(summary_payload["group_last_rows"].keys()):
        best_row = summary_payload["group_best_rows"].get(group_name)
        last_row = summary_payload["group_last_rows"].get(group_name)
        print(f"- {group_name}: best={None if best_row is None else best_row.get('frozen_d4_stolen_eer')} last={None if last_row is None else last_row.get('frozen_d4_stolen_eer')}")
    print("每组 unknown / revocation:")
    for group_name in sorted(summary_payload["group_last_rows"].keys()):
        last_row = summary_payload["group_last_rows"].get(group_name)
        print(f"- {group_name}: unknown={None if last_row is None else last_row.get('unknown_key_eer')} revocation={None if last_row is None else last_row.get('revocation')}")
    print("每组 bit_flip_vs_R0:")
    for group_name in sorted(summary_payload["group_last_rows"].keys()):
        last_row = summary_payload["group_last_rows"].get(group_name)
        print(f"- {group_name}: {None if last_row is None else last_row.get('bit_flip_vs_R0')}")
    print(f"stable_candidate_available: {flags['stable_candidate_available']}")
    print(f"tail_ready_candidate_available: {flags['tail_ready_candidate_available']}")
    print(f"deploy_candidate_available: {flags['deploy_candidate_available']}")
    print(f"recommend_stageB_refine_tail: {flags['recommend_stageB_refine_tail']}")
    print(f"recommend_stageC_small_full_training: {flags['recommend_stageC_small_full_training']}")
    conclusion = (
        "freeze BN remains the strongest direction, but this round still needs more D4 stability repair."
        if not flags["stable_candidate_available"]
        else "freeze BN refinement produced a candidate that can support the next phase."
    )
    print(f"结论: {conclusion}")


def main() -> None:
    set_no_bytecode()
    ensure_stage_dirs()
    config = load_stage_config()
    if str(config["runtime"]["device"]).lower() in {"", "auto"}:
        config["runtime"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    print(MODE_LINE, flush=True)

    stageA_refs = _load_refs(config["stageA_refs"])
    stageB_loader_align_refs = _load_refs(config["stageB_loader_align_refs"])
    stageB_refine_v2_refs = _load_refs(config["stageB_refine_v2_refs"])
    aligned_candidate = stageB_loader_align_refs["best_aligned_candidate_json"]
    baseline_train = config["input_paths"]["baseline_train_embedding_path"]
    baseline_test = config["input_paths"]["baseline_test_embedding_path"]

    r0_result = evaluate_embedding_group(
        group_name="R0_eval",
        checkpoint_tag="baseline",
        train_embedding_path=baseline_train,
        test_embedding_path=baseline_test,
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

    eval_results = [r0_result]
    drift_rows = [r0_train_drift, r0_test_drift]
    training_reports = [{"group_name": "R0_eval", "training_status": "reference", "notes": "baseline embeddings only"}]
    curve_rows: list[dict[str, Any]] = []
    checkpoint_entries: list[dict[str, Any]] = []
    skipped_items: list[str] = []
    trace_rows: list[dict[str, Any]] = []

    r0_ok = _r0_reproduced(r0_result, config)
    z0_result = None
    z0_ok = False
    if r0_ok:
        z0_embeddings = extract_group_embeddings(
            config["input_paths"]["likely_main_checkpoint"],
            group_name="Z0_aligned_no_train",
            checkpoint_tag="no_train",
            batch_size=int(config["runtime"]["extract_batch_size"]),
            num_workers=int(config["runtime"]["extract_num_workers"]),
            beta=float(config["runtime"]["extract_beta"]),
            device=str(config["runtime"]["device"]),
            export_key=str(config["runtime"]["export_key"]),
        )
        z0_result = evaluate_embedding_group(
            group_name="Z0_aligned_no_train",
            checkpoint_tag="no_train",
            train_embedding_path=z0_embeddings["train"],
            test_embedding_path=z0_embeddings["test"],
            config=config,
            frozen_reliability=frozen_reliability,
            frozen_pack_cache=frozen_pack_cache,
        )
        eval_results.append(z0_result)
        z0_train_drift = compute_split_drift_metrics(
            group_name="Z0_aligned_no_train",
            checkpoint_tag="no_train",
            split_name="train",
            current_split=z0_result["train_split"],
            baseline_split=r0_result["train_split"],
        )
        z0_test_drift = compute_split_drift_metrics(
            group_name="Z0_aligned_no_train",
            checkpoint_tag="no_train",
            split_name="test",
            current_split=z0_result["test_split"],
            baseline_split=r0_result["test_split"],
        )
        drift_rows.extend([z0_train_drift, z0_test_drift])
        z0_ok = _z0_reproduced(z0_result, z0_train_drift, z0_test_drift, config)
        training_reports.append(
            {
                "group_name": "Z0_aligned_no_train",
                "training_status": "no_train_pass" if z0_ok else "no_train_failed",
                "notes": "aligned checkpoint extracted with canonical baseline order",
            }
        )
    else:
        skipped_items.append("Z0_aligned_no_train: skipped because R0 reproduction failed")

    enabled_groups = [group for group in config["groups"] if bool(group.get("enabled", False))]
    disabled_groups = [group for group in config["groups"] if not bool(group.get("enabled", False))]
    for group_cfg in disabled_groups:
        training_reports.append(
            {
                "group_name": str(group_cfg["group_name"]),
                "training_status": "skipped_disabled",
                "notes": "not selected in current fallback priority set",
            }
        )
        skipped_items.append(f"{group_cfg['group_name']}: skipped by configured fallback priority")

    if z0_ok:
        for group_cfg in enabled_groups:
            group_name = str(group_cfg["group_name"])
            try:
                report = run_training_group(group_cfg, config, None)
            except Exception as exc:
                report = {
                    "group_name": group_name,
                    "training_status": "failed_exception",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "curve_rows": [],
                    "selected_checkpoint_path": None,
                    "group_config": dict(group_cfg),
                    "notes": "training threw an exception",
                }
            training_reports.append(report)
            curve_rows.extend(report.get("curve_rows", []))
            if report.get("training_status") != "success":
                skipped_items.append(f"{group_name}: training_status={report.get('training_status')}")
                continue
            saved_paths = dict(report.get("saved_checkpoint_paths", {}))
            if report.get("selected_checkpoint_path"):
                saved_paths["last"] = report["selected_checkpoint_path"]
            for checkpoint_tag, checkpoint_path in sorted(saved_paths.items()):
                if not checkpoint_path or not Path(checkpoint_path).exists():
                    continue
                checkpoint_entries.append(_checkpoint_entry(report, checkpoint_tag, checkpoint_path))

        trace_payload = evaluate_checkpoint_entries(
            checkpoint_entries,
            config=config,
            baseline_eval_result=r0_result,
            frozen_reliability=frozen_reliability,
            frozen_pack_cache=frozen_pack_cache,
        )
        eval_results.extend(trace_payload["eval_results"])
        drift_rows.extend(trace_payload["drift_rows"])
        trace_rows = trace_payload["trace_rows"]
        skipped_items.extend(trace_payload["failures"])
    else:
        for group_cfg in enabled_groups:
            training_reports.append(
                {
                    "group_name": str(group_cfg["group_name"]),
                    "training_status": "skipped_loader_gate",
                    "notes": "skipped because Z0 aligned gate failed",
                }
            )
            skipped_items.append(f"{group_cfg['group_name']}: skipped because Z0 aligned gate failed")

    write_eval_tables(eval_results, results_dir=RESULTS_DIR)
    write_csv(Path(RESULTS_DIR) / "drift_metrics.csv", drift_rows)
    write_csv(Path(RESULTS_DIR) / "training_curves.csv", curve_rows, fieldnames=TRAINING_CURVE_FIELDS)
    summary_payload = build_freezebn_outputs(
        config=config,
        stageA_refs=stageA_refs,
        stageB_loader_align_refs=stageB_loader_align_refs,
        stageB_refine_v2_refs=stageB_refine_v2_refs,
        r0_result=r0_result,
        z0_result=z0_result,
        z0_reproduced=z0_ok,
        training_reports=training_reports,
        eval_results=eval_results,
        drift_rows=drift_rows,
        trace_rows=trace_rows,
        checkpoint_entries=checkpoint_entries,
        skipped_items=skipped_items,
    )
    removed = remove_local_pycache()
    if removed:
        print(f"removed local __pycache__: {removed}")
    _print_terminal(summary_payload, aligned_candidate)


if __name__ == "__main__":
    main()
