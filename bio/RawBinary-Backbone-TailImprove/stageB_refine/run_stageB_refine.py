from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from drift_metrics import compute_split_drift_metrics
from eval_stageB_refine import evaluate_embedding_group, write_eval_tables
from extract_embeddings_stageB_refine import extract_group_embeddings
from hard_negative_miner import build_hard_negative_pool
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
from summarize_stageB_refine import build_stageB_refine_outputs
from train_stageB_refine import run_training_group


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
]


def _load_refs(paths: dict[str, str]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, path in paths.items():
        payload[key] = read_json(path) if str(path).endswith(".json") and Path(path).exists() else str(path)
    return payload


def _reproduced_gate(result: dict[str, Any]) -> bool:
    return bool(
        result["full_row"]["reproduced"]
        and result["allpairs_row"]["reproduced"]
        and result["frozen_row"]["reproduced"]
        and float(result["frozen_row"]["unknown_key_eer"]) <= 0.001
        and float(result["frozen_row"]["revocation"]) >= 0.396
    )


def _checkpoint_trace_row(result: dict[str, Any], drift_row: dict[str, Any], checkpoint_path: str) -> dict[str, Any]:
    return {
        "group_name": str(result["group_name"]),
        "checkpoint_tag": str(result["checkpoint_tag"]),
        "checkpoint_path": str(checkpoint_path),
        "full1024_gate_eer": float(result["full_row"]["eer"]),
        "allpairs_eer": float(result["allpairs_row"]["eer"]),
        "frozen_d4_stolen_eer": float(result["frozen_row"]["large_100_stolen_key_eer"]),
        "unknown_key_eer": float(result["frozen_row"]["unknown_key_eer"]),
        "revocation": float(result["frozen_row"]["revocation"]),
        "bit_flip_vs_R0": drift_row.get("bit_flip_vs_R0"),
        "high_conf_bit_flip_020_vs_R0": drift_row.get("high_conf_bit_flip_020_vs_R0"),
        "notes": "",
    }


def _print_terminal(summary_payload: dict[str, Any], training_reports: list[dict[str, Any]]) -> None:
    print(MODE_LINE)
    print("\n新增文件列表:")
    for item in list_stage_files():
        print(f"- {item}")
    flags = summary_payload["decision_flags"]
    print(f"\nR0 reproduced: {flags['r0_reproduced']}")
    print(f"Z0 no-train reproduced: {flags['z0_no_train_reproduced']}")
    print("每组训练状态:")
    for report in training_reports:
        print(f"- {report['group_name']}: {report['training_status']}")
    print("每组 gate EER:")
    for row in summary_payload["summary_rows"]:
        print(f"- {row['group_name']}[{row['checkpoint_tag']}]: {row['full1024_gate_eer']}")
    print("每组 frozen D4:")
    for row in summary_payload["summary_rows"]:
        print(f"- {row['group_name']}[{row['checkpoint_tag']}]: {row['frozen_d4_stolen_eer']}")
    print("每组 unknown / revocation:")
    for row in summary_payload["summary_rows"]:
        print(f"- {row['group_name']}[{row['checkpoint_tag']}]: unknown={row['unknown_key_eer']} revocation={row['revocation']}")
    print("每组 bit_flip_vs_R0:")
    for row in summary_payload["summary_rows"]:
        print(f"- {row['group_name']}[{row['checkpoint_tag']}]: {row['bit_flip_vs_R0']}")
    print("每组 high_conf_bit_flip_020:")
    for row in summary_payload["summary_rows"]:
        print(f"- {row['group_name']}[{row['checkpoint_tag']}]: {row['high_conf_bit_flip_020_vs_R0']}")
    print(f"stable_candidate_available: {flags['stable_candidate_available']}")
    print(f"strong_stable_candidate_available: {flags['strong_stable_candidate_available']}")
    print(f"deploy_candidate_available: {flags['deploy_candidate_available']}")
    print(f"recommend_stageB_refine_tail: {flags['recommend_stageB_refine_tail']}")
    print(f"recommend_stageC_full_training: {flags['recommend_stageC_full_training']}")
    conclusion = (
        "StageB-Refine found a stable path forward."
        if flags["stageB_refine_valid"] and flags["loader_export_ok"]
        else "StageB-Refine stopped at the loader/export stability gate."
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
    stageB_refs = _load_refs(config["stageB_refs"])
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
    checkpoint_trace_rows = [_checkpoint_trace_row(r0_result, r0_test_drift, baseline_test)]
    training_reports: list[dict[str, Any]] = [
        {
            "group_name": "R0_eval",
            "training_status": "reference",
            "notes": "baseline embeddings only",
        }
    ]
    curve_rows: list[dict[str, Any]] = []
    skipped_items: list[str] = []

    z0_result = None
    if _reproduced_gate(r0_result):
        z0_embeddings = extract_group_embeddings(
            config["input_paths"]["likely_main_checkpoint"],
            group_name="Z0_load_extract_no_train",
            checkpoint_tag="no_train",
            batch_size=int(config["runtime"]["extract_batch_size"]),
            num_workers=int(config["runtime"]["extract_num_workers"]),
            beta=float(config["runtime"]["extract_beta"]),
            device=str(config["runtime"]["device"]),
            export_key=str(config["runtime"]["export_key"]),
        )
        z0_result = evaluate_embedding_group(
            group_name="Z0_load_extract_no_train",
            checkpoint_tag="no_train",
            train_embedding_path=z0_embeddings["train"],
            test_embedding_path=z0_embeddings["test"],
            config=config,
            frozen_reliability=frozen_reliability,
            frozen_pack_cache=frozen_pack_cache,
        )
        eval_results.append(z0_result)
        z0_train_drift = compute_split_drift_metrics(
            group_name="Z0_load_extract_no_train",
            checkpoint_tag="no_train",
            split_name="train",
            current_split=z0_result["train_split"],
            baseline_split=r0_result["train_split"],
        )
        z0_test_drift = compute_split_drift_metrics(
            group_name="Z0_load_extract_no_train",
            checkpoint_tag="no_train",
            split_name="test",
            current_split=z0_result["test_split"],
            baseline_split=r0_result["test_split"],
        )
        drift_rows.extend([z0_train_drift, z0_test_drift])
        checkpoint_trace_rows.append(_checkpoint_trace_row(z0_result, z0_test_drift, config["input_paths"]["likely_main_checkpoint"]))
        training_reports.append(
            {
                "group_name": "Z0_load_extract_no_train",
                "training_status": "no_train",
                "notes": "checkpoint loaded and embeddings exported without any training step",
            }
        )
    else:
        skipped_items.extend([f"{group['group_name']}: skipped because R0 gate failed" for group in config["groups"]])

    if z0_result is not None and _reproduced_gate(z0_result):
        hard_pool_summary = build_hard_negative_pool(
            baseline_train,
            topk=int(config["hard_negative"]["topk"]),
            samples_per_user_pair=int(config["hard_negative"]["samples_per_user_pair"]),
            seed=int(config["runtime"]["seed"]),
        )
        for group_cfg in config["groups"]:
            group_name = str(group_cfg["group_name"])
            if not bool(group_cfg.get("enabled", True)):
                skipped_items.append(f"{group_name}: disabled by config priority")
                training_reports.append({"group_name": group_name, "training_status": "skipped_disabled", "notes": "disabled by config priority"})
                continue
            try:
                report = run_training_group(group_cfg, config, hard_pool_summary["pool"])
            except Exception as exc:
                report = {
                    "group_name": group_name,
                    "group_config": dict(group_cfg),
                    "training_status": "failed_exception",
                    "failure_reason": str(exc),
                    "selected_checkpoint_path": None,
                    "notes": "",
                    "curve_rows": [],
                }
            training_reports.append(report)
            curve_rows.extend(report.get("curve_rows", []))
            checkpoint_path = report.get("selected_checkpoint_path")
            if report.get("training_status") != "success" or not checkpoint_path or not Path(checkpoint_path).exists():
                skipped_items.append(f"{group_name}: no valid checkpoint for extraction/eval")
                continue
            embeddings = extract_group_embeddings(
                checkpoint_path,
                group_name=group_name,
                checkpoint_tag="last",
                batch_size=int(config["runtime"]["extract_batch_size"]),
                num_workers=int(config["runtime"]["extract_num_workers"]),
                beta=float(config["runtime"]["extract_beta"]),
                device=str(config["runtime"]["device"]),
                export_key=str(config["runtime"]["export_key"]),
            )
            result = evaluate_embedding_group(
                group_name=group_name,
                checkpoint_tag="last",
                train_embedding_path=embeddings["train"],
                test_embedding_path=embeddings["test"],
                config=config,
                frozen_reliability=frozen_reliability,
                frozen_pack_cache=frozen_pack_cache,
            )
            eval_results.append(result)
            train_drift = compute_split_drift_metrics(
                group_name=group_name,
                checkpoint_tag="last",
                split_name="train",
                current_split=result["train_split"],
                baseline_split=r0_result["train_split"],
            )
            test_drift = compute_split_drift_metrics(
                group_name=group_name,
                checkpoint_tag="last",
                split_name="test",
                current_split=result["test_split"],
                baseline_split=r0_result["test_split"],
            )
            drift_rows.extend([train_drift, test_drift])
            checkpoint_trace_rows.append(_checkpoint_trace_row(result, test_drift, checkpoint_path))
    else:
        for group_cfg in config["groups"]:
            group_name = str(group_cfg["group_name"])
            training_reports.append(
                {
                    "group_name": group_name,
                    "training_status": "skipped_loader_gate",
                    "notes": "skipped because Z0_load_extract_no_train failed the reproduction gate",
                }
            )
            skipped_items.append(f"{group_name}: skipped because Z0 no-train gate failed")

    write_eval_tables(eval_results, results_dir=RESULTS_DIR)
    write_csv(Path(RESULTS_DIR) / "drift_metrics.csv", drift_rows)
    write_csv(Path(RESULTS_DIR) / "training_curves.csv", curve_rows, fieldnames=TRAINING_CURVE_FIELDS)
    summary_payload = build_stageB_refine_outputs(
        config=config,
        stageA_refs=stageA_refs,
        stageB_refs=stageB_refs,
        r0_result=r0_result,
        z0_result=z0_result,
        training_reports=training_reports,
        eval_results=eval_results,
        drift_rows=drift_rows,
        checkpoint_trace_rows=checkpoint_trace_rows,
        skipped_items=skipped_items,
    )
    removed = remove_local_pycache()
    if removed:
        print(f"removed local __pycache__: {removed}")
    _print_terminal(summary_payload, training_reports)


if __name__ == "__main__":
    main()

