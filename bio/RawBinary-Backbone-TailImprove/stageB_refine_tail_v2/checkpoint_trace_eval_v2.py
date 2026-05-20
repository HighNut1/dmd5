from __future__ import annotations

from typing import Any

from d4_selected_preservation import compute_d4_selected_bit_drift
from drift_metrics import compute_split_drift_metrics
from evaluate_tail_v2 import evaluate_embedding_group
from export_embeddings_v2 import export_checkpoint_embeddings


def evaluate_checkpoint_entries(
    entries: list[dict[str, Any]],
    *,
    config: dict[str, Any],
    baseline_eval_result: dict[str, Any],
    frozen_reliability,
    frozen_pack_cache,
    selected_mask,
) -> dict[str, Any]:
    eval_results: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    selected_drift_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for entry in entries:
        checkpoint_path = str(entry["checkpoint_path"])
        group_name = str(entry["group_name"])
        checkpoint_tag = str(entry["checkpoint_tag"])
        try:
            embeddings = export_checkpoint_embeddings(
                checkpoint_path,
                group_name=group_name,
                checkpoint_tag=checkpoint_tag,
                batch_size=int(config["runtime"]["extract_batch_size"]),
                num_workers=int(config["runtime"]["extract_num_workers"]),
                beta=float(config["runtime"]["extract_beta"]),
                device=str(config["runtime"]["device"]),
                export_key=str(config["runtime"]["export_key"]),
            )
            result = evaluate_embedding_group(
                group_name=group_name,
                checkpoint_tag=checkpoint_tag,
                train_embedding_path=embeddings["train"],
                test_embedding_path=embeddings["test"],
                config=config,
                frozen_reliability=frozen_reliability,
                frozen_pack_cache=frozen_pack_cache,
            )
            train_drift = compute_split_drift_metrics(
                group_name=group_name,
                checkpoint_tag=checkpoint_tag,
                split_name="train",
                current_split=result["train_split"],
                baseline_split=baseline_eval_result["train_split"],
            )
            test_drift = compute_split_drift_metrics(
                group_name=group_name,
                checkpoint_tag=checkpoint_tag,
                split_name="test",
                current_split=result["test_split"],
                baseline_split=baseline_eval_result["test_split"],
            )
            selected_drift = compute_d4_selected_bit_drift(
                group_name=group_name,
                checkpoint_tag=checkpoint_tag,
                current_split=result["test_split"],
                baseline_split=baseline_eval_result["test_split"],
                selected_mask=selected_mask,
            )
            eval_results.append(result)
            drift_rows.extend([train_drift, test_drift])
            selected_drift_rows.append(selected_drift)
            trace_rows.append(
                {
                    "group_name": group_name,
                    "checkpoint_tag": checkpoint_tag,
                    "batch_idx": entry.get("batch_idx"),
                    "init_checkpoint": entry.get("init_checkpoint"),
                    "checkpoint_path": checkpoint_path,
                    "lr": entry.get("lr"),
                    "loss_config": entry.get("loss_config"),
                    "freeze_bn": entry.get("freeze_bn"),
                    "source_kind": entry.get("source_kind", "checkpoint"),
                    "alpha": entry.get("alpha"),
                    "full1024_gate_eer": result["full_row"]["eer"],
                    "allpairs_eer": result["allpairs_row"]["eer"],
                    "genuine_p95": result["allpairs_row"]["genuine_p95"],
                    "impostor_p5": result["allpairs_row"]["impostor_p5"],
                    "overlap_proxy": result["allpairs_row"]["overlap_proxy"],
                    "frozen_d4_stolen_eer": result["frozen_row"]["large_100_stolen_key_eer"],
                    "recomputed_d4_stolen_eer": result["recomputed_row"]["large_100_stolen_key_eer"],
                    "unknown_key_eer": result["frozen_row"]["unknown_key_eer"],
                    "revocation": result["frozen_row"]["revocation"],
                    "z_cosine_vs_R0": test_drift.get("z_cosine_mean_vs_R0"),
                    "bit_flip_vs_R0": test_drift.get("bit_flip_vs_R0"),
                    "high_conf_bit_flip_010_vs_R0": test_drift.get("high_conf_bit_flip_010_vs_R0"),
                    "high_conf_bit_flip_020_vs_R0": test_drift.get("high_conf_bit_flip_020_vs_R0"),
                    "d4_selected_bit_flip_vs_R0": selected_drift.get("d4_selected_bit_flip_vs_R0"),
                    "d4_selected_high_conf_flip_vs_R0": selected_drift.get("d4_selected_high_conf_flip_vs_R0"),
                    "d4_selected_near_zero_ratio": selected_drift.get("d4_selected_near_zero_ratio"),
                    "near_zero_ratio_010": test_drift.get("near_zero_ratio_010"),
                    "abs_z_mean_ratio_vs_R0": test_drift.get("abs_z_mean_ratio_vs_R0"),
                    "z_std_ratio_vs_R0": test_drift.get("z_std_ratio_vs_R0"),
                    "candidate_status": "",
                    "notes": entry.get("notes", ""),
                }
            )
        except Exception as exc:
            failures.append(f"{group_name}[{checkpoint_tag}]: {type(exc).__name__}: {exc}")
            trace_rows.append(
                {
                    "group_name": group_name,
                    "checkpoint_tag": checkpoint_tag,
                    "batch_idx": entry.get("batch_idx"),
                    "init_checkpoint": entry.get("init_checkpoint"),
                    "checkpoint_path": checkpoint_path,
                    "lr": entry.get("lr"),
                    "loss_config": entry.get("loss_config"),
                    "freeze_bn": entry.get("freeze_bn"),
                    "source_kind": entry.get("source_kind", "checkpoint"),
                    "alpha": entry.get("alpha"),
                    "full1024_gate_eer": None,
                    "allpairs_eer": None,
                    "genuine_p95": None,
                    "impostor_p5": None,
                    "overlap_proxy": None,
                    "frozen_d4_stolen_eer": None,
                    "recomputed_d4_stolen_eer": None,
                    "unknown_key_eer": None,
                    "revocation": None,
                    "z_cosine_vs_R0": None,
                    "bit_flip_vs_R0": None,
                    "high_conf_bit_flip_010_vs_R0": None,
                    "high_conf_bit_flip_020_vs_R0": None,
                    "d4_selected_bit_flip_vs_R0": None,
                    "d4_selected_high_conf_flip_vs_R0": None,
                    "d4_selected_near_zero_ratio": None,
                    "near_zero_ratio_010": None,
                    "abs_z_mean_ratio_vs_R0": None,
                    "z_std_ratio_vs_R0": None,
                    "candidate_status": "eval_failed",
                    "notes": f"{entry.get('notes', '')} | {type(exc).__name__}: {exc}".strip(" |"),
                }
            )

    return {
        "eval_results": eval_results,
        "drift_rows": drift_rows,
        "trace_rows": trace_rows,
        "selected_drift_rows": selected_drift_rows,
        "failures": failures,
    }
