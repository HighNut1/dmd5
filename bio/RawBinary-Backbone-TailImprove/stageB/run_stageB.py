from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from eval_stageB import evaluate_embedding_group, write_eval_tables
from extract_embeddings_stageB import extract_group_embeddings
from hard_negative_miner import build_hard_negative_pool, hard_negative_report_row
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
from summarize_stageB import build_stageB_outputs
from train_stageB_tailaware import run_training_group


TRAINING_CURVE_FIELDS = [
    "group_name",
    "epoch",
    "batch_index",
    "loss_total",
    "loss_original",
    "loss_cls",
    "loss_quant",
    "loss_balance",
    "loss_genuine",
    "loss_imp",
    "loss_rank",
    "loss_near_zero",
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
]


def _load_stageA_refs(config: dict[str, Any]) -> dict[str, Any]:
    refs: dict[str, Any] = {}
    for key, path in config["stageA_refs"].items():
        refs[key] = read_json(path) if str(path).endswith(".json") and Path(path).exists() else str(path)
    return refs


def _r0_gate_passed(r0_result: dict[str, Any]) -> bool:
    return bool(
        r0_result["full_row"]["reproduced"]
        and r0_result["allpairs_row"]["reproduced"]
        and r0_result["frozen_row"]["reproduced"]
        and float(r0_result["frozen_row"]["unknown_key_eer"]) <= 0.001
        and float(r0_result["frozen_row"]["revocation"]) >= 0.396
    )


def _print_terminal(summary_payload: dict[str, Any], training_reports: list[dict[str, Any]], eval_results: list[dict[str, Any]]) -> None:
    print(MODE_LINE)
    print("\n新增文件列表:")
    for item in list_stage_files():
        print(f"- {item}")
    print(f"\nR0 reproduced: {summary_payload['decision_flags']['r0_reproduced']}")
    print("每组训练状态:")
    for report in training_reports:
        print(f"- {report['group_name']}: {report['training_status']}")
    print("每组 full1024 gate EER:")
    for result in eval_results:
        print(f"- {result['group_name']}: {result['full_row']['eer']}")
    print("每组 all-pairs EER:")
    for result in eval_results:
        print(f"- {result['group_name']}: {result['allpairs_row']['eer']}")
    print("每组 overlap_proxy:")
    for result in eval_results:
        print(f"- {result['group_name']}: {result['allpairs_row']['overlap_proxy']}")
    print("每组 frozen D4:")
    for result in eval_results:
        print(f"- {result['group_name']}: {result['frozen_row']['large_100_stolen_key_eer']}")
    print("每组 unknown / revocation:")
    for result in eval_results:
        print(f"- {result['group_name']}: unknown={result['frozen_row']['unknown_key_eer']} revocation={result['frozen_row']['revocation']}")
    flags = summary_payload["decision_flags"]
    print(f"best_candidate_available: {flags['best_candidate_available']}")
    print(f"diagnostic_candidate_available: {flags['diagnostic_candidate_available']}")
    print(f"recommend_stageC_full_training: {flags['recommend_stageC_full_training']}")
    conclusion = "Stage B established a valid smoke-training tail-aware loop." if flags["stageB_valid"] else "Stage B did not clear the required gate."
    print(f"结论: {conclusion}")


def main() -> None:
    set_no_bytecode()
    ensure_stage_dirs()
    config = load_stage_config()
    runtime_device = config["runtime"]["device"]
    if str(runtime_device).lower() in {"", "auto"}:
        config["runtime"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    print(MODE_LINE, flush=True)

    stageA_refs = _load_stageA_refs(config)
    baseline_train_path = config["input_paths"]["baseline_train_embedding_path"]
    baseline_test_path = config["input_paths"]["baseline_test_embedding_path"]

    hard_pool_summary = build_hard_negative_pool(
        baseline_train_path,
        topk=int(config["hard_negative"]["topk"]),
        samples_per_user_pair=int(config["hard_negative"]["samples_per_user_pair"]),
        seed=int(config["runtime"]["seed"]),
    )

    r0_result = evaluate_embedding_group(
        group_name="R0_eval",
        train_embedding_path=baseline_train_path,
        test_embedding_path=baseline_test_path,
        config=config,
        frozen_reliability=None,
        frozen_pack_cache=None,
    )
    frozen_reliability = r0_result["train_reliability"]
    frozen_pack_cache = r0_result["frozen_pack_cache"]

    training_reports: list[dict[str, Any]] = [{"group_name": "R0_eval", "training_status": "reference"}]
    eval_results: list[dict[str, Any]] = [r0_result]
    curve_rows: list[dict[str, Any]] = []
    skipped_items: list[str] = []
    hard_negative_rows: list[dict[str, Any]] = [
        hard_negative_report_row("R0_eval", False, 0.0, hard_pool_summary)
    ]

    if _r0_gate_passed(r0_result):
        for group_cfg in config["groups"]:
            group_name = str(group_cfg["group_name"])
            hard_negative_rows.append(
                hard_negative_report_row(
                    group_name,
                    bool(group_cfg.get("hard_negative_enabled", False)),
                    float(group_cfg.get("hard_negative_prob", 0.0)),
                    hard_pool_summary,
                )
            )
            try:
                report = run_training_group(group_cfg, config, hard_pool_summary["pool"])
            except Exception as exc:
                report = {
                    "group_name": group_name,
                    "group_config": dict(group_cfg),
                    "training_status": "failed_exception",
                    "failure_reason": str(exc),
                    "selected_checkpoint_path": None,
                    "curve_rows": [],
                }
            training_reports.append(report)
            curve_rows.extend(report.get("curve_rows", []))

            checkpoint_for_eval = report.get("selected_checkpoint_path")
            if report.get("training_status") != "success" or not checkpoint_for_eval or not Path(checkpoint_for_eval).exists():
                skipped_items.append(f"{group_name}: no valid checkpoint for extraction/eval")
                continue
            try:
                embedding_paths = extract_group_embeddings(
                    checkpoint_for_eval,
                    group_name=group_name,
                    batch_size=int(config["runtime"]["extract_batch_size"]),
                    num_workers=int(config["runtime"]["extract_num_workers"]),
                    beta=float(config["runtime"]["extract_beta"]),
                    device=str(config["runtime"]["device"]),
                )
                result = evaluate_embedding_group(
                    group_name=group_name,
                    train_embedding_path=embedding_paths["train"],
                    test_embedding_path=embedding_paths["test"],
                    config=config,
                    frozen_reliability=frozen_reliability,
                    frozen_pack_cache=frozen_pack_cache,
                )
                eval_results.append(result)
            except Exception as exc:
                report["training_status"] = "failed_eval"
                report["failure_reason"] = str(exc)
                skipped_items.append(f"{group_name}: eval failed: {exc}")
    else:
        skipped_items.extend([f"{group['group_name']}: skipped because R0 gate failed" for group in config["groups"]])
        for group_cfg in config["groups"]:
            hard_negative_rows.append(
                hard_negative_report_row(
                    str(group_cfg["group_name"]),
                    bool(group_cfg.get("hard_negative_enabled", False)),
                    float(group_cfg.get("hard_negative_prob", 0.0)),
                    hard_pool_summary,
                )
            )

    write_eval_tables(eval_results, results_dir=RESULTS_DIR)
    write_csv(Path(RESULTS_DIR) / "training_curves.csv", curve_rows, fieldnames=TRAINING_CURVE_FIELDS)
    summary_payload = build_stageB_outputs(
        stageA_refs=stageA_refs,
        r0_result=r0_result,
        training_reports=training_reports,
        eval_results=eval_results,
        hard_negative_rows=hard_negative_rows,
        skipped_items=skipped_items,
        config=config,
    )

    removed = remove_local_pycache()
    if removed:
        print(f"removed local __pycache__: {removed}")
    _print_terminal(summary_payload, training_reports, eval_results)


if __name__ == "__main__":
    main()
