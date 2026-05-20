from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from ctm_mask_loader_v3 import load_ctm_mask
from evaluate_ctm_aware_v3_checkpoints import evaluate_embedding_checkpoint, failed_eval_row, write_bqct_eval_outputs
from export_ctm_aware_v3_embeddings import export_group_embeddings
from load_ctm_aware_v3_resources import (
    BASELINE_TEST_NPZ,
    BASELINE_TRAIN_NPZ,
    MODE_LINE,
    RESULTS_DIR,
    STAGE_ROOT,
    audit_input_resources,
    ensure_stage_dirs,
    list_stage_files,
    load_config,
    parse_float,
    remove_local_pycache,
    set_no_bytecode,
    set_seed,
    write_csv,
    write_json,
)
from plot_ctm_aware_v3 import generate_plots
from select_ctm_aware_v3_candidate import write_candidate_outputs
from summarize_ctm_aware_v3 import write_decision_and_report
from train_ctm_aware_v3 import run_training_group


PY_COMPILE_FILES = [
    "run_ctm_aware_binary_retrain_v3.py",
    "load_ctm_aware_v3_resources.py",
    "ctm_mask_loader_v3.py",
    "ctm_soft_hamming_v3.py",
    "hard_pair_sampler_v3.py",
    "guardrail_repair_losses_v3.py",
    "preservation_losses_v3.py",
    "train_ctm_aware_v3.py",
    "export_ctm_aware_v3_embeddings.py",
    "evaluate_ctm_aware_v3_checkpoints.py",
    "evaluate_ctm_aware_v3_security.py",
    "select_ctm_aware_v3_candidate.py",
    "plot_ctm_aware_v3.py",
    "summarize_ctm_aware_v3.py",
]


def _metric_target_hit(value: Any, target: float, tolerance: float) -> bool:
    observed = parse_float(value)
    return bool(not torch.isnan(torch.tensor(observed)) and abs(observed - float(target)) <= float(tolerance))


def _r0_reproduced(row: dict[str, Any], config: dict[str, Any]) -> bool:
    targets = config["targets"]
    tol = config["tolerances"]
    return bool(
        _metric_target_hit(row.get("full1024_gate_eer"), targets["full1024_gate_eer"], tol["full1024_gate_tolerance"])
        and _metric_target_hit(row.get("allpairs_eer"), targets["allpairs_eer"], tol["allpairs_tolerance"])
        and _metric_target_hit(row.get("overlap_proxy"), targets["overlap_proxy"], tol["overlap_tolerance"])
        and _metric_target_hit(row.get("frozen_ctm_stolen_key_eer"), targets["best_ctm_stolen_key_eer"], tol["d4_tolerance"])
        and parse_float(row.get("unknown_key_eer")) <= float(tol["unknown_key_max"])
        and parse_float(row.get("revocation")) >= float(tol["revocation_min"])
    )


def _z0_reproduced(row: dict[str, Any], config: dict[str, Any]) -> bool:
    tol = config["tolerances"]
    return bool(
        _r0_reproduced(row, config)
        and parse_float(row.get("bit_flip_vs_R0")) <= float(tol["z0_bit_flip_max"]) + 1e-12
        and parse_float(row.get("z_cosine_mean_vs_R0")) >= float(tol["z0_z_cosine_min"])
    )


def _write_training_config(config: dict[str, Any]) -> None:
    rows = []
    for group in config.get("groups", []):
        rows.append(
            {
                "group_name": group.get("group_name"),
                "seed": group.get("seed"),
                "enabled": group.get("enabled"),
                "loss_config": group.get("loss_config"),
                "lr": group.get("lr"),
                "lambda_g": group.get("lambda_g"),
                "lambda_i": group.get("lambda_i"),
                "lambda_tail": group.get("lambda_tail"),
                "lambda_margin": group.get("lambda_margin"),
                "lambda_preserve": group.get("lambda_preserve"),
                "lambda_selected_preserve": group.get("lambda_selected_preserve"),
                "m_imp": group.get("m_imp", config.get("ctm_proxy", {}).get("m_imp")),
                "m_gap": group.get("m_gap", config.get("ctm_proxy", {}).get("m_gap")),
                "margin": group.get("margin", config.get("ctm_proxy", {}).get("margin")),
                "topK_genuine": group.get("topK_genuine", config.get("ctm_proxy", {}).get("topK_genuine")),
                "topK_impostor": group.get("topK_impostor", config.get("ctm_proxy", {}).get("topK_impostor")),
                "max_batches": group.get("max_batches"),
                "save_batches": group.get("save_batches"),
                "freeze_bn": group.get("freeze_bn"),
                "bn_eval_mode": group.get("bn_eval_mode"),
                "beta": group.get("beta"),
                "beta_mode": config["runtime"].get("beta_mode"),
            }
        )
    write_csv(RESULTS_DIR / "training_config_table.csv", rows)


def _py_compile() -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "py_compile", *PY_COMPILE_FILES]
    proc = subprocess.run(cmd, cwd=STAGE_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    passed = proc.returncode == 0
    write_json(
        RESULTS_DIR / "py_compile_status.json",
        {"passed": bool(passed), "command": " ".join(cmd), "output": proc.stdout, "returncode": int(proc.returncode)},
    )
    return bool(passed), proc.stdout


def _empty_mask_info() -> dict[str, Any]:
    return {
        "available": False,
        "weights_available": False,
        "weights_fallback_uniform": False,
        "num_selected_bits": 0,
        "selected_indices": [],
        "selected_weights": [],
        "full_weights": [],
        "source_name": "unavailable",
        "source_path": "",
        "notes": "not loaded",
    }


def _print_terminal(
    *,
    input_audit: dict[str, Any],
    mask_info: dict[str, Any],
    r0_ok: bool,
    z0_ok: bool,
    groups_run: int,
    rows: list[dict[str, Any]],
    best: dict[str, Any],
    decision: dict[str, Any],
    report_path: str,
    py_compile_passed: bool,
) -> None:
    print("\n" + MODE_LINE)
    print("\n新增文件列表:")
    for item in list_stage_files():
        print(f"- {item}")
    print("\nloaded resources:")
    for item in input_audit.get("loaded_resources", []):
        print(f"- {item}")
    print("missing sources:")
    for item in input_audit.get("missing_sources", []):
        print(f"- {item}")
    print(f"R0 reproduced: {r0_ok}")
    print(f"Z0 reproduced: {z0_ok}")
    print(f"CTM mask available: {mask_info.get('available', False)}")
    print(f"CTM weights available: {mask_info.get('weights_available', False)}")
    print(f"selected bits count: {mask_info.get('num_selected_bits', 0)}")
    print(f"groups run: {groups_run}")
    print(f"checkpoints evaluated: {len(rows)}")
    print(f"weighted gap retained: {decision['weighted_gap_retained']}")
    print(f"weighted gap above R0: {decision['weighted_gap_above_r0']}")
    print(f"selected quality above R0: {decision['selected_quality_above_r0']}")
    print(f"gate repaired: {decision['gate_repaired']}")
    print(f"allpairs repaired: {decision['allpairs_repaired']}")
    print(f"overlap repaired: {decision['overlap_repaired']}")
    print(f"deploy candidate available: {decision['deploy_candidate_available']}")
    print(f"strong candidate available: {decision['strong_candidate_available']}")
    print(f"best candidate group/checkpoint: {best.get('group_name')} / {best.get('checkpoint_tag')}")
    print(f"best candidate role: {best.get('bqct_role')}")
    print(f"exceeds CTM-aware v2: {decision['exceeds_ctm_aware_v2']}")
    print(f"exceeds margin V3: {decision['exceeds_v3_margin_refinement']}")
    print(f"no preserve tradeoff confirmed: {decision['no_preserve_tradeoff_confirmed']}")
    print(f"recommend_ctm_aware_v4_stability: {decision['recommend_ctm_aware_v4_stability']}")
    print(f"recommend_try_multikey_or_memorybank: {decision['recommend_try_multikey_or_memorybank']}")
    print(f"report path: {report_path}")
    print(f"py_compile passed: {py_compile_passed}")
    print(f"结论: {decision['recommendation_text'].split('。')[0]}。")


def main() -> None:
    set_no_bytecode()
    ensure_stage_dirs()
    print(MODE_LINE, flush=True)
    config = load_config()
    if str(config["runtime"]["device"]).lower() in {"", "auto"}:
        config["runtime"]["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(int(config["runtime"]["seed"]))
    input_audit = audit_input_resources(config)
    write_json(RESULTS_DIR / "input_resource_audit.json", input_audit)
    _write_training_config(config)

    rows: list[dict[str, Any]] = []
    skipped_items: list[str] = []
    training_reports: list[dict[str, Any]] = []
    checkpoint_entries: list[dict[str, Any]] = []
    ctm_loss_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    r0_payload: dict[str, Any] | None = None
    r0_ok = False
    z0_ok = False
    groups_run = 0
    recommend_back_to_loader_align = False
    mask_info = _empty_mask_info()

    try:
        r0_payload = evaluate_embedding_checkpoint(
            group_name="R0_eval",
            checkpoint_tag="baseline",
            train_embedding_path=BASELINE_TRAIN_NPZ,
            test_embedding_path=BASELINE_TEST_NPZ,
            config=config,
            baseline_train_split=None,
            baseline_test_split=None,
            r0_row=None,
            frozen_reliability=None,
            frozen_pack_cache=None,
            selected_frequency=None,
            checkpoint_meta={"batch_idx": 0, "loss_config": "reference", "notes": "baseline embeddings / StageA reference"},
        )
        rows.append(r0_payload["row"])
        r0_ok = _r0_reproduced(r0_payload["row"], config)
    except Exception as exc:
        rows.append(failed_eval_row({"group_name": "R0_eval", "checkpoint_tag": "baseline"}, exc))
        skipped_items.append(f"R0_eval failed: {type(exc).__name__}: {exc}")

    if r0_ok and r0_payload is not None:
        try:
            z0_export = export_group_embeddings(
                config["inputs"]["aligned_checkpoint"]["path"],
                group_name="Z0_no_train_export",
                checkpoint_tag="no_train",
                batch_size=int(config["runtime"]["extract_batch_size"]),
                num_workers=int(config["runtime"]["extract_num_workers"]),
                beta=float(config["runtime"]["beta"]),
                device=str(config["runtime"]["device"]),
            )
            z0_payload = evaluate_embedding_checkpoint(
                group_name="Z0_no_train_export",
                checkpoint_tag="no_train",
                train_embedding_path=z0_export["paths"]["train"],
                test_embedding_path=z0_export["paths"]["test"],
                config=config,
                baseline_train_split=r0_payload["train_split"],
                baseline_test_split=r0_payload["test_split"],
                r0_row=r0_payload["row"],
                frozen_reliability=r0_payload["frozen_reliability"],
                frozen_pack_cache=r0_payload["frozen_pack_cache"],
                selected_frequency=r0_payload["selected_frequency"],
                checkpoint_meta={
                    "batch_idx": 0,
                    "checkpoint_path": config["inputs"]["aligned_checkpoint"]["path"],
                    "loss_config": "no_train_export",
                    "notes": "aligned checkpoint no-train export",
                },
            )
            rows.append(z0_payload["row"])
            z0_ok = _z0_reproduced(z0_payload["row"], config)
            if not z0_ok:
                recommend_back_to_loader_align = True
                skipped_items.append("Z0_no_train_export failed reproduction; CTM-aware groups skipped")
        except Exception as exc:
            rows.append(failed_eval_row({"group_name": "Z0_no_train_export", "checkpoint_tag": "no_train"}, exc))
            skipped_items.append(f"Z0_no_train_export failed: {type(exc).__name__}: {exc}")
            recommend_back_to_loader_align = True
    else:
        skipped_items.append("Z0_no_train_export skipped because R0 failed")

    if r0_ok and z0_ok:
        mask_info = load_ctm_mask(config, write_audit=True)
    else:
        write_csv(RESULTS_DIR / "ctm_mask_audit.csv", [])

    if not r0_ok or not z0_ok:
        skipped_items.append("G1-G7 skipped because R0/Z0 gate failed")
    elif not bool(mask_info.get("available", False)):
        skipped_items.append("G1-G7 skipped because CTM selected bits are unavailable")
    else:
        selected_indices = mask_info["selected_indices"]
        selected_weights = mask_info["selected_weights"]
        for group_cfg in config.get("groups", []):
            if not bool(group_cfg.get("enabled", True)):
                continue
            try:
                set_seed(int(group_cfg.get("seed", config["runtime"]["seed"])))
                report = run_training_group(group_cfg, config, selected_indices=selected_indices, selected_weights=selected_weights)
                training_reports.append(report)
                ctm_loss_rows.extend(report.get("curve_rows", []))
                pair_rows.extend(report.get("pair_rows", []))
                checkpoint_entries.extend(report.get("checkpoint_entries", []))
                if str(report.get("training_status")) == "success":
                    groups_run += 1
                else:
                    skipped_items.append(f"{group_cfg.get('group_name')} training status: {report.get('training_status')} {report.get('failure_reason')}")
            except Exception as exc:
                skipped_items.append(f"{group_cfg.get('group_name')} training failed: {type(exc).__name__}: {exc}")

        for entry in checkpoint_entries:
            try:
                export = export_group_embeddings(
                    entry["checkpoint_path"],
                    group_name=entry["group_name"],
                    checkpoint_tag=entry["checkpoint_tag"],
                    batch_size=int(config["runtime"]["extract_batch_size"]),
                    num_workers=int(config["runtime"]["extract_num_workers"]),
                    beta=float(config["runtime"]["beta"]),
                    device=str(config["runtime"]["device"]),
                )
                payload = evaluate_embedding_checkpoint(
                    group_name=entry["group_name"],
                    checkpoint_tag=entry["checkpoint_tag"],
                    train_embedding_path=export["paths"]["train"],
                    test_embedding_path=export["paths"]["test"],
                    config=config,
                    baseline_train_split=r0_payload["train_split"] if r0_payload else None,
                    baseline_test_split=r0_payload["test_split"] if r0_payload else None,
                    r0_row=r0_payload["row"] if r0_payload else None,
                    frozen_reliability=r0_payload["frozen_reliability"] if r0_payload else None,
                    frozen_pack_cache=r0_payload["frozen_pack_cache"] if r0_payload else None,
                    selected_frequency=r0_payload["selected_frequency"] if r0_payload else None,
                    checkpoint_meta=entry,
                )
                rows.append(payload["row"])
            except Exception as exc:
                rows.append(failed_eval_row(entry, exc))
                skipped_items.append(f"{entry.get('group_name')}/{entry.get('checkpoint_tag')} eval failed: {type(exc).__name__}: {exc}")

    write_csv(RESULTS_DIR / "checkpoint_trace.csv", checkpoint_entries)
    write_csv(RESULTS_DIR / "ctm_proxy_loss_trace.csv", ctm_loss_rows)
    write_csv(RESULTS_DIR / "tail_gap_trace.csv", ctm_loss_rows)
    write_csv(RESULTS_DIR / "preserve_trace.csv", ctm_loss_rows)
    write_csv(RESULTS_DIR / "hard_pair_stats.csv", pair_rows)
    write_json(RESULTS_DIR / "training_reports.json", training_reports)
    write_bqct_eval_outputs(rows)
    summary_rows, best = write_candidate_outputs(rows, config, pair_rows=pair_rows)
    plot_status = generate_plots()
    py_compile_passed, _ = _py_compile()
    remove_local_pycache()
    decision, report_path = write_decision_and_report(
        config=config,
        input_audit=input_audit,
        mask_info=mask_info,
        r0_reproduced=r0_ok,
        z0_reproduced=z0_ok,
        groups_run=groups_run,
        rows=rows,
        summary_rows=summary_rows,
        best=best,
        py_compile_passed=py_compile_passed,
        recommend_back_to_loader_align=recommend_back_to_loader_align,
        skipped_items=skipped_items,
        plot_status=plot_status,
    )
    _print_terminal(
        input_audit=input_audit,
        mask_info=mask_info,
        r0_ok=r0_ok,
        z0_ok=z0_ok,
        groups_run=groups_run,
        rows=rows,
        best=best,
        decision=decision,
        report_path=report_path,
        py_compile_passed=py_compile_passed,
    )


if __name__ == "__main__":
    main()
