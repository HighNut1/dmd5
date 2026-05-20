from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from evaluate_bqct_v3_checkpoints import evaluate_embedding_checkpoint, failed_eval_row, write_bqct_eval_outputs
from export_margin_v3_embeddings import export_group_embeddings
from load_margin_v3_resources import (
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
from plot_margin_v3 import generate_plots
from select_margin_v3_candidate import write_candidate_outputs
from score_level_audit_v3 import build_score_level_audit
from bootstrap_v3 import build_bootstrap_ci
from summarize_margin_v3 import write_decision_and_report
from train_margin_v3 import run_training_group


PY_COMPILE_FILES = [
    "run_bqct_guided_margin_retrain_v3.py",
    "load_margin_v3_resources.py",
    "margin_v3_losses.py",
    "train_margin_v3.py",
    "export_margin_v3_embeddings.py",
    "evaluate_bqct_v3_checkpoints.py",
    "evaluate_margin_v3_security.py",
    "score_level_audit_v3.py",
    "bootstrap_v3.py",
    "select_margin_v3_candidate.py",
    "plot_margin_v3.py",
    "summarize_margin_v3.py",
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
                "margin": group.get("margin"),
                "lambda_margin": group.get("lambda_margin"),
                "lambda_decorr": group.get("lambda_decorr"),
                "max_batches": group.get("max_batches"),
                "save_batches": group.get("save_batches"),
                "freeze_bn": group.get("freeze_bn"),
                "bn_eval_mode": group.get("bn_eval_mode"),
                "beta": group.get("beta"),
                "beta_mode": config["runtime"].get("beta_mode"),
            }
        )
    write_csv(RESULTS_DIR / "v3_training_config_table.csv", rows)


def _py_compile() -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "py_compile", *PY_COMPILE_FILES]
    proc = subprocess.run(cmd, cwd=STAGE_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    passed = proc.returncode == 0
    write_json(
        RESULTS_DIR / "py_compile_status.json",
        {"passed": bool(passed), "command": " ".join(cmd), "output": proc.stdout, "returncode": int(proc.returncode)},
    )
    return bool(passed), proc.stdout


def _print_terminal(
    *,
    input_audit: dict[str, Any],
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
    print(f"groups run: {groups_run}")
    print(f"checkpoints evaluated: {len(rows)}")
    print(f"seeds run: {decision['num_seeds']}")
    print(f"best candidate group/checkpoint/seed: {best.get('group_name')} / {best.get('checkpoint_tag')} / {best.get('seed')}")
    print(f"best candidate role: {best.get('bqct_role')}")
    print(f"deploy candidate available: {decision['deploy_candidate_available']}")
    print(f"stable deploy candidate available: {decision['stable_deploy_candidate_available']}")
    print(f"multi_seed_stable: {decision['multi_seed_stable']}")
    print(f"batch_window_stable: {decision['batch_window_stable']}")
    print(f"safe margin quality improvement available: {decision['safe_margin_quality_improvement_available']}")
    print(f"score audit available: {decision['score_level_audit_available']}")
    print(f"bootstrap available: {decision['bootstrap_available']}")
    print(f"bootstrap improvement stable: {decision['bootstrap_improvement_stable']}")
    print(f"security failure observed: {decision['security_failure_observed']}")
    print(f"stability failure observed: {decision['stability_failure_observed']}")
    print(f"recommend_margin_retrain_v4: {decision['recommend_margin_retrain_v4']}")
    print(f"recommend_stop_margin_retrain: {decision['recommend_stop_margin_retrain']}")
    print(f"recommend_integrate_to_paper_results: {decision['recommend_integrate_to_paper_results']}")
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
    r0_payload: dict[str, Any] | None = None
    z0_payload: dict[str, Any] | None = None
    r0_ok = False
    z0_ok = False
    groups_run = 0
    recommend_back_to_loader_align = False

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
                skipped_items.append("Z0_no_train_export failed reproduction; V3 training skipped")
        except Exception as exc:
            rows.append(failed_eval_row({"group_name": "Z0_no_train_export", "checkpoint_tag": "no_train"}, exc))
            skipped_items.append(f"Z0_no_train_export failed: {type(exc).__name__}: {exc}")
            recommend_back_to_loader_align = True
    else:
        skipped_items.append("Z0_no_train_export skipped because R0 failed")

    selected_indices = None
    if r0_payload is not None:
        selected_source = r0_payload.get("selected_source", {})
        selected_indices = selected_source.get("selected_indices")
        write_json(
            RESULTS_DIR / "selected_bit_source.json",
            {
                "available": bool(selected_source.get("available", False)),
                "selected_count": int(selected_source.get("selected_count", 0)),
                "source": selected_source.get("source", ""),
                "selected_bit_loss_unavailable": bool(selected_source.get("selected_bit_loss_unavailable", True)),
            },
        )

    if z0_ok and r0_payload is not None:
        for group_cfg in config.get("groups", []):
            if not bool(group_cfg.get("enabled", False)):
                training_reports.append({"group_name": group_cfg.get("group_name"), "training_status": "skipped_disabled"})
                continue
            try:
                report = run_training_group(group_cfg, config, selected_indices=selected_indices)
            except Exception as exc:
                report = {
                    "group_name": group_cfg.get("group_name"),
                    "group_config": dict(group_cfg),
                    "training_status": "failed_exception",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "curve_rows": [],
                    "checkpoint_entries": [],
                    "notes": "training exception",
                }
            training_reports.append(report)
            if report.get("training_status") != "success":
                skipped_items.append(f"{report.get('group_name')}: training_status={report.get('training_status')} {report.get('failure_reason', '')}")
                continue
            groups_run += 1
            checkpoint_entries.extend(report.get("checkpoint_entries", []))

        for entry in checkpoint_entries:
            try:
                export = export_group_embeddings(
                    entry["checkpoint_path"],
                    group_name=str(entry["group_name"]),
                    checkpoint_tag=str(entry["checkpoint_tag"]),
                    batch_size=int(config["runtime"]["extract_batch_size"]),
                    num_workers=int(config["runtime"]["extract_num_workers"]),
                    beta=float(config["runtime"]["beta"]),
                    device=str(config["runtime"]["device"]),
                )
                payload = evaluate_embedding_checkpoint(
                    group_name=str(entry["group_name"]),
                    checkpoint_tag=str(entry["checkpoint_tag"]),
                    train_embedding_path=export["paths"]["train"],
                    test_embedding_path=export["paths"]["test"],
                    config=config,
                    baseline_train_split=r0_payload["train_split"],
                    baseline_test_split=r0_payload["test_split"],
                    r0_row=r0_payload["row"],
                    frozen_reliability=r0_payload["frozen_reliability"],
                    frozen_pack_cache=r0_payload["frozen_pack_cache"],
                    selected_frequency=r0_payload["selected_frequency"],
                    checkpoint_meta=entry,
                )
                rows.append(payload["row"])
            except Exception as exc:
                rows.append(failed_eval_row(entry, exc))
                skipped_items.append(f"{entry.get('group_name')}[{entry.get('checkpoint_tag')}]: eval_failed {type(exc).__name__}: {exc}")
    else:
        for group_cfg in config.get("groups", []):
            if bool(group_cfg.get("enabled", False)):
                training_reports.append({"group_name": group_cfg.get("group_name"), "training_status": "skipped_gate_failed"})

    write_json(RESULTS_DIR / "training_reports.json", training_reports)
    write_csv(RESULTS_DIR / "v3_checkpoint_trace.csv", rows)
    write_bqct_eval_outputs(rows)
    candidate_payload = write_candidate_outputs(rows, config=config)
    score_audit_status = build_score_level_audit()
    bootstrap_status = build_bootstrap_ci(config=config)
    plots_status = generate_plots(config=config)
    py_compile_passed, py_compile_output = _py_compile()
    if py_compile_output:
        print(py_compile_output, flush=True)
    removed = remove_local_pycache()
    if removed:
        print(f"removed local __pycache__: {removed}", flush=True)
    decision = write_decision_and_report(
        config=config,
        summary_rows=candidate_payload["summary"],
        best=candidate_payload["best"],
        r0_reproduced=r0_ok,
        z0_reproduced=z0_ok,
        num_groups_run=groups_run,
        py_compile_passed=py_compile_passed,
        plots_status=plots_status,
        score_audit_status=score_audit_status,
        bootstrap_status=bootstrap_status,
        replication_rows=candidate_payload["replication"],
        local_sweep_rows=candidate_payload["local_sweep"],
        stability=candidate_payload["stability"],
        skipped_items=skipped_items,
        recommend_back_to_loader_align=recommend_back_to_loader_align,
    )
    _print_terminal(
        input_audit=input_audit,
        r0_ok=r0_ok,
        z0_ok=z0_ok,
        groups_run=groups_run,
        rows=rows,
        best=candidate_payload["best"],
        decision=decision,
        report_path=decision["report_path"],
        py_compile_passed=py_compile_passed,
    )


if __name__ == "__main__":
    main()
