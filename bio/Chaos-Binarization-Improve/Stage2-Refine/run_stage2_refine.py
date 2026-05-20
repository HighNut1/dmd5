from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch

from d4_eval_adapter import precompute_selected_index_pack
from embedding_loader import load_embedding_npz, split_summary_payload
from eval_stage2_refine import evaluate_group, make_test_eval_pairs, make_train_eval_pairs
from hard_negative_sampler import build_hard_negative_pool
from metric_utils import build_frozen_eval_pairs
from reliability_utils import compute_per_bit_quality_rows, compute_reliability_score, read_stage_quality_rows, resolve_existing_path
from safety_utils import (
    MODE_LINE,
    PROJECT_ROOT,
    ensure_dir,
    list_project_files,
    read_json,
    remove_local_pycache,
    set_no_bytecode,
    utc_now_iso,
    write_csv,
    write_json,
    write_text,
)
from summarize_stage2_refine import (
    annotate_candidate_statuses,
    build_decision_report,
    build_readme_text,
    build_stage2_refine_markdown_report,
    make_summary_row,
    select_best_candidate,
)
from train_stage2_refine import build_group_model, train_group


CONFIG_PATH = PROJECT_ROOT / "configs" / "stage2_refine_config.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CACHE_DIR = PROJECT_ROOT / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
README_PATH = PROJECT_ROOT / "README_Stage2_Refine.md"
REPORT_PATH = REPORTS_DIR / "stage2_refine_report.md"


def collect_fieldnames(rows: list[dict[str, Any]], fallback: list[str]) -> list[str]:
    if not rows:
        return fallback
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(str(key))
    return fieldnames


def strip_training_info(train_info: dict[str, Any] | None) -> dict[str, Any] | None:
    if train_info is None:
        return None
    stripped = dict(train_info)
    stripped.pop("model", None)
    return stripped


def resolve_file_entries(config_entries: dict[str, Any]) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    for name, item in config_entries.items():
        if isinstance(item, dict) and "primary" in item:
            path, used_fallback = resolve_existing_path(item["primary"], item.get("fallback"))
            resolved[name] = {
                "path": str(path),
                "exists": path.exists(),
                "used_fallback": bool(used_fallback),
                "primary": item["primary"],
                "fallback": item.get("fallback"),
            }
        else:
            path = Path(str(item))
            resolved[name] = {"path": str(path), "exists": path.exists()}
    return resolved


def safe_stage0_reliability(
    *,
    stage0_files: dict[str, dict[str, Any]],
    train_split,
    train_pairs_sampled: dict[str, Any],
    warnings: list[str],
) -> tuple[np.ndarray, str]:
    train_quality_entry = stage0_files["per_bit_quality_train_csv"]
    if train_quality_entry["exists"]:
        rows = read_stage_quality_rows(train_quality_entry["path"])
        confidence = np.asarray([float(row["abs_confidence_mean"]) for row in rows], dtype=np.float32)
        genuine_flip = np.asarray([float(row["genuine_flip_rate"]) for row in rows], dtype=np.float32)
        return compute_reliability_score(confidence, genuine_flip, w_conf=0.3, w_stab=0.7), "stage0_per_bit_quality_train_csv"

    warnings.append("stage0 per_bit_quality_train.csv missing; recomputing frozen reliability from raw train embeddings")
    raw_q = np.asarray(train_split.embeddings, dtype=np.float32)
    raw_bits = (raw_q >= 0.0).astype(np.uint8, copy=False)
    _, train_quality_arrays = compute_per_bit_quality_rows(
        raw_q,
        raw_bits,
        train_pairs_sampled["genuine"],
        train_pairs_sampled["impostor"],
    )
    reliability = compute_reliability_score(
        train_quality_arrays["abs_confidence_mean"],
        train_quality_arrays["genuine_flip_rate"],
        w_conf=0.3,
        w_stab=0.7,
    )
    return reliability, "recomputed_from_raw_train_embeddings"


def frozen_row_by_source(eval_info: dict[str, Any], confidence_source: str) -> dict[str, Any]:
    for row in eval_info["frozen_rows"]:
        if row["confidence_source"] == confidence_source:
            return row
    raise KeyError(f"missing frozen row for {confidence_source}")


def load_stage2_c2_reference(stage2_files: dict[str, dict[str, Any]], warnings: list[str]) -> dict[str, Any] | None:
    csv_entry = stage2_files.get("stage2_summary_csv")
    if csv_entry and csv_entry["exists"]:
        with Path(csv_entry["path"]).open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("group_name") == "C2":
                    return {
                        "group_name": "C2",
                        "full1024_allpairs_eer": float(row["full1024_allpairs_eer"]),
                        "full1024_overlap_proxy": float(row["full1024_overlap_proxy"]),
                        "frozen_d4_abs_q_stolen_key_eer": float(row["frozen_d4_abs_q_stolen_key_eer"]),
                        "recomputed_d4_stolen_key_eer": float(row["recomputed_d4_stolen_key_eer"]),
                        "max_unknown_key_eer": max(
                            float(row["frozen_d4_abs_z_unknown_key_eer"]),
                            float(row["frozen_d4_abs_q_unknown_key_eer"]),
                            float(row["recomputed_d4_unknown_key_eer"]),
                        ),
                        "bit_flip_rate_vs_identity": float(row["bit_flip_rate_vs_identity"]),
                        "logit_shift_abs_mean": float(row["logit_shift_abs_mean"]),
                    }
    warnings.append("stage2 C2 reference row missing; C2_base_repro closeness check will be limited")
    return None


def main() -> None:
    set_no_bytecode()
    print(MODE_LINE, flush=True)
    ensure_dir(CHECKPOINT_DIR)
    ensure_dir(CACHE_DIR)
    ensure_dir(RESULTS_DIR)
    ensure_dir(REPORTS_DIR)

    config = read_json(CONFIG_PATH)
    groups = [dict(raw_cfg) for raw_cfg in config["groups"]]
    stage2_files = resolve_file_entries(config["stage2_files"])
    stage1_files = resolve_file_entries(config["stage1_files"])
    stage0_files = resolve_file_entries(config["stage0_files"])
    final_d4_files = resolve_file_entries(config["final_d4_files"])
    warnings: list[str] = []
    for label, entries in (("stage2", stage2_files), ("stage1", stage1_files), ("stage0", stage0_files)):
        for name, payload in entries.items():
            if not payload["exists"]:
                warnings.append(f"{label} file missing: {name} -> {payload['path']}")

    stage2_c2_reference = load_stage2_c2_reference(stage2_files, warnings)

    train_split = load_embedding_npz(config["train_embedding_path"], split="train")
    test_path, test_used_fallback = resolve_existing_path(config["test_embedding_path_primary"], config["test_embedding_path_fallback"])
    test_split = load_embedding_npz(str(test_path), split="test")

    final_d4_results = read_json(final_d4_files["final_d4_results_json"]["path"])
    final_d4_target = float(final_d4_results["stability_large100_stolen_key_eer"])

    train_pairs_sampled = make_train_eval_pairs(train_split, seed=int(config["seed"]))
    test_pairs_all = make_test_eval_pairs(test_split)
    frozen_gate_pairs = build_frozen_eval_pairs(test_split)
    frozen_reliability, frozen_reliability_source = safe_stage0_reliability(
        stage0_files=stage0_files,
        train_split=train_split,
        train_pairs_sampled=train_pairs_sampled,
        warnings=warnings,
    )

    d4_cfg = dict(config["d4_selector"])
    frozen_selected_pack = precompute_selected_index_pack(
        users=[user_id for user_id, indices in frozen_gate_pairs["groups"].items() if len(indices) >= 2],
        reliability=frozen_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        dim=int(train_split.embedding_dim),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
    )

    raw_train_bits = (np.asarray(train_split.embeddings, dtype=np.float32) >= 0.0).astype(np.uint8, copy=False)
    hardneg_groups = [group for group in groups if bool(group.get("hard_negative", False))]
    hard_negative_pool = None
    if hardneg_groups:
        topk = max(int(group.get("hard_negative_topk", 10)) for group in hardneg_groups)
        hard_negative_pool = build_hard_negative_pool(
            train_split.user_ids,
            raw_train_bits,
            topk=topk,
            seed=int(config["seed"]),
            max_impostor_pairs=int(config["hard_negative_max_impostor_pairs"]),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_rows: list[dict[str, Any]] = []
    frozen_rows: list[dict[str, Any]] = []
    recomputed_rows: list[dict[str, Any]] = []
    unknown_guardrail_rows: list[dict[str, Any]] = []
    per_bit_rows: list[dict[str, Any]] = []
    logit_shift_rows: list[dict[str, Any]] = []
    hard_negative_rows: list[dict[str, Any]] = []
    training_curves: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    stripped_training_infos: dict[str, Any] = {}
    skipped_items: list[str] = list(config.get("optional_groups_not_run", []))

    r0_cfg = groups[0]
    print("Running R0 baseline evaluation...", flush=True)
    r0_model = build_group_model(r0_cfg, int(train_split.embedding_dim), device=device)
    r0_eval = evaluate_group(
        group_cfg=r0_cfg,
        model=r0_model,
        train_split=train_split,
        test_split=test_split,
        train_pairs_sampled=train_pairs_sampled,
        test_pairs_all=test_pairs_all,
        frozen_gate_pairs=frozen_gate_pairs,
        baseline_test_quality_rows=None,
        frozen_reliability=frozen_reliability,
        reference_r0=None,
        final_d4_target=final_d4_target,
        frozen_selected_pack=frozen_selected_pack,
        device=device,
        global_cfg=config,
        hard_negative_pool=hard_negative_pool,
    )
    r0_reference = {"all_pairs": r0_eval["allpairs_row"]}
    r0_frozen_abs_z = frozen_row_by_source(r0_eval, "frozen_d4_conf_abs_z")

    r0_full1024_observed = float(r0_eval["gate_row"]["eer"])
    r0_full1024_all_pairs_observed = float(r0_eval["allpairs_row"]["eer"])
    r0_d4_observed = float(r0_frozen_abs_z["large_100_stolen_key_eer"])
    r0_full1024_reproduced = abs(r0_full1024_observed - float(config["full1024_eer_target"])) <= float(config["full1024_eer_tolerance"])
    r0_d4_reproduced = abs(r0_d4_observed - float(config["frozen_d4_target"])) <= float(config["d4_eer_tolerance"])
    r0_reproduced = bool(r0_full1024_reproduced and r0_d4_reproduced)
    print(
        f"R0 gate: full1024={r0_full1024_observed:.12f} reproduced={r0_full1024_reproduced}; "
        f"frozen_d4_abs_z={r0_d4_observed:.12f} reproduced={r0_d4_reproduced}",
        flush=True,
    )

    full_rows.extend([r0_eval["gate_row"], r0_eval["allpairs_row"]])
    frozen_rows.extend(r0_eval["frozen_rows"])
    recomputed_rows.append(r0_eval["recomputed_row"])
    unknown_guardrail_rows.append(r0_eval["unknown_guardrail_row"])
    per_bit_rows.extend(r0_eval["per_bit_rows"])
    logit_shift_rows.append(r0_eval["logit_shift_row"])
    hard_negative_rows.append(r0_eval["hard_negative_row"])
    summary_rows.append(
        make_summary_row(
            group_cfg=r0_cfg,
            train_info=None,
            eval_info=r0_eval,
            final_d4_target=final_d4_target,
            notes="identity baseline",
            candidate_status="ok" if r0_reproduced else "r0_gate_fail",
        )
    )

    if r0_reproduced:
        for group_cfg in groups[1:]:
            print(f"Training {group_cfg['group_name']}...", flush=True)
            train_info = train_group(
                group_cfg,
                train_split.embeddings,
                train_split.user_ids,
                checkpoint_dir=CHECKPOINT_DIR,
                device=device,
                global_cfg=config,
                hard_negative_pool=hard_negative_pool if bool(group_cfg.get("hard_negative", False)) else None,
            )
            if train_info["status"] == "failed_nan":
                fallback_cfg = dict(group_cfg)
                fallback_cfg["margin_imp"] = float(config["margin_imp_fallback"])
                print(
                    f"{group_cfg['group_name']} hit NaN with margin_imp={group_cfg.get('margin_imp', config['margin_imp'])}; retrying with {fallback_cfg['margin_imp']}",
                    flush=True,
                )
                train_info = train_group(
                    fallback_cfg,
                    train_split.embeddings,
                    train_split.user_ids,
                    checkpoint_dir=CHECKPOINT_DIR,
                    device=device,
                    global_cfg=config,
                    hard_negative_pool=hard_negative_pool if bool(fallback_cfg.get("hard_negative", False)) else None,
                )
                if train_info["status"] == "ok":
                    group_cfg = fallback_cfg

            stripped_training_infos[group_cfg["group_name"]] = strip_training_info(train_info)
            if train_info["status"] != "ok":
                print(f"{group_cfg['group_name']} training status: {train_info['status']}", flush=True)
                summary_rows.append(
                    make_summary_row(
                        group_cfg=group_cfg,
                        train_info=train_info,
                        eval_info=None,
                        final_d4_target=final_d4_target,
                        notes=f"training status={train_info['status']}",
                        candidate_status=str(train_info["status"]),
                    )
                )
                skipped_items.append(f"{group_cfg['group_name']}:{train_info['status']}")
                continue

            training_curves.extend(train_info["training_curves"])
            print(f"Evaluating {group_cfg['group_name']}...", flush=True)
            eval_info = evaluate_group(
                group_cfg=group_cfg,
                model=train_info["model"],
                train_split=train_split,
                test_split=test_split,
                train_pairs_sampled=train_pairs_sampled,
                test_pairs_all=test_pairs_all,
                frozen_gate_pairs=frozen_gate_pairs,
                baseline_test_quality_rows=r0_eval["test_quality_rows"],
                frozen_reliability=frozen_reliability,
                reference_r0=r0_reference,
                final_d4_target=final_d4_target,
                frozen_selected_pack=frozen_selected_pack,
                device=device,
                global_cfg=config,
                hard_negative_pool=hard_negative_pool if bool(group_cfg.get("hard_negative", False)) else None,
            )
            full_rows.extend([eval_info["gate_row"], eval_info["allpairs_row"]])
            frozen_rows.extend(eval_info["frozen_rows"])
            recomputed_rows.append(eval_info["recomputed_row"])
            unknown_guardrail_rows.append(eval_info["unknown_guardrail_row"])
            per_bit_rows.extend(eval_info["per_bit_rows"])
            logit_shift_rows.append(eval_info["logit_shift_row"])
            hard_negative_rows.append(eval_info["hard_negative_row"])
            note = "ok"
            if group_cfg["group_name"] == "C2_base_repro" and stage2_c2_reference is not None:
                note = (
                    f"vs_stage2_c2: allpairs_delta={float(eval_info['summary_fields']['full1024_allpairs_eer']) - float(stage2_c2_reference['full1024_allpairs_eer']):.6f}; "
                    f"recomputed_delta={float(eval_info['summary_fields']['recomputed_d4_stolen_key_eer']) - float(stage2_c2_reference['recomputed_d4_stolen_key_eer']):.6f}; "
                    f"unknown_delta={float(eval_info['summary_fields']['max_unknown_key_eer']) - float(stage2_c2_reference['max_unknown_key_eer']):.6f}"
                )
            summary_rows.append(
                make_summary_row(
                    group_cfg=group_cfg,
                    train_info=train_info,
                    eval_info=eval_info,
                    final_d4_target=final_d4_target,
                    notes=note,
                    candidate_status="ok",
                )
            )
    else:
        skipped_items.extend([f"{group['group_name']}:skipped_r0_gate" for group in groups[1:]])
        for group_cfg in groups[1:]:
            summary_rows.append(
                make_summary_row(
                    group_cfg=group_cfg,
                    train_info=None,
                    eval_info=None,
                    final_d4_target=final_d4_target,
                    notes="R0 gate failed; training skipped",
                    candidate_status="skipped_r0_gate",
                )
            )

    annotate_candidate_statuses(summary_rows)
    best_candidate = select_best_candidate(summary_rows)
    decision_report = build_decision_report(
        summary_rows=summary_rows,
        r0_reproduced=r0_reproduced,
        r0_full1024_reproduced=r0_full1024_reproduced,
        r0_d4_reproduced=r0_d4_reproduced,
        best_candidate=best_candidate,
        final_d4_target=final_d4_target,
        stage2_c2_reference=stage2_c2_reference,
    )
    markdown_report = build_stage2_refine_markdown_report(
        summary_rows=summary_rows,
        decision_report=decision_report,
        best_candidate=best_candidate,
        r0_full1024_reproduced=r0_full1024_reproduced,
        r0_d4_reproduced=r0_d4_reproduced,
        stage2_c2_reference=stage2_c2_reference,
    )
    readme_text = build_readme_text(decision_report, best_candidate)

    write_csv(RESULTS_DIR / "full1024_eval.csv", full_rows, collect_fieldnames(full_rows, ["group_name", "protocol", "eer"]))
    write_csv(RESULTS_DIR / "frozen_d4_eval.csv", frozen_rows, collect_fieldnames(frozen_rows, ["group_name", "confidence_source", "large_100_stolen_key_eer"]))
    write_csv(RESULTS_DIR / "recomputed_d4_eval.csv", recomputed_rows, collect_fieldnames(recomputed_rows, ["group_name", "large_100_stolen_key_eer"]))
    write_csv(RESULTS_DIR / "unknown_guardrail_eval.csv", unknown_guardrail_rows, collect_fieldnames(unknown_guardrail_rows, ["group_name", "max_unknown_key_eer", "status"]))
    write_csv(RESULTS_DIR / "per_bit_quality_before_after.csv", per_bit_rows, collect_fieldnames(per_bit_rows, ["group_name", "bit_index", "genuine_flip_rate"]))
    write_csv(RESULTS_DIR / "logit_shift_analysis.csv", logit_shift_rows, collect_fieldnames(logit_shift_rows, ["group_name", "logit_shift_abs_mean"]))
    write_csv(RESULTS_DIR / "hard_negative_analysis.csv", hard_negative_rows, collect_fieldnames(hard_negative_rows, ["group_name", "hard_negative"]))
    write_csv(RESULTS_DIR / "training_curves.csv", training_curves, collect_fieldnames(training_curves, ["group_name", "epoch", "train_total", "val_objective"]))
    write_csv(RESULTS_DIR / "stage2_refine_summary.csv", summary_rows, collect_fieldnames(summary_rows, ["group_name", "full1024_allpairs_eer", "candidate_status"]))
    write_json(RESULTS_DIR / "best_stage2_refine_candidate.json", best_candidate)
    write_json(RESULTS_DIR / "stage2_refine_decision_report.json", decision_report)
    write_text(REPORT_PATH, markdown_report)
    write_text(README_PATH, readme_text)

    compile_cmd = [
        sys.executable,
        "-m",
        "py_compile",
        "run_stage2_refine.py",
        "train_stage2_refine.py",
        "eval_stage2_refine.py",
        "summarize_stage2_refine.py",
        "refine_models.py",
        "refine_losses.py",
        "hard_negative_sampler.py",
        "d4_eval_adapter.py",
        "metric_utils.py",
        "embedding_loader.py",
        "reliability_utils.py",
        "safety_utils.py",
    ]
    compile_result = subprocess.run(
        compile_cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    removed_pycache = remove_local_pycache(PROJECT_ROOT)

    summary_json = {
        "mode_line": MODE_LINE,
        "created_utc": utc_now_iso(),
        "config": config,
        "device": str(device),
        "input_files": {
            "train_embedding": split_summary_payload(train_split),
            "test_embedding": split_summary_payload(test_split),
            "test_used_fallback": bool(test_used_fallback),
            "stage2_files": stage2_files,
            "stage1_files": stage1_files,
            "stage0_files": stage0_files,
            "final_d4_files": final_d4_files,
            "frozen_reliability_source": frozen_reliability_source,
            "stage2_c2_reference": stage2_c2_reference,
        },
        "warnings": warnings,
        "hard_negative_pool": None if hard_negative_pool is None else hard_negative_pool.meta,
        "r0_gate": {
            "full1024_observed": r0_full1024_observed,
            "full1024_all_pairs_observed": r0_full1024_all_pairs_observed,
            "full1024_target": float(config["full1024_eer_target"]),
            "full1024_reproduced": bool(r0_full1024_reproduced),
            "frozen_d4_observed": r0_d4_observed,
            "frozen_d4_target": float(config["frozen_d4_target"]),
            "frozen_d4_reproduced": bool(r0_d4_reproduced),
            "r0_reproduced": bool(r0_reproduced),
        },
        "group_training": stripped_training_infos,
        "group_summary_rows": summary_rows,
        "best_candidate": best_candidate,
        "decision_report": decision_report,
        "skipped_items": skipped_items,
        "py_compile": {
            "passed": bool(compile_result.returncode == 0),
            "returncode": int(compile_result.returncode),
            "stdout": compile_result.stdout,
            "stderr": compile_result.stderr,
        },
        "removed_pycache": removed_pycache,
        "generated_files": list_project_files(PROJECT_ROOT),
    }
    write_json(RESULTS_DIR / "stage2_refine_summary.json", summary_json)

    c2_base_row = next((row for row in summary_rows if row["group_name"] == "C2_base_repro"), None)
    c2_base_close = bool(
        c2_base_row is not None
        and stage2_c2_reference is not None
        and abs(float(c2_base_row["recomputed_d4_stolen_key_eer"]) - float(stage2_c2_reference["recomputed_d4_stolen_key_eer"])) <= 0.005
    )

    print("新增文件列表:", flush=True)
    for item in list_project_files(PROJECT_ROOT):
        print(f"  {item}", flush=True)
    print(
        f"R0 full1024 gate observed / target / reproduced: {r0_full1024_observed} / {config['full1024_eer_target']} / {r0_full1024_reproduced}",
        flush=True,
    )
    print(
        f"R0 D4 observed / target / reproduced: {r0_d4_observed} / {config['frozen_d4_target']} / {r0_d4_reproduced}",
        flush=True,
    )
    print(f"C2_base close to Stage2 C2: {c2_base_close}", flush=True)
    for row in summary_rows:
        if row["group_name"] == "R0":
            continue
        print(f"{row['group_name']} full1024 all-pairs EER: {row['full1024_allpairs_eer']}", flush=True)
        print(f"{row['group_name']} overlap_proxy: {row['full1024_overlap_proxy']}", flush=True)
        print(f"{row['group_name']} frozen D4 abs_q: {row['frozen_d4_abs_q_stolen_key_eer']}", flush=True)
        print(f"{row['group_name']} recomputed D4: {row['recomputed_d4_stolen_key_eer']}", flush=True)
        print(f"{row['group_name']} max unknown_key_eer: {row['max_unknown_key_eer']}", flush=True)
        print(f"{row['group_name']} far_bit_flip_rate: {row['far_bit_flip_rate']}", flush=True)
        print(f"{row['group_name']} bit_flip_rate_vs_identity: {row['bit_flip_rate_vs_identity']}", flush=True)
    print(f"best_candidate_available: {best_candidate['best_candidate_available']}", flush=True)
    print(f"diagnostic_candidate_available: {decision_report['decision_flags']['diagnostic_candidate_available']}", flush=True)
    print(f"best candidate: {best_candidate.get('selected_group_name')} / {best_candidate.get('metrics', {})}", flush=True)
    print(f"recommend_stage2_refine_stability: {decision_report['decision_flags']['recommend_stage2_refine_stability']}", flush=True)
    print(f"recommend_rawbinary_backbone_tailimprove: {decision_report['decision_flags']['recommend_rawbinary_backbone_tailimprove']}", flush=True)
    print(f"recommend_stage3_key_conditioned: {decision_report['decision_flags']['recommend_stage3_key_conditioned']}", flush=True)
    conclusion = (
        "Stage2-Refine formed a candidate worth carrying forward."
        if best_candidate.get("best_candidate_available", False)
        else "Stage2-Refine did not produce a deployable final candidate."
    )
    print(f"py_compile passed: {compile_result.returncode == 0}", flush=True)
    print(f"Conclusion: {conclusion}", flush=True)


if __name__ == "__main__":
    main()

