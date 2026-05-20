from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

from build_multimask_templates import (
    MODE_LINE,
    REFERENCE_VALUES,
    ROOT,
    build_protocol_pairs,
    distances_for_pairs,
    ensure_output_dirs,
    remove_pycache,
    summarize_distances,
    write_csv,
    write_json,
)
from compute_bit_quality import compute_bit_quality
from evaluate_error_pair_complementarity import evaluate_error_pair_complementarity
from evaluate_mask_diversity import evaluate_mask_diversity
from evaluate_multimask_ctm import evaluate_multimask_ctm
from evaluate_multimask_security import evaluate_multimask_security
from evaluate_single_mask_ctm import evaluate_single_masks
from generate_diverse_masks import generate_random_and_diverse_multimasks
from generate_objective_specialized_masks import generate_objective_specialized_masks
from generate_quality_masks import generate_baseline_and_quality_single_masks
from load_multimask_resources import load_multimask_resources
from plot_multimask_results import plot_multimask_results
from select_multimask_candidate import select_multimask_candidate
from summarize_multimask_v1 import (
    build_decision_report,
    build_quality_ablation,
    write_markdown_report,
    write_readme,
)


SCRIPT_NAMES = [
    "run_quality_aware_multimask_ctm_v1.py",
    "load_multimask_resources.py",
    "normalize_binary_fields.py",
    "compute_bit_quality.py",
    "generate_quality_masks.py",
    "generate_diverse_masks.py",
    "generate_objective_specialized_masks.py",
    "build_multimask_templates.py",
    "score_fusion.py",
    "evaluate_single_mask_ctm.py",
    "evaluate_multimask_ctm.py",
    "evaluate_multimask_security.py",
    "evaluate_mask_diversity.py",
    "evaluate_error_pair_complementarity.py",
    "select_multimask_candidate.py",
    "plot_multimask_results.py",
    "summarize_multimask_v1.py",
]


def default_config() -> dict[str, Any]:
    return {
        **REFERENCE_VALUES,
        "random_seed": 20260520,
        "bit_quality_max_genuine_pairs_per_finger": 200000,
        "bit_quality_max_impostor_pairs": 200000,
        "train_impostor_sample_per_user": 512,
        "no_model_training": True,
        "binary_unchanged": True,
        "distance_weighting": ["unweighted", "quality_weighted"],
        "fusion_methods": ["mean", "weighted", "trimmed_mean_for_K_ge_5"],
    }


def write_config(config: dict[str, Any]) -> None:
    write_json(ROOT / "configs" / "quality_aware_multimask_ctm_v1_config.json", config)


def binary_embedding_audit(resources: dict[str, Any]) -> dict[str, Any]:
    train = resources["train"]
    test = resources["test"]
    test_pairs = build_protocol_pairs(test, impostor_sample_per_user=None)
    full_mask = list(range(test.num_bits))
    g = distances_for_pairs(test.hard_pm1, test_pairs["genuine_left"], test_pairs["genuine_right"], full_mask, None)
    i = distances_for_pairs(test.hard_pm1, test_pairs["impostor_left"], test_pairs["impostor_right"], full_mask, None)
    stats = summarize_distances(g, i)
    audit = {
        "no_model_training": True,
        "binary_unchanged": True,
        "train_samples": int(train.num_samples),
        "test_samples": int(test.num_samples),
        "num_bits": int(test.num_bits),
        "train_hard_field_audit": train.field_audit,
        "test_hard_field_audit": test.field_audit,
        "test_full1024_eer": float(stats["eer"]),
        "test_full1024_auc": float(stats["auc"]),
        "test_full1024_genuine_mean": float(stats["genuine_mean"]),
        "test_full1024_impostor_mean": float(stats["impostor_mean"]),
        "reference_full1024_gate_eer": 0.07816091954022988,
        "matches_reference_full1024": bool(abs(float(stats["eer"]) - 0.07816091954022988) <= 1e-12),
    }
    write_json(ROOT / "results" / "binary_embedding_audit.json", audit)
    return audit


def write_mask_outputs(mask_entries: list[dict[str, Any]]) -> None:
    generated = {
        "num_mask_configs": int(len(mask_entries)),
        "configs": [
            {k: v for k, v in entry.items() if k != "masks"}
            | {"masks": entry["masks"]}
            for entry in mask_entries
        ],
    }
    table = [
        {
            "mask_config_name": entry["mask_config_name"],
            "mask_type": entry["mask_type"],
            "K": int(entry["K"]),
            "G": int(entry["G"]),
            "fusion_method": entry["fusion_method"],
            "lambda_div": entry.get("lambda_div"),
            "quality_source": entry.get("quality_source"),
            "mask_indices_path": entry["mask_indices_path"],
            "notes": entry.get("notes", ""),
        }
        for entry in mask_entries
    ]
    write_json(ROOT / "results" / "generated_masks.json", generated)
    write_csv(ROOT / "results" / "mask_config_table.csv", table)


def write_invalid_report(reason: str, resources: dict[str, Any] | None = None) -> None:
    payload = {
        "quality_aware_multimask_ctm_v1_valid": False,
        "reason": reason,
        "no_model_training": True,
        "binary_unchanged": True,
        "train_embeddings_loaded": bool(resources and resources.get("train") is not None),
        "test_embeddings_loaded": bool(resources and resources.get("test") is not None),
    }
    write_json(ROOT / "results" / "multimask_decision_report.json", payload)
    (ROOT / "reports" / "quality_aware_multimask_ctm_v1_report.md").write_text(
        "# Quality-Aware Diverse Multi-Mask CTM v1 Report\n\nInvalid run: " + reason + "\n",
        encoding="utf-8",
    )


def run_py_compile() -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "py_compile"] + SCRIPT_NAMES
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    ok = proc.returncode == 0
    output = (proc.stdout or "") + (proc.stderr or "")
    remove_pycache(ROOT)
    return ok, output


def main() -> None:
    print(MODE_LINE, flush=True)
    ensure_output_dirs()
    config = default_config()
    write_config(config)
    resources = load_multimask_resources()
    if resources["train"] is None or resources["test"] is None:
        write_invalid_report("train/test embeddings unavailable", resources)
        return
    if resources["train"].num_bits != resources["test"].num_bits:
        write_invalid_report("train/test bit dimensions mismatch", resources)
        return
    binary_audit = binary_embedding_audit(resources)
    print(f"loaded resources: train={resources['train'].num_samples}, test={resources['test'].num_samples}, bits={resources['test'].num_bits}", flush=True)
    print(f"missing sources: {resources['audit'].get('missing_sources', [])}", flush=True)
    print("bit quality: computing", flush=True)
    quality_rows, bit_quality_summary = compute_bit_quality(resources, config)
    print("mask generation: building baseline/random/quality/diverse/objective masks", flush=True)
    mask_entries = []
    mask_entries.extend(generate_baseline_and_quality_single_masks(quality_rows, num_bits=resources["test"].num_bits))
    mask_entries.extend(generate_random_and_diverse_multimasks(quality_rows, num_bits=resources["test"].num_bits))
    mask_entries.extend(generate_objective_specialized_masks(quality_rows))
    write_mask_outputs(mask_entries)
    diversity_rows = evaluate_mask_diversity(mask_entries, quality_rows, num_bits=resources["test"].num_bits)
    print(f"mask configs generated: {len(mask_entries)}", flush=True)
    print("CTM evaluation: single masks", flush=True)
    single_rows, single_cache = evaluate_single_masks(resources, mask_entries, quality_rows, config)
    print("CTM evaluation: multi masks and fusion", flush=True)
    multi_rows, multi_cache = evaluate_multimask_ctm(resources, mask_entries, quality_rows, config)
    all_eval_rows = single_rows + multi_rows
    all_distance_cache = {**single_cache["distances"], **multi_cache["distances"]}
    test_pairs = multi_cache.get("test_pairs") or single_cache["test_pairs"]
    print("security evaluation: unknown-key and revocation", flush=True)
    security_rows = evaluate_multimask_security(all_eval_rows, mask_entries, resources, quality_rows, test_pairs, all_distance_cache)
    best, merged_rows = select_multimask_candidate(all_eval_rows, security_rows)
    complementarity_rows = evaluate_error_pair_complementarity(all_eval_rows, security_rows, all_distance_cache, test_pairs)
    ablation_rows = build_quality_ablation(merged_rows)
    plots_skipped = plot_multimask_results(quality_rows, merged_rows, complementarity_rows, all_distance_cache)
    py_ok, py_output = run_py_compile()
    if py_output:
        write_json(ROOT / "results" / "py_compile_output.json", {"passed": py_ok, "output": py_output})
    decision = build_decision_report(resources, bit_quality_summary, mask_entries, merged_rows, best, py_ok, plots_skipped)
    write_markdown_report(best, decision, ablation_rows, merged_rows, bit_quality_summary)
    write_readme()
    remove_pycache(ROOT)

    print("\n" + MODE_LINE)
    print(f"loaded resources: train={resources['train'].path}; test={resources['test'].path}; CTM={resources['audit'].get('ctm_final_d4_path')}")
    print(f"missing sources: {resources['audit'].get('missing_sources', [])}")
    print("no_model_training true")
    print("binary_unchanged true")
    print(f"train/test embeddings loaded {resources['train'] is not None}/{resources['test'] is not None}")
    print(f"bit quality computed {bool(quality_rows)}")
    print(f"mask configs generated {len(mask_entries)}")
    print(f"fusion configs evaluated {len(merged_rows)}")
    print(f"best candidate config {best.get('config_name')}")
    print(f"best candidate role {best.get('candidate_role')}")
    print(f"best stolen-key EER {best.get('stolen_key_eer')}")
    print(f"best unknown-key EER {best.get('unknown_key_eer')}")
    print(f"best revocation {best.get('revocation')}")
    print(f"best K/G/fusion {best.get('K')}/{best.get('G')}/{best.get('fusion_method')}")
    print(f"best union coverage {best.get('union_coverage_ratio')}")
    print(f"best average mask overlap {best.get('average_pairwise_mask_overlap')}")
    print(f"beats FinalD4 single {best.get('beats_FinalD4_single')}")
    print(f"beats random multimask {best.get('beats_random_multimask')}")
    print(f"beats quality single {best.get('beats_quality_single')}")
    print(f"beats Representation v1 best {best.get('exceeds_representation_v1_best')}")
    print(f"security guardrails passed {best.get('security_guardrails_passed')}")
    print(f"recommend_promote_to_main_method {decision.get('recommend_promote_to_main_method')}")
    print(f"recommend_multimask_v2 {decision.get('recommend_multimask_v2')}")
    print(f"report path {ROOT / 'reports' / 'quality_aware_multimask_ctm_v1_report.md'}")
    print(f"py_compile passed {py_ok}")
    print(f"conclusion: {decision.get('recommendation_text', '').split('。')[0]}。")


if __name__ == "__main__":
    main()
