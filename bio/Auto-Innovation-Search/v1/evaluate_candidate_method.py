from __future__ import annotations

import math
import json
from typing import Any

import numpy as np

from auto_search_common import (
    REFERENCE_VALUES,
    ROOT,
    TEST_EMBEDDINGS,
    TRAIN_EMBEDDINGS,
    build_protocol_by_user,
    classify_candidate,
    compare_distance_sets,
    load_embedding_source,
    load_profile_reliability,
    mean_pair_scores,
    score_seed,
    security_cost_level,
    summarize_seed_outputs,
    write_csv,
    write_json,
)

ALPHA_GRID = [0.05, 0.10, 0.15, 0.20, 0.25]


def _read_config_rows() -> list[dict[str, Any]]:
    import csv

    path = ROOT / "results" / "candidate_config_table.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _pool(row: dict[str, Any]) -> np.ndarray:
    return np.asarray([int(x) for x in str(row["pool_bits"]).split("|") if x != ""], dtype=np.int64)


def _aux_config(row: dict[str, Any], alpha: float) -> dict[str, Any]:
    return {
        "G_aux": int(row["G_aux"]),
        "pool_size": int(row["pool_size"]),
        "max_union_coverage": float(row["max_union_coverage"]),
        "exclude_base_bits": str(row.get("exclude_base_bits", "False")).lower() == "true",
        "eta_aux": float(row.get("eta_aux", 0.025)),
        "alpha": float(alpha),
        "pool_bits": _pool(row),
    }


def _train_select_alpha(train, protocol, reliability, correction_score: np.ndarray, row: dict[str, Any]) -> dict[str, Any]:
    alpha_one = _aux_config(row, alpha=1.0)
    seed_outputs = [
        score_seed(train, protocol, idx, "stability", reliability, alpha_one, correction_score, include_security=False)
        for idx in range(5)
    ]
    alpha_rows = []
    for alpha in ALPHA_GRID:
        seed_eers = []
        seed_aucs = []
        for item in seed_outputs:
            g = ((1.0 - alpha) * item["base_genuine"] + alpha * item["genuine"]).astype(np.float32)
            i = ((1.0 - alpha) * item["base_impostor"] + alpha * item["impostor"]).astype(np.float32)
            stats = compare_distance_sets(g, i, negative_name="attack")
            seed_eers.append(float(stats["eer"]))
            seed_aucs.append(float(stats["auc"]))
        alpha_rows.append(
            {
                "alpha": float(alpha),
                "train_eer": float(np.mean(seed_eers)),
                "train_auc": float(np.mean(seed_aucs)),
                "train_eer_std": float(np.std(seed_eers)),
            }
        )
    best = sorted(alpha_rows, key=lambda x: (x["train_eer"], x["alpha"]))[0]
    return {
        "config_name": row["config_name"],
        "method_name": row["method_name"],
        "G_aux": int(row["G_aux"]),
        "pool_size": int(row["pool_size"]),
        "max_union_coverage": float(row["max_union_coverage"]),
        "selected_alpha": float(best["alpha"]),
        "train_eer": float(best["train_eer"]),
        "train_auc": float(best["train_auc"]),
        "train_eer_std": float(best["train_eer_std"]),
        "alpha_grid_results": alpha_rows,
    }


def _baseline_row(test, protocol, reliability, correction_score: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    outputs = [score_seed(test, protocol, idx, "stability", reliability, None, correction_score, include_security=True) for idx in range(100)]
    summary = summarize_seed_outputs(outputs)
    row = {
        "method_name": "Exact-Final-D4",
        "config_name": "B0_main_CTM_exact_Final_D4",
        "train_eer": math.nan,
        "test_stolen_key_eer": float(summary["eer"]),
        "test_unknown_key_eer": float(summary["unknown_key_eer"]),
        "fixed_unknown_far": float(summary["fixed_unknown_far"]),
        "revocation": float(summary["revocation"]),
        "auc": float(summary["auc"]),
        "genuine_mean": float(summary["genuine_mean"]),
        "genuine_std": float(summary["genuine_std"]),
        "impostor_mean": float(summary["impostor_mean"]),
        "impostor_std": float(summary["impostor_std"]),
        "gap": float(summary["gap"]),
        "threshold": float(summary["threshold"]),
        "union_coverage": 0.75,
        "mask_overlap": 0.0,
        "storage_multiplier": 1,
        "security_cost_level": "low",
        "beats_main_ctm": False,
        "beats_ctm_aware_v3": False,
        "beats_representation_v1_best": False,
        "security_guardrails_passed": bool(summary["unknown_key_eer"] <= REFERENCE_VALUES["unknown_guardrail"] and summary["revocation"] >= REFERENCE_VALUES["revocation_guardrail"]),
        "candidate_role": "baseline",
        "candidate_status": "reference",
        "guardrail_failed_reasons": "",
        "num_test_seeds": int(summary["num_seeds"]),
    }
    return row, outputs


def evaluate_sec_qec_ctm() -> dict[str, Any]:
    reliability, _, _ = load_profile_reliability()
    correction_score = np.load(ROOT / "cache" / "sec_qec_correction_score.npz")["correction_score"].astype(np.float32)
    train = load_embedding_source("train", TRAIN_EMBEDDINGS)
    test = load_embedding_source("test", TEST_EMBEDDINGS)
    train_protocol = build_protocol_by_user(train, impostor_sample_per_user=48, seed=20260518)
    test_protocol = build_protocol_by_user(test, impostor_sample_per_user=None)

    config_rows = _read_config_rows()
    train_selection_path = ROOT / "cache" / "sec_qec_train_alpha_selection.json"
    if train_selection_path.exists():
        train_selection = json.loads(train_selection_path.read_text(encoding="utf-8"))
    else:
        train_selection = [_train_select_alpha(train, train_protocol, reliability, correction_score, row) for row in config_rows]
        write_json(train_selection_path, train_selection)
    train_ranked = sorted(train_selection, key=lambda x: (x["train_eer"], x["max_union_coverage"], x["G_aux"], x["pool_size"]))
    selected_for_test = train_ranked[:2]

    print("evaluating exact Final-D4 baseline on test seeds 0..99", flush=True)
    baseline_eval, baseline_outputs = _baseline_row(test, test_protocol, reliability, correction_score)
    eval_rows: list[dict[str, Any]] = [baseline_eval]
    test_output_by_config: dict[str, list[dict[str, Any]]] = {"B0_main_CTM_exact_Final_D4": baseline_outputs}
    for item in selected_for_test:
        print(f"evaluating {item['config_name']} on test seeds 0..99", flush=True)
        source_row = next(row for row in config_rows if row["config_name"] == item["config_name"])
        aux = _aux_config(source_row, alpha=float(item["selected_alpha"]))
        outputs = [
            score_seed(test, test_protocol, idx, "stability", reliability, aux, correction_score, include_security=True)
            for idx in range(100)
        ]
        summary = summarize_seed_outputs(outputs)
        row: dict[str, Any] = {
            "method_name": "SEC-QEC-CTM",
            "config_name": item["config_name"],
            "train_eer": float(item["train_eer"]),
            "selected_alpha": float(item["selected_alpha"]),
            "G_aux": int(item["G_aux"]),
            "pool_size": int(item["pool_size"]),
            "max_union_coverage": float(item["max_union_coverage"]),
            "test_stolen_key_eer": float(summary["eer"]),
            "test_unknown_key_eer": float(summary["unknown_key_eer"]),
            "fixed_unknown_far": float(summary["fixed_unknown_far"]),
            "revocation": float(summary["revocation"]),
            "auc": float(summary["auc"]),
            "genuine_mean": float(summary["genuine_mean"]),
            "genuine_std": float(summary["genuine_std"]),
            "impostor_mean": float(summary["impostor_mean"]),
            "impostor_std": float(summary["impostor_std"]),
            "gap": float(summary["gap"]),
            "threshold": float(summary["threshold"]),
            "union_coverage": float(summary["union_coverage"]),
            "mask_overlap": float(summary["mask_overlap"]),
            "storage_multiplier": 2,
            "beats_main_ctm": bool(summary["eer"] < REFERENCE_VALUES["main_ctm_eer"]),
            "beats_ctm_aware_v3": bool(summary["eer"] < REFERENCE_VALUES["ctm_aware_v3_eer"]),
            "beats_representation_v1_best": bool(summary["eer"] < REFERENCE_VALUES["representation_v1_best"]),
            "num_test_seeds": int(summary["num_seeds"]),
        }
        role, status, failed = classify_candidate(row)
        row["candidate_role"] = role
        row["candidate_status"] = status
        row["guardrail_failed_reasons"] = failed
        row["security_guardrails_passed"] = bool(failed == "" and role in {"ideal_candidate", "strong_candidate"} or (float(row["test_unknown_key_eer"]) <= REFERENCE_VALUES["unknown_guardrail"] and float(row["revocation"]) >= REFERENCE_VALUES["revocation_guardrail"] and float(row["union_coverage"]) <= 0.75))
        row["security_cost_level"] = security_cost_level(row["union_coverage"], 2, row["revocation"], row["test_unknown_key_eer"])
        eval_rows.append(row)
        test_output_by_config[item["config_name"]] = outputs

    write_csv(ROOT / "results" / "candidate_eval.csv", eval_rows)
    security_fields = [
        "method_name",
        "config_name",
        "test_stolen_key_eer",
        "test_unknown_key_eer",
        "fixed_unknown_far",
        "revocation",
        "union_coverage",
        "mask_overlap",
        "storage_multiplier",
        "security_cost_level",
        "security_guardrails_passed",
        "guardrail_failed_reasons",
    ]
    write_csv(ROOT / "results" / "candidate_security_eval.csv", eval_rows, security_fields)

    best_nonbaseline = sorted(
        [row for row in eval_rows if row["method_name"] != "Exact-Final-D4"],
        key=lambda row: ({"ideal_candidate": 0, "strong_candidate": 1, "effective_progress": 2, "security_risk_progress": 3, "no_gain": 4}.get(row["candidate_role"], 9), float(row["test_stolen_key_eer"])),
    )[0]
    pair_scores = mean_pair_scores(test_output_by_config[best_nonbaseline["config_name"]])
    np.savez_compressed(
        ROOT / "cache" / "best_pair_scores.npz",
        baseline_genuine=pair_scores["base_genuine"],
        baseline_impostor=pair_scores["base_impostor"],
        candidate_genuine=pair_scores["genuine"],
        candidate_impostor=pair_scores["impostor"],
    )
    write_json(
        ROOT / "cache" / "candidate_eval_summary.json",
        {
            "num_train_configs": int(len(train_selection)),
            "num_test_configs": int(len(eval_rows) - 1),
            "selected_for_test": selected_for_test,
            "best_test_config": best_nonbaseline,
        },
    )
    return {"eval_rows": eval_rows, "best": best_nonbaseline}


def main() -> None:
    evaluate_sec_qec_ctm()


if __name__ == "__main__":
    main()
