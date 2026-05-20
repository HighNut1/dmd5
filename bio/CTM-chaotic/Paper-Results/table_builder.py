from __future__ import annotations

from pathlib import Path
from typing import Any

from result_validation_utils import to_bool, to_float, write_csv


def _first_row(rows: list[dict[str, Any]], **conditions: Any) -> dict[str, Any] | None:
    for row in rows:
        matched = True
        for key, expected in conditions.items():
            value = row.get(key)
            if expected is None:
                if value not in {None, "", "NA"}:
                    matched = False
                    break
            elif str(value) != str(expected):
                matched = False
                break
        if matched:
            return row
    return None


def _all_rows(rows: list[dict[str, Any]], **conditions: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for row in rows:
        matched = True
        for key, expected in conditions.items():
            if str(row.get(key)) != str(expected):
                matched = False
                break
        if matched:
            found.append(row)
    return found


def _copy_numeric(row: dict[str, Any] | None, key: str) -> float | None:
    if row is None:
        return None
    return to_float(row.get(key))


def _copy_text(row: dict[str, Any] | None, key: str) -> str | None:
    if row is None:
        return None
    value = row.get(key)
    return None if value in {None, ""} else str(value)


def _final_d4_freeze_row(collected: dict[str, Any]) -> dict[str, Any]:
    return collected["loaded"]["final_d4_results_json"]


def _deploy_row(collected: dict[str, Any], group_name: str, scope: str) -> dict[str, Any] | None:
    rows = collected["loaded"]["deploy_refine_summary_csv"]
    return _first_row(rows, group_name=group_name, eval_scope_group=scope, seed_prefix="stability")


def _prefix_row(collected: dict[str, Any], method: str, prefix: str) -> dict[str, Any] | None:
    rows = collected["loaded"]["prefix_stability_report_csv"]
    return _first_row(rows, method=method, seed_prefix=prefix)


def _binarization_large_row(collected: dict[str, Any], group_name: str, num_ctm_seeds: int) -> dict[str, Any] | None:
    rows = collected["loaded"]["binarization_summary_csv"]
    for row in rows:
        if row.get("group_name") != group_name:
            continue
        if row.get("eval_scope") != "large_seed":
            continue
        if row.get("seed_prefix") != "stability":
            continue
        if str(row.get("num_ctm_seeds")) == str(num_ctm_seeds):
            return row
    return None


def _kcnct_row(collected: dict[str, Any], source_name: str) -> dict[str, Any] | None:
    rows = collected["loaded"]["kcnct_summary_json"]["rows"]
    return _first_row(rows, source=source_name, seed=42)


def _rankfusion_row(collected: dict[str, Any], group_name: str) -> dict[str, Any] | None:
    rows = collected["loaded"]["tie_fix_ablation_csv"]
    return _first_row(rows, group_name=group_name)


def _selected_analysis_row(collected: dict[str, Any], group_name: str) -> dict[str, Any] | None:
    rows = collected["loaded"]["selected_bit_analysis_fixed_csv"]
    return _first_row(rows, group_name=group_name)


def _main_results(collected: dict[str, Any]) -> list[dict[str, Any]]:
    final_row = _final_d4_freeze_row(collected)
    prefix_rows = collected["loaded"]["prefix_stability_report_csv"]
    deploy_rows = collected["loaded"]["deploy_refine_summary_csv"]
    bin_json = collected["loaded"]["binarization_summary_json"]

    random_large = _deploy_row(collected, "B0_random_baseline", "large_100")
    random_30 = _deploy_row(collected, "B0_random_baseline", "large_30")
    random_50 = _deploy_row(collected, "B0_random_baseline", "large_50")

    prng_30 = _first_row(collected["loaded"]["a_stability_summary_csv"], group_name="S1_iter2_prng_control", eval_scope="large_seed", num_ctm_seeds="30", seed_prefix="stability")
    prng_50 = _first_row(collected["loaded"]["a_stability_summary_csv"], group_name="S1_iter2_prng_control", eval_scope="large_seed", num_ctm_seeds="50", seed_prefix="stability")

    a_best_large = _deploy_row(collected, "B2_A_best_pure_chaos", "large_100")
    a_best_30 = _deploy_row(collected, "B2_A_best_pure_chaos", "large_30")
    a_best_50 = _deploy_row(collected, "B2_A_best_pure_chaos", "large_50")

    train_large = _deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100")
    train_30 = _deploy_row(collected, "B4_train_confidence_mean_fixed", "large_30")
    train_50 = _deploy_row(collected, "B4_train_confidence_mean_fixed", "large_50")

    r7_large = _deploy_row(collected, "B5_R7_original", "large_100")
    r7_30 = _deploy_row(collected, "B5_R7_original", "large_30")
    r7_50 = _deploy_row(collected, "B5_R7_original", "large_50")

    final_30 = _copy_numeric(final_row, "stability_large30_stolen_key_eer")
    final_50 = _copy_numeric(final_row, "stability_large50_stolen_key_eer")
    final_100 = _copy_numeric(final_row, "stability_large100_stolen_key_eer")

    kcnct = _kcnct_row(collected, "kcnct_v53_protected_sign")

    best_full_binary = bin_json["best_full_binary"]
    best_full_cont = bin_json["best_full_continuous"]
    best_full_soft = bin_json["best_soft_binary"]
    d4_binary = bin_json["D4_binary_reference"]
    d4_cont = bin_json["best_D4_continuous"]
    d4_soft = bin_json["best_D4_soft_binary"]

    d4_cont_30 = _binarization_large_row(collected, d4_cont["group_name"], 30)
    d4_cont_50 = _binarization_large_row(collected, d4_cont["group_name"], 50)
    d4_cont_100 = _binarization_large_row(collected, d4_cont["group_name"], 100)
    d4_soft_30 = _binarization_large_row(collected, d4_soft["group_name"], 30)
    d4_soft_50 = _binarization_large_row(collected, d4_soft["group_name"], 50)
    d4_soft_100 = _binarization_large_row(collected, d4_soft["group_name"], 100)

    rows = [
        {
            "method_id": "random_ctm_baseline",
            "method_name": "Random CTM baseline",
            "category": "baseline",
            "template_type": "hard_binary_CTM",
            "selector_type": "random",
            "reliability_source": "none",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": _copy_numeric(random_large, "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(random_large, "unknown_key_eer"),
            "revocation": _copy_numeric(random_large, "revocation_unlinkability"),
            "full1024_EER": _copy_numeric(final_row, "full1024_eer"),
            "large_30": _copy_numeric(random_30, "stolen_key_eer"),
            "large_50": _copy_numeric(random_50, "stolen_key_eer"),
            "large_100": _copy_numeric(random_large, "stolen_key_eer"),
            "main_metric_source": "Deploy-Refine / Reliability-Validation-Stability",
            "notes": "Large-100 reference baseline for protected CTM.",
        },
        {
            "method_id": "prng_ctm_control",
            "method_name": "PRNG CTM control",
            "category": "baseline",
            "template_type": "hard_binary_CTM",
            "selector_type": "prng_control",
            "reliability_source": "none",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": _copy_numeric(prng_50, "stolen_key_eer") or _copy_numeric(prng_30, "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(prng_50, "unknown_key_eer") or _copy_numeric(prng_30, "unknown_key_eer"),
            "revocation": _copy_numeric(prng_50, "revocation_unlinkability") or _copy_numeric(prng_30, "revocation_unlinkability"),
            "full1024_EER": _copy_numeric(final_row, "full1024_eer"),
            "large_30": _copy_numeric(prng_30, "stolen_key_eer"),
            "large_50": _copy_numeric(prng_50, "stolen_key_eer"),
            "large_100": None,
            "main_metric_source": "A-stability + Final-D4-Freeze delta reference",
            "notes": "Large-100 missing in frozen summaries; large-50 reported.",
        },
        {
            "method_id": "a_best_pure_chaos",
            "method_name": "A-best pure chaos CTM",
            "category": "baseline",
            "template_type": "hard_binary_CTM",
            "selector_type": "chebyshev_chaos",
            "reliability_source": "none",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": _copy_numeric(a_best_large, "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(a_best_large, "unknown_key_eer"),
            "revocation": _copy_numeric(a_best_large, "revocation_unlinkability"),
            "full1024_EER": _copy_numeric(final_row, "full1024_eer"),
            "large_30": _copy_numeric(a_best_30, "stolen_key_eer"),
            "large_50": _copy_numeric(a_best_50, "stolen_key_eer"),
            "large_100": _copy_numeric(a_best_large, "stolen_key_eer"),
            "main_metric_source": "Deploy-Refine / A-stability",
            "notes": "Chebyshev pure-chaos baseline before reliability.",
        },
        {
            "method_id": "train_confidence_mean_ctm",
            "method_name": "Train confidence_mean CTM",
            "category": "deployable_baseline",
            "template_type": "hard_binary_CTM",
            "selector_type": "confidence_chaos",
            "reliability_source": "train_global confidence_mean",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": True,
            "stolen_key_EER": _copy_numeric(train_large, "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(train_large, "unknown_key_eer"),
            "revocation": _copy_numeric(train_large, "revocation_unlinkability"),
            "full1024_EER": _copy_numeric(final_row, "full1024_eer"),
            "large_30": _copy_numeric(train_30, "stolen_key_eer"),
            "large_50": _copy_numeric(train_50, "stolen_key_eer"),
            "large_100": _copy_numeric(train_large, "stolen_key_eer"),
            "main_metric_source": "Deploy-Refine / B-deploy",
            "notes": "Train-only deployable confidence selector reference.",
        },
        {
            "method_id": "r7_confidence_stability",
            "method_name": "R7 confidence+stability",
            "category": "deployable_baseline",
            "template_type": "hard_binary_CTM",
            "selector_type": "confidence_chaos",
            "reliability_source": "train confidence + genuine stability",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": True,
            "stolen_key_EER": _copy_numeric(r7_large, "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(r7_large, "unknown_key_eer"),
            "revocation": _copy_numeric(r7_large, "revocation_unlinkability"),
            "full1024_EER": _copy_numeric(final_row, "full1024_eer"),
            "large_30": _copy_numeric(r7_30, "stolen_key_eer"),
            "large_50": _copy_numeric(r7_50, "stolen_key_eer"),
            "large_100": _copy_numeric(r7_large, "stolen_key_eer"),
            "main_metric_source": "Reliability-Validation-Stability",
            "notes": "Original deployable R7 before D4 refinement.",
        },
        {
            "method_id": "final_d4_hard_binary_ctm",
            "method_name": "Ours / Final D4",
            "category": "final",
            "template_type": "hard_binary_CTM",
            "selector_type": "reliability_aware_chaotic_CTM_selector",
            "reliability_source": "train confidence + genuine stability",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": True,
            "stolen_key_EER": final_100,
            "unknown_key_EER": _copy_numeric(final_row, "unknown_key_eer"),
            "revocation": _copy_numeric(final_row, "revocation_unlinkability"),
            "full1024_EER": _copy_numeric(final_row, "full1024_eer"),
            "large_30": final_30,
            "large_50": final_50,
            "large_100": final_100,
            "main_metric_source": "Final-D4-Freeze",
            "notes": "Frozen final D4 hard-binary CTM candidate.",
        },
        {
            "method_id": "kcnct_ctm",
            "method_name": "KC-NCT + CTM",
            "category": "ablation",
            "template_type": "protected_binary_CTM",
            "selector_type": "KC-NCT_protected_sign",
            "reliability_source": "protected_abs",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": True,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": _copy_numeric(kcnct, "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(kcnct, "unknown_key_eer"),
            "revocation": _copy_numeric(kcnct, "revocation_unlinkability"),
            "full1024_EER": _copy_numeric(kcnct, "full1024_eer"),
            "large_30": None,
            "large_50": None,
            "large_100": None,
            "main_metric_source": "KC-NCT_effect_retest",
            "notes": "Best KC-NCT branch for unlinkability, not kept as main scheme.",
        },
        {
            "method_id": "full_hard_binary",
            "method_name": "Full hard binary",
            "category": "full_matching",
            "template_type": "full_binary",
            "selector_type": "none",
            "reliability_source": "none",
            "uses_binarization": True,
            "uses_CTM": False,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": to_float(best_full_binary["eer"]),
            "unknown_key_EER": None,
            "revocation": None,
            "full1024_EER": to_float(best_full_binary["eer"]),
            "large_30": None,
            "large_50": None,
            "large_100": None,
            "main_metric_source": "Binarization-Ablation",
            "notes": "Full-template EER reused as main error because no stolen-key CTM applies.",
        },
        {
            "method_id": "best_full_continuous",
            "method_name": "Best full continuous",
            "category": "full_matching",
            "template_type": "full_continuous",
            "selector_type": "none",
            "reliability_source": "none",
            "uses_binarization": False,
            "uses_CTM": False,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": to_float(best_full_cont["eer"]),
            "unknown_key_EER": None,
            "revocation": None,
            "full1024_EER": to_float(best_full_cont["eer"]),
            "large_30": None,
            "large_50": None,
            "large_100": None,
            "main_metric_source": "Binarization-Ablation",
            "notes": "Best full continuous matcher.",
        },
        {
            "method_id": "best_full_soft_binary",
            "method_name": "Best full soft-binary",
            "category": "full_matching",
            "template_type": "full_soft_binary",
            "selector_type": "none",
            "reliability_source": "none",
            "uses_binarization": True,
            "uses_CTM": False,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": to_float(best_full_soft["eer"]),
            "unknown_key_EER": None,
            "revocation": None,
            "full1024_EER": to_float(best_full_soft["eer"]),
            "large_30": None,
            "large_50": None,
            "large_100": None,
            "main_metric_source": "Binarization-Ablation",
            "notes": "Best full soft-binary matcher.",
        },
        {
            "method_id": "d4_continuous_ctm",
            "method_name": "D4 continuous CTM",
            "category": "binarization_ablation",
            "template_type": "selected_dims_continuous",
            "selector_type": "D4 selector",
            "reliability_source": "train confidence + genuine stability",
            "uses_binarization": False,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": True,
            "stolen_key_EER": to_float(d4_cont["stolen_key_eer"]),
            "unknown_key_EER": to_float(d4_cont["unknown_key_eer"]),
            "revocation": to_float(d4_cont["revocation_unlinkability"]),
            "full1024_EER": None,
            "large_30": _copy_numeric(d4_cont_30, "stolen_key_eer"),
            "large_50": _copy_numeric(d4_cont_50, "stolen_key_eer"),
            "large_100": _copy_numeric(d4_cont_100, "stolen_key_eer"),
            "main_metric_source": "Binarization-Ablation",
            "notes": "Continuous selected-dimension CTM using the frozen D4 selector.",
        },
        {
            "method_id": "d4_soft_binary_ctm",
            "method_name": "D4 soft-binary CTM",
            "category": "binarization_ablation",
            "template_type": "selected_dims_soft_binary",
            "selector_type": "D4 selector",
            "reliability_source": "train confidence + genuine stability",
            "uses_binarization": True,
            "uses_CTM": True,
            "uses_KC_NCT": False,
            "uses_test_global": False,
            "uses_hidden_index_bias": False,
            "deploy_allowed": False,
            "stolen_key_EER": to_float(d4_soft["stolen_key_eer"]),
            "unknown_key_EER": to_float(d4_soft["unknown_key_eer"]),
            "revocation": to_float(d4_soft["revocation_unlinkability"]),
            "full1024_EER": None,
            "large_30": _copy_numeric(d4_soft_30, "stolen_key_eer"),
            "large_50": _copy_numeric(d4_soft_50, "stolen_key_eer"),
            "large_100": _copy_numeric(d4_soft_100, "stolen_key_eer"),
            "main_metric_source": "Binarization-Ablation",
            "notes": "Soft-binary selected-dimension CTM; unknown-key guardrail fails.",
        },
    ]
    return rows


def _method_evolution(collected: dict[str, Any]) -> list[dict[str, Any]]:
    final_row = _final_d4_freeze_row(collected)
    d4 = to_float(final_row["stability_large100_stolen_key_eer"])
    random = to_float(final_row["random_ctm_core"])
    prng = to_float(final_row["PRNG_ctm_core"])
    a_best = to_float(final_row["A_best_large100"])
    train = to_float(final_row["train_confidence_mean_large100"])
    r7 = to_float(final_row["R7_original_large100"])

    ordered = [
        ("Random CTM", random, _prefix_row(collected, "random_baseline", "stability")),
        ("PRNG CTM", prng, _first_row(collected["loaded"]["a_stability_summary_csv"], group_name="S1_iter2_prng_control", eval_scope="core_window", ctm_seed_offset="0")),
        ("A-best pure chaos", a_best, _prefix_row(collected, "A_best", "stability")),
        ("Train confidence_mean", train, _prefix_row(collected, "train_confidence_mean", "stability")),
        ("R7 original", r7, _prefix_row(collected, "R7_confidence_stability_hybrid", "stability")),
        ("Final D4", d4, None),
    ]

    rows: list[dict[str, Any]] = []
    for idx, (name, score, meta_row) in enumerate(ordered, start=1):
        prev_score = ordered[idx - 2][1] if idx > 1 else None
        delta_vs_previous = score - prev_score if score is not None and prev_score is not None else None
        delta_vs_random = score - random if score is not None and random is not None else None
        rel_vs_random = (random - score) / random if score is not None and random not in {None, 0} else None
        delta_vs_a_best = score - a_best if score is not None and a_best is not None else None
        rel_vs_a_best = (a_best - score) / a_best if score is not None and a_best not in {None, 0} else None
        unknown = to_float(meta_row["unknown_key_eer"]) if meta_row else (0.0 if name == "Final D4" else None)
        revocation = to_float(meta_row["revocation"]) if meta_row and "revocation" in meta_row else (
            to_float(meta_row["revocation_unlinkability"]) if meta_row and "revocation_unlinkability" in meta_row else (
                to_float(final_row["revocation_unlinkability"]) if name == "Final D4" else None
            )
        )
        comment = {
            "Random CTM": "Baseline reference for protected CTM.",
            "PRNG CTM": "Pseudo-random control; large-100 missing in frozen stability files.",
            "A-best pure chaos": "Chebyshev pure-chaos improvement over random.",
            "Train confidence_mean": "Train-only deployable confidence selector.",
            "R7 original": "Confidence+stability deploy reference before D4.",
            "Final D4": "Frozen final candidate from Final-D4-Freeze.",
        }[name]
        rows.append(
            {
                "stage_order": idx,
                "method_name": name,
                "stolen_key_EER": score,
                "delta_vs_previous": delta_vs_previous,
                "delta_vs_random": delta_vs_random,
                "relative_improvement_vs_random": rel_vs_random,
                "delta_vs_A_best": delta_vs_a_best,
                "relative_improvement_vs_A_best": rel_vs_a_best,
                "unknown_key_EER": unknown,
                "revocation": revocation,
                "comment": comment,
            }
        )
    return rows


def _security_metrics(collected: dict[str, Any]) -> list[dict[str, Any]]:
    deploy_rows = collected["loaded"]["deploy_refine_summary_csv"]
    main_rows = _main_results(collected)
    main_by_name = {row["method_name"]: row for row in main_rows}

    def deploy_metric(group_name: str) -> dict[str, Any] | None:
        return _first_row(deploy_rows, group_name=group_name, eval_scope_group="large_100", seed_prefix="stability")

    random = deploy_metric("B0_random_baseline")
    a_best = deploy_metric("B2_A_best_pure_chaos")
    train = deploy_metric("B4_train_confidence_mean_fixed")
    r7 = deploy_metric("B5_R7_original")
    final_row = _final_d4_freeze_row(collected)
    kcnct = _kcnct_row(collected, "kcnct_v53_protected_sign")
    bin_rows = collected["loaded"]["binarization_summary_json"]
    d4_cont = bin_rows["best_D4_continuous"]
    d4_soft = bin_rows["best_D4_soft_binary"]
    d4_cont_csv = _binarization_large_row(collected, d4_cont["group_name"], 100)
    d4_soft_csv = _binarization_large_row(collected, d4_soft["group_name"], 100)

    rows = [
        ("Random CTM", main_by_name["Random CTM baseline"]["stolen_key_EER"], _copy_numeric(random, "unknown_key_eer"), _copy_numeric(random, "unknown_key_auc"), _copy_numeric(random, "revocation_unlinkability")),
        ("A-best", main_by_name["A-best pure chaos CTM"]["stolen_key_EER"], _copy_numeric(a_best, "unknown_key_eer"), _copy_numeric(a_best, "unknown_key_auc"), _copy_numeric(a_best, "revocation_unlinkability")),
        ("Train confidence_mean", main_by_name["Train confidence_mean CTM"]["stolen_key_EER"], _copy_numeric(train, "unknown_key_eer"), _copy_numeric(train, "unknown_key_auc"), _copy_numeric(train, "revocation_unlinkability")),
        ("R7", main_by_name["R7 confidence+stability"]["stolen_key_EER"], _copy_numeric(r7, "unknown_key_eer"), _copy_numeric(r7, "unknown_key_auc"), _copy_numeric(r7, "revocation_unlinkability")),
        ("Final D4", main_by_name["Ours / Final D4"]["stolen_key_EER"], to_float(final_row["unknown_key_eer"]), to_float(final_row["unknown_key_auc"]), to_float(final_row["revocation_unlinkability"])),
        ("KC-NCT", to_float(kcnct["stolen_key_eer"]), to_float(kcnct["unknown_key_eer"]), to_float(kcnct["unknown_key_auc"]), to_float(kcnct["revocation_unlinkability"])),
        ("D4 continuous", to_float(d4_cont["stolen_key_eer"]), to_float(d4_cont["unknown_key_eer"]), _copy_numeric(d4_cont_csv, "unknown_key_auc"), to_float(d4_cont["revocation_unlinkability"])),
        ("D4 soft-binary", to_float(d4_soft["stolen_key_eer"]), to_float(d4_soft["unknown_key_eer"]), _copy_numeric(d4_soft_csv, "unknown_key_auc"), to_float(d4_soft["revocation_unlinkability"])),
    ]

    output: list[dict[str, Any]] = []
    for name, stolen, unknown, auc, rev in rows:
        guardrail_unknown = unknown is not None and unknown <= 0.001
        guardrail_revocation = rev is not None and rev >= 0.396
        output.append(
            {
                "method_name": name,
                "stolen_key_EER": stolen,
                "unknown_key_EER": unknown,
                "unknown_AUC": auc,
                "revocation": rev,
                "guardrail_unknown_passed": guardrail_unknown,
                "guardrail_revocation_passed": guardrail_revocation,
                "security_comment": "passes both guardrails" if guardrail_unknown and guardrail_revocation else "fails at least one guardrail",
            }
        )
    return output


def _stability_prefix_results(collected: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    prefixes = ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]
    method_map = {
        "R7 original": "R7_confidence_stability_hybrid",
        "Final D4": "D4_final",
        "A-best": "A_best",
        "Train confidence_mean": "train_confidence_mean",
        "Random baseline": "random_baseline",
    }

    for prefix in prefixes:
        for method_name, source_name in method_map.items():
            if source_name == "D4_final":
                row = _first_row(collected["loaded"]["final_candidate_stability_csv"], candidate_name="D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100", seed_prefix=prefix)
                stability_base = _first_row(
                    collected["loaded"]["final_candidate_stability_csv"],
                    candidate_name="D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100",
                    seed_prefix="stability",
                )
                base_large100 = _copy_numeric(stability_base, "large_100")
                current_large100 = _copy_numeric(row, "large_100")
                rows.append(
                    {
                        "method_name": method_name,
                        "seed_prefix": prefix,
                        "large_30": _copy_numeric(row, "large_30"),
                        "large_50": _copy_numeric(row, "large_50"),
                        "large_100": _copy_numeric(row, "large_100"),
                        "unknown_key_EER": _copy_numeric(row, "unknown_key_eer"),
                        "revocation": _copy_numeric(row, "revocation"),
                        "delta_vs_stability_prefix": (current_large100 - base_large100) if prefix != "stability" and current_large100 is not None and base_large100 is not None else 0.0,
                        "pass_strong_deploy": to_bool(row.get("pass_strong_deploy")) if row else None,
                        "source": "Final-D4-Freeze / Deploy-Refine final_candidate_stability",
                    }
                )
                continue

            prefix_row = _prefix_row(collected, source_name, prefix)
            rows.append(
                {
                    "method_name": method_name,
                    "seed_prefix": prefix,
                    "large_30": _copy_numeric(prefix_row, "large_30"),
                    "large_50": _copy_numeric(prefix_row, "large_50"),
                    "large_100": _copy_numeric(prefix_row, "large_100"),
                    "unknown_key_EER": _copy_numeric(prefix_row, "unknown_key_eer"),
                    "revocation": _copy_numeric(prefix_row, "revocation"),
                    "delta_vs_stability_prefix": _copy_numeric(prefix_row, "delta_vs_stability_prefix"),
                    "pass_strong_deploy": to_bool(prefix_row.get("pass_strong_deploy")) if prefix_row else None,
                    "source": "Reliability-Validation-Stability prefix_stability_report",
                }
            )
    return rows


def _kcnct_retest_ablation(collected: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    data = collected["loaded"]["kcnct_summary_json"]
    selected_sources = [
        "raw_identity",
        "kcnct_v53_protected_sign",
        "kcnct_v53_quant_conf",
        "kcnct_v53_unit_conf",
        "raw_binary_with_nct_quant_conf",
        "original_kcnct",
    ]
    keep_recommended = data["recommendation"]["keep_kcnct_recommended"]
    for source in selected_sources:
        row = _kcnct_row(collected, source)
        if row is None:
            continue
        rows.append(
            {
                "method": source,
                "full1024_EER": to_float(row["full1024_eer"]),
                "ctm_weighted_EER": to_float(row["ctm_weighted_eer"]),
                "stolen_key_EER": to_float(row["stolen_key_eer"]),
                "unknown_key_EER": to_float(row["unknown_key_eer"]),
                "revocation": to_float(row["revocation_unlinkability"]),
                "delta_vs_raw": to_float(row["delta_stolen_eer_vs_raw"]),
                "keep_as_main": source == "raw_identity" or (source == "kcnct_v53_protected_sign" and keep_recommended),
                "comment": "Raw identity reference." if source == "raw_identity" else "KC-NCT branch; not kept as main scheme.",
            }
        )
    return rows


def _chaos_selector_ablation(collected: dict[str, Any]) -> list[dict[str, Any]]:
    final_row = _final_d4_freeze_row(collected)
    b_deploy = collected["loaded"]["b_deploy_summary_json"]
    return [
        {
            "method": "Random CTM",
            "selector": "random",
            "G": 768,
            "order": None,
            "burn_in": None,
            "reliability": "none",
            "eta": None,
            "stolen_key_EER": _copy_numeric(_deploy_row(collected, "B0_random_baseline", "large_100"), "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(_deploy_row(collected, "B0_random_baseline", "large_100"), "unknown_key_eer"),
            "revocation": _copy_numeric(_deploy_row(collected, "B0_random_baseline", "large_100"), "revocation_unlinkability"),
            "deploy_allowed": False,
            "comment": "Reference random selector.",
        },
        {
            "method": "PRNG CTM",
            "selector": "prng_control",
            "G": 768,
            "order": None,
            "burn_in": None,
            "reliability": "none",
            "eta": None,
            "stolen_key_EER": to_float(collected["loaded"]["final_d4_results_json"]["PRNG_ctm_core"]),
            "unknown_key_EER": None,
            "revocation": None,
            "deploy_allowed": False,
            "comment": "Pseudo-random control.",
        },
        {
            "method": "A-best pure chaos",
            "selector": "chebyshev_chaos",
            "G": 768,
            "order": 5,
            "burn_in": 100,
            "reliability": "none",
            "eta": None,
            "stolen_key_EER": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "unknown_key_eer"),
            "revocation": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "revocation_unlinkability"),
            "deploy_allowed": False,
            "comment": "Pre-reliability chaos baseline.",
        },
        {
            "method": "B diagnostic best",
            "selector": "confidence_chaos",
            "G": 768,
            "order": 5,
            "burn_in": 100,
            "reliability": "test-global confidence_median",
            "eta": to_float(b_deploy["best_diagnostic"]["eta"]),
            "stolen_key_EER": to_float(b_deploy["best_diagnostic"]["stolen_key_eer_mean"]),
            "unknown_key_EER": to_float(b_deploy["best_diagnostic"]["unknown_key_eer_mean"]),
            "revocation": to_float(b_deploy["best_diagnostic"]["revocation_unlinkability_mean"]),
            "deploy_allowed": False,
            "comment": "Diagnostic only because it uses test-global reliability.",
        },
        {
            "method": "Train-global deploy",
            "selector": "confidence_chaos",
            "G": 768,
            "order": 5,
            "burn_in": 100,
            "reliability": "train-global confidence_mean",
            "eta": to_float(b_deploy["best_train_global"]["eta"]),
            "stolen_key_EER": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "unknown_key_eer"),
            "revocation": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "revocation_unlinkability"),
            "deploy_allowed": True,
            "comment": "Train-only deployable reliability reference.",
        },
        {
            "method": "R7",
            "selector": "confidence_chaos",
            "G": 768,
            "order": 5,
            "burn_in": 100,
            "reliability": "confidence+stability hybrid",
            "eta": 0.08,
            "stolen_key_EER": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_100"), "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_100"), "unknown_key_eer"),
            "revocation": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_100"), "revocation_unlinkability"),
            "deploy_allowed": True,
            "comment": "Validated deploy candidate before D4.",
        },
        {
            "method": "Final D4",
            "selector": "reliability-aware chaotic CTM",
            "G": 768,
            "order": 6,
            "burn_in": 100,
            "reliability": "confidence+stability hybrid",
            "eta": to_float(final_row["eta"]),
            "stolen_key_EER": to_float(final_row["stability_large100_stolen_key_eer"]),
            "unknown_key_EER": to_float(final_row["unknown_key_eer"]),
            "revocation": to_float(final_row["revocation_unlinkability"]),
            "deploy_allowed": True,
            "comment": "Frozen final deploy candidate.",
        },
    ]


def _reliability_ablation(collected: dict[str, Any]) -> list[dict[str, Any]]:
    rel_redesign = collected["loaded"]["reliability_redesign_summary_json"]
    random_control = collected["loaded"]["random_control_summary_json"]
    deploy_best = collected["loaded"]["best_deploy_refined_candidate_json"]
    final_row = _final_d4_freeze_row(collected)
    return [
        {
            "method": "A-best no reliability",
            "reliability_formula": "none",
            "source": "A-stability / Deploy-Refine",
            "eta": None,
            "stolen_key_EER": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "stolen_key_eer"),
            "large_30": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_30"), "stolen_key_eer"),
            "large_50": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_50"), "stolen_key_eer"),
            "large_100": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "unknown_key_eer"),
            "revocation": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "revocation_unlinkability"),
            "inverted_control": None,
            "shuffled_control_mean": None,
            "random_control_mean": None,
            "semantic_supported": False,
            "comment": "No reliability prior; pure chaos only.",
        },
        {
            "method": "confidence_mean",
            "reliability_formula": "normalize(train_confidence_mean)",
            "source": "B-deploy / Reliability-Validation-Stability",
            "eta": 0.08,
            "stolen_key_EER": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "stolen_key_eer"),
            "large_30": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_30"), "stolen_key_eer"),
            "large_50": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_50"), "stolen_key_eer"),
            "large_100": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "unknown_key_eer"),
            "revocation": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "revocation_unlinkability"),
            "inverted_control": to_float(random_control["inverted_train_result"]["large_30"]["stolen_key_eer_mean"]),
            "shuffled_control_mean": to_float(random_control["best_shuffled_train_reliability"]["large_30"]["stolen_key_eer_mean"]),
            "random_control_mean": to_float(random_control["best_random_reliability"]["large_30"]),
            "semantic_supported": False,
            "comment": "Train-only and deployable, but random/shuffled controls can look stronger.",
        },
        {
            "method": "stable_discriminative",
            "reliability_formula": "stability-discriminative score",
            "source": "Reliability-Redesign",
            "eta": 0.08,
            "stolen_key_EER": to_float(rel_redesign["best_stable_discriminative"]["core_mean_stolen"]),
            "large_30": to_float(rel_redesign["best_stable_discriminative"]["large_30_stolen"]),
            "large_50": to_float(rel_redesign["best_stable_discriminative"]["large_50_stolen"]),
            "large_100": None,
            "unknown_key_EER": to_float(rel_redesign["best_stable_discriminative"]["unknown_key_eer"]),
            "revocation": to_float(rel_redesign["best_stable_discriminative"]["revocation_unlinkability"]),
            "inverted_control": to_float(rel_redesign["inverted_control_summary"]["summary"]["large_30_stolen"]),
            "shuffled_control_mean": to_float(rel_redesign["shuffled_control_summary"]["best_shuffled_summary"]["large_30_stolen"]),
            "random_control_mean": to_float(rel_redesign["random_control_summary"]["best_random_summary"]["large_30_stolen"]),
            "semantic_supported": False,
            "comment": "Improves over A-best but weaker guardrails than the final hybrid.",
        },
        {
            "method": "R7 confidence+stability",
            "reliability_formula": "0.3 * normalize(confidence) + 0.7 * normalize(genuine_stability)",
            "source": "Reliability-Redesign / Reliability-Validation-Stability",
            "eta": 0.08,
            "stolen_key_EER": to_float(final_row["R7_original_large100"]),
            "large_30": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_30"), "stolen_key_eer"),
            "large_50": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_50"), "stolen_key_eer"),
            "large_100": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_100"), "stolen_key_eer"),
            "unknown_key_EER": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_100"), "unknown_key_eer"),
            "revocation": _copy_numeric(_deploy_row(collected, "B5_R7_original", "large_100"), "revocation_unlinkability"),
            "inverted_control": to_float(rel_redesign["inverted_control_summary"]["summary"]["large_30_stolen"]),
            "shuffled_control_mean": to_float(collected["loaded"]["reliability_validation_summary_json"]["key_findings"]["q7_shuffled_controls_distribution_large30"]["mean"]),
            "random_control_mean": to_float(collected["loaded"]["reliability_validation_summary_json"]["key_findings"]["q6_random_controls_distribution_large30"]["mean"]),
            "semantic_supported": True,
            "comment": "First validated train-only hybrid reliability candidate.",
        },
        {
            "method": "Final D4",
            "reliability_formula": "0.3 * rank_percentile(confidence) + 0.7 * rank_percentile(genuine_stability)",
            "source": "Final-D4-Freeze / Deploy-Refine",
            "eta": to_float(final_row["eta"]),
            "stolen_key_EER": to_float(final_row["stability_large100_stolen_key_eer"]),
            "large_30": to_float(final_row["stability_large30_stolen_key_eer"]),
            "large_50": to_float(final_row["stability_large50_stolen_key_eer"]),
            "large_100": to_float(final_row["stability_large100_stolen_key_eer"]),
            "unknown_key_EER": to_float(final_row["unknown_key_eer"]),
            "revocation": to_float(final_row["revocation_unlinkability"]),
            "inverted_control": to_float(deploy_best["controls"]["inverted_result"][1]["mean"]),
            "shuffled_control_mean": to_float(deploy_best["controls"]["shuffled_control_summary"][1]["mean"]),
            "random_control_mean": to_float(deploy_best["controls"]["random_control_summary"][1]["mean"]),
            "semantic_supported": True,
            "comment": "Final refined hybrid keeps semantics and beats R7 across all frozen prefixes.",
        },
    ]


def _rankfusion_fix_ablation(collected: dict[str, Any]) -> list[dict[str, Any]]:
    tie_rows = collected["loaded"]["tie_fix_ablation_csv"]
    final_summary = collected["final_validation"]["selected_bits_summary"]
    t0 = _first_row(tie_rows, group_name="T0_constant_current_old_bias")
    t4 = _first_row(tie_rows, group_name="T4_constant_fixed_stable_fixed_rank")
    a_best_selected = _selected_analysis_row(collected, "OLD_S2_A_best")
    train_fixed = _selected_analysis_row(collected, "G8_train_global_fixed_eta0p08")

    return [
        {
            "method": "old constant-current",
            "rank_mode": "current",
            "tie_mode": _copy_text(t0, "tie_mode"),
            "uses_bit_index_tie_break": to_bool(t0.get("uses_bit_index_tie_break")) if t0 else None,
            "selected_low_ratio": _copy_numeric(t0, "selected_low_0_255_ratio"),
            "selected_high_ratio": _copy_numeric(t0, "selected_high_768_1023_ratio"),
            "stolen_key_EER": _copy_numeric(t0, "core_mean_stolen"),
            "large_30": _copy_numeric(t0, "large_30_stolen"),
            "large_100": None,
            "interpretation": "Hidden index bias concentrates on low indices and creates artificial gains.",
        },
        {
            "method": "constant stable_fixed_rank",
            "rank_mode": "stable_fixed_rank",
            "tie_mode": _copy_text(t4, "tie_mode"),
            "uses_bit_index_tie_break": to_bool(t4.get("uses_bit_index_tie_break")) if t4 else None,
            "selected_low_ratio": _copy_numeric(t4, "selected_low_0_255_ratio"),
            "selected_high_ratio": _copy_numeric(t4, "selected_high_768_1023_ratio"),
            "stolen_key_EER": _copy_numeric(t4, "core_mean_stolen"),
            "large_30": _copy_numeric(t4, "large_30_stolen"),
            "large_100": _copy_numeric(_prefix_row(collected, "A_best", "stability"), "large_100"),
            "interpretation": "Constant reliability falls back to unbiased chaos and returns to A-best behavior.",
        },
        {
            "method": "A-best pure chaos",
            "rank_mode": "pure_chaos",
            "tie_mode": "none",
            "uses_bit_index_tie_break": False,
            "selected_low_ratio": _copy_numeric(a_best_selected, "selected_low_0_255_ratio"),
            "selected_high_ratio": _copy_numeric(a_best_selected, "selected_high_768_1023_ratio"),
            "stolen_key_EER": to_float(collected["loaded"]["final_d4_results_json"]["A_best_large100"]),
            "large_30": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_30"), "stolen_key_eer"),
            "large_100": _copy_numeric(_deploy_row(collected, "B2_A_best_pure_chaos", "large_100"), "stolen_key_eer"),
            "interpretation": "Reference unbiased chaos selection.",
        },
        {
            "method": "train-global fixed",
            "rank_mode": "stable_fixed_rank",
            "tie_mode": "average_rank",
            "uses_bit_index_tie_break": False,
            "selected_low_ratio": _copy_numeric(train_fixed, "selected_low_0_255_ratio"),
            "selected_high_ratio": _copy_numeric(train_fixed, "selected_high_768_1023_ratio"),
            "stolen_key_EER": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "stolen_key_eer"),
            "large_30": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_30"), "stolen_key_eer"),
            "large_100": _copy_numeric(_deploy_row(collected, "B4_train_confidence_mean_fixed", "large_100"), "stolen_key_eer"),
            "interpretation": "Fix removes bias while preserving deployable train-only behavior.",
        },
        {
            "method": "Final D4",
            "rank_mode": "stable_fixed_rank",
            "tie_mode": "average_rank with pure-chaos constant fallback",
            "uses_bit_index_tie_break": False,
            "selected_low_ratio": final_summary["selected_low_ratio_mean"],
            "selected_high_ratio": final_summary["selected_high_ratio_mean"],
            "stolen_key_EER": to_float(collected["loaded"]["final_d4_results_json"]["stability_large100_stolen_key_eer"]),
            "large_30": to_float(collected["loaded"]["final_d4_results_json"]["stability_large30_stolen_key_eer"]),
            "large_100": to_float(collected["loaded"]["final_d4_results_json"]["stability_large100_stolen_key_eer"]),
            "interpretation": "Frozen final selector keeps the fix and does not use bit-index tie-break.",
        },
    ]


def _binarization_ablation(collected: dict[str, Any]) -> list[dict[str, Any]]:
    bin_json = collected["loaded"]["binarization_summary_json"]
    rows = [
        ("full hard binary", bin_json["best_full_binary"], "hard-binary full matcher."),
        ("best full continuous", bin_json["best_full_continuous"], "Best full continuous matcher."),
        ("best full soft-binary", bin_json["best_soft_binary"], "Best full soft-binary matcher."),
        ("D4 hard-binary CTM", bin_json["D4_binary_reference"], "Final protected-template recommendation."),
        ("D4 continuous CTM", bin_json["best_D4_continuous"], "Continuous protected-template alternative."),
        ("D4 soft-binary CTM", bin_json["best_D4_soft_binary"], "Soft protected-template alternative."),
    ]
    output: list[dict[str, Any]] = []
    for name, row, recommendation_text in rows:
        uses_ctm = row.get("template_type") != "full_embedding"
        output.append(
            {
                "method": name,
                "template_type": row["template_type"],
                "uses_binarization": row["uses_binarization"] if "uses_binarization" in row else row["binarization_type"] != "none",
                "uses_soft_binary": row.get("binarization_type") == "soft_tanh",
                "uses_continuous": row.get("binarization_type") == "none" or row.get("uses_continuous") is True,
                "uses_CTM": uses_ctm,
                "distance": row.get("distance_type"),
                "EER_or_stolen_EER": to_float(row.get("stolen_key_eer")) or to_float(row.get("eer")),
                "unknown_key_EER": to_float(row.get("unknown_key_eer")),
                "revocation": to_float(row.get("revocation_unlinkability")),
                "guardrail_passed": row.get("security_guardrail_passed"),
                "recommendation": recommendation_text,
            }
        )
    return output


def _final_d4_freeze_summary(collected: dict[str, Any]) -> list[dict[str, Any]]:
    final_row = _final_d4_freeze_row(collected)
    validation = collected["final_validation"]
    return [
        {
            "candidate_name": final_row["candidate_name"],
            "method_name": "Ours / Final D4",
            "full1024_EER": to_float(final_row["full1024_eer"]),
            "large_30": to_float(final_row["stability_large30_stolen_key_eer"]),
            "large_50": to_float(final_row["stability_large50_stolen_key_eer"]),
            "large_100": to_float(final_row["stability_large100_stolen_key_eer"]),
            "unknown_key_EER": to_float(final_row["unknown_key_eer"]),
            "revocation": to_float(final_row["revocation_unlinkability"]),
            "prefix_mean_large100": to_float(final_row["prefix_mean_large100"]),
            "prefix_alt1_large100": to_float(final_row["prefix_alt1_large100"]),
            "prefix_alt2_large100": to_float(final_row["prefix_alt2_large100"]),
            "prefix_alt3_large100": to_float(final_row["prefix_alt3_large100"]),
            "final_candidate_frozen": validation["required_checks"]["final_candidate_frozen"],
            "proceed_to_paper_results": validation["required_checks"]["proceed_to_paper_results"],
            "paper_results_valid": validation["paper_results_valid"],
        }
    ]


def build_all_tables(collected: dict[str, Any], tables_dir: Path) -> dict[str, Any]:
    paper_valid = collected["final_validation"]["paper_results_valid"]
    main_results = _main_results(collected) if paper_valid else []
    method_evolution = _method_evolution(collected)
    security_metrics = _security_metrics(collected)
    stability_prefix = _stability_prefix_results(collected)
    kcnct = _kcnct_retest_ablation(collected)
    chaos = _chaos_selector_ablation(collected)
    reliability = _reliability_ablation(collected)
    rankfusion = _rankfusion_fix_ablation(collected)
    binarization = _binarization_ablation(collected)
    final_d4_summary = _final_d4_freeze_summary(collected)

    tables = {
        "main_results": {
            "rows": main_results,
            "fieldnames": [
                "method_id", "method_name", "category", "template_type", "selector_type", "reliability_source",
                "uses_binarization", "uses_CTM", "uses_KC_NCT", "uses_test_global", "uses_hidden_index_bias",
                "deploy_allowed", "stolen_key_EER", "unknown_key_EER", "revocation", "full1024_EER",
                "large_30", "large_50", "large_100", "main_metric_source", "notes",
            ],
            "filename": "main_results.csv",
        },
        "method_evolution": {
            "rows": method_evolution,
            "fieldnames": [
                "stage_order", "method_name", "stolen_key_EER", "delta_vs_previous", "delta_vs_random",
                "relative_improvement_vs_random", "delta_vs_A_best", "relative_improvement_vs_A_best",
                "unknown_key_EER", "revocation", "comment",
            ],
            "filename": "method_evolution.csv",
        },
        "security_metrics": {
            "rows": security_metrics,
            "fieldnames": [
                "method_name", "stolen_key_EER", "unknown_key_EER", "unknown_AUC", "revocation",
                "guardrail_unknown_passed", "guardrail_revocation_passed", "security_comment",
            ],
            "filename": "security_metrics.csv",
        },
        "stability_prefix_results": {
            "rows": stability_prefix,
            "fieldnames": [
                "method_name", "seed_prefix", "large_30", "large_50", "large_100", "unknown_key_EER",
                "revocation", "delta_vs_stability_prefix", "pass_strong_deploy", "source",
            ],
            "filename": "stability_prefix_results.csv",
        },
        "kcnct_retest_ablation": {
            "rows": kcnct,
            "fieldnames": [
                "method", "full1024_EER", "ctm_weighted_EER", "stolen_key_EER", "unknown_key_EER",
                "revocation", "delta_vs_raw", "keep_as_main", "comment",
            ],
            "filename": "kcnct_retest_ablation.csv",
        },
        "chaos_selector_ablation": {
            "rows": chaos,
            "fieldnames": [
                "method", "selector", "G", "order", "burn_in", "reliability", "eta",
                "stolen_key_EER", "unknown_key_EER", "revocation", "deploy_allowed", "comment",
            ],
            "filename": "chaos_selector_ablation.csv",
        },
        "reliability_ablation": {
            "rows": reliability,
            "fieldnames": [
                "method", "reliability_formula", "source", "eta", "stolen_key_EER", "large_30",
                "large_50", "large_100", "unknown_key_EER", "revocation", "inverted_control",
                "shuffled_control_mean", "random_control_mean", "semantic_supported", "comment",
            ],
            "filename": "reliability_ablation.csv",
        },
        "rankfusion_fix_ablation": {
            "rows": rankfusion,
            "fieldnames": [
                "method", "rank_mode", "tie_mode", "uses_bit_index_tie_break", "selected_low_ratio",
                "selected_high_ratio", "stolen_key_EER", "large_30", "large_100", "interpretation",
            ],
            "filename": "rankfusion_fix_ablation.csv",
        },
        "binarization_ablation": {
            "rows": binarization,
            "fieldnames": [
                "method", "template_type", "uses_binarization", "uses_soft_binary", "uses_continuous",
                "uses_CTM", "distance", "EER_or_stolen_EER", "unknown_key_EER", "revocation",
                "guardrail_passed", "recommendation",
            ],
            "filename": "binarization_ablation.csv",
        },
        "final_d4_freeze_summary": {
            "rows": final_d4_summary,
            "fieldnames": [
                "candidate_name", "method_name", "full1024_EER", "large_30", "large_50", "large_100",
                "unknown_key_EER", "revocation", "prefix_mean_large100", "prefix_alt1_large100",
                "prefix_alt2_large100", "prefix_alt3_large100", "final_candidate_frozen",
                "proceed_to_paper_results", "paper_results_valid",
            ],
            "filename": "final_d4_freeze_summary.csv",
        },
    }

    written_paths: dict[str, str] = {}
    for key, table in tables.items():
        path = tables_dir / table["filename"]
        write_csv(path, table["rows"], table["fieldnames"])
        written_paths[key] = str(path)

    return {"tables": tables, "paths": written_paths}
