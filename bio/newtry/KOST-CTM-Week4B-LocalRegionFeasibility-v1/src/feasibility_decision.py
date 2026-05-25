"""Week4B feasibility decision."""

from __future__ import annotations

from typing import Any

from . import GLOBAL_C0_DEV_BALANCED, GLOBAL_C0_DEV_EER, ROOT, as_float, read_csv_dicts, read_json, write_json


def run() -> dict[str, Any]:
    dev_rows = read_csv_dicts(ROOT / "results/local_region_dev_eval_summary.csv")
    diag_rows = read_csv_dicts(ROOT / "results/local_region_db1_diagnostic_summary.csv")
    best = dev_rows[0] if dev_rows else {}
    diag_best = diag_rows[0] if diag_rows else {}
    sec = read_json(ROOT / "results/security_implication_audit.json")
    patch = read_json(ROOT / "results/patch_embedding_extractor_report.json")
    fmap = read_json(ROOT / "results/featuremap_token_extractor_report.json")
    dev_bal = as_float(best.get("dev_balanced"))
    dev_eer = as_float(best.get("dev_eer"))
    improvement = GLOBAL_C0_DEV_BALANCED - dev_bal
    rel = improvement / GLOBAL_C0_DEV_BALANCED if GLOBAL_C0_DEV_BALANCED > 0 else 0.0
    eer_gain = GLOBAL_C0_DEV_EER - dev_eer
    diag_improvement = as_float(diag_best.get("improvement_vs_global_C0"))
    security_ok = bool(sec.get("security_implications_manageable"))
    local_potential = bool((improvement >= 0.05 or rel >= 0.20) and eer_gain > 0 and str(best.get("stable")) == "True" and diag_improvement > 0 and security_ok)
    prebinary_feasible = bool(dev_rows)
    if local_potential:
        recommended = "Week4C local-region KOST candidate development on DB1 dev only; DB2 remains untouched until a separate freeze/manual gate."
        ready = True
    elif prebinary_feasible and improvement > 0:
        recommended = "Week4C should not freeze a local-region KOST candidate yet; consider supervised local/backbone training or stronger local descriptors."
        ready = False
    else:
        recommended = "Pivot to minutiae-aware/local descriptor protected matcher or write failure-aware paper."
        ready = False
    payload: dict[str, Any] = {
        "local_region_potential": local_potential,
        "patch_route_feasible": bool(patch.get("patch_token_feasible")),
        "featuremap_route_feasible": bool(fmap.get("featuremap_token_feasible")),
        "prebinary_block_route_feasible": prebinary_feasible,
        "best_dev": best,
        "best_db1_diagnostic": diag_best,
        "dev_improvement_vs_global_C0": improvement,
        "relative_dev_improvement_vs_global_C0": rel,
        "dev_eer_gain_vs_global_C0": eer_gain,
        "security_implications_manageable": security_ok,
        "recommended_next": recommended,
        "ready_for_week4C": ready,
        "DB2_accessed": False,
        "DB1_final_used_for_selection": False,
        "candidate_frozen_for_DB2": False,
    }
    write_json(ROOT / "results/week4b_feasibility_decision.json", payload)
    return payload
