from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.bootstrap_ci import run_bootstrap_ci
from src.calibrate_config import select_frozen_config
from src.compare_baselines import write_baseline_comparison
from src.embedding_loader import load_all_embeddings
from src.eval_final_test import evaluate_final_test
from src.eval_security import evaluate_security
from src.nested_cv import run_nested_cv
from src.pair_builder import build_pair_protocols
from src.reporting import build_decision_report, write_final_report
from src.resource_audit import run_resource_audit
from src.split_builder import build_splits
from src.weighted_distance import build_score_configs, score_configs


def _load_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(config["experiment_root"])
    for name in ["cache", "results", "reports", "src", "configs"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    return config


def _spec_from_selected(selected: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": selected["source_id"],
        "checkpoint": selected.get("checkpoint", ""),
        "method": selected["method"],
        "candidate_for_selection": True,
        "w_max": selected.get("w_max", ""),
        "selected_dims_used": bool(selected.get("selected_dims_used")),
        "selected_resource_mode": selected.get("selected_resource_mode", ""),
    }


def _unique_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, bool]] = set()
    for spec in specs:
        key = (spec["source_id"], spec["method"], str(spec.get("w_max", "")), bool(spec.get("selected_dims_used")))
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run calibrated confidence-weighted CTM diagnostics.")
    parser.add_argument("--config", required=True, help="Path to JSON config.")
    args = parser.parse_args()
    config = _load_config(args.config)
    audit = run_resource_audit(config)
    if audit.get("gate_failed"):
        return 2
    sources = load_all_embeddings(config)
    valid_sources = {key: value for key, value in sources.items() if value.valid_for_weighted}
    if "R0_DataHub_Replay" in valid_sources:
        canonical = valid_sources["R0_DataHub_Replay"]
    elif valid_sources:
        canonical = next(iter(valid_sources.values()))
    else:
        raise RuntimeError("no valid embeddings available")
    splits = build_splits(config, canonical)
    pair_tables = build_pair_protocols(config, canonical, splits)
    selected_available = bool(audit.get("final_d4_selected_resources_available"))
    specs = build_score_configs(config, selected_available)
    score_configs(config, valid_sources, pair_tables, specs, ["calibration", "validation"], append_inventory=False)
    selected = select_frozen_config(config)
    selected_spec = _spec_from_selected(selected)
    baseline_specs = [
        {
            "source_id": "R0_DataHub_Replay",
            "checkpoint": "DataHub/v1_experiment_readiness/r0_replay",
            "method": "hard_hamming_selected",
            "candidate_for_selection": False,
            "w_max": "",
            "selected_dims_used": bool(selected_available),
            "selected_resource_mode": "profile_cache_seed0" if selected_available else "full1024",
        }
    ]
    if "OFGv1_G2_multichannel_epoch001" in valid_sources:
        baseline_specs.append(
            {
                "source_id": "OFGv1_G2_multichannel_epoch001",
                "checkpoint": "OFG-HashNet-v1/G2_OFG_multichannel/epoch001",
                "method": "hard_hamming_selected",
                "candidate_for_selection": False,
                "w_max": "",
                "selected_dims_used": bool(selected_available),
                "selected_resource_mode": "profile_cache_seed0" if selected_available else "full1024",
            }
        )
    final_specs = _unique_specs([selected_spec] + baseline_specs)
    final_rows = score_configs(config, valid_sources, pair_tables, final_specs, ["final_test"], append_inventory=True)
    final_eval = evaluate_final_test(config, valid_sources, pair_tables["final_test"], selected, final_rows, splits["final_test_indices"])
    nested_summary = run_nested_cv(config, valid_sources, canonical, specs, splits["final_test_indices"])
    candidate_score_csv = final_eval["candidate_score_csv"]
    baseline_score_csv = final_eval["baseline_pair_score_csv"]
    bootstrap = run_bootstrap_ci(config, candidate_score_csv, baseline_score_csv)
    security = evaluate_security(config, selected)
    write_baseline_comparison(config, final_eval, security)
    decision = build_decision_report(config)
    write_final_report(config, decision)
    print(json.dumps({"status": "completed", "final_test_eer": decision["final_test_eer"], "deploy_candidate": decision["deploy_candidate"]}, ensure_ascii=False))
    _ = nested_summary, bootstrap
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
