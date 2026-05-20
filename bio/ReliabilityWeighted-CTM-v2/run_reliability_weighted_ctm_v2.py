from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.bit_reliability import build_all_bit_reliability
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
from src.weight_builder import build_weight_configs


def _load_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(config["experiment_root"])
    for name in ["src", "configs", "cache", "results", "reports", "cache/weights"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    return config


def _valid_sources(sources: dict[str, Any]) -> dict[str, Any]:
    return {key: source for key, source in sources.items() if source.valid_for_reliability and source.valid_for_hard}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ReliabilityWeighted-CTM-v2.")
    parser.add_argument("--config", required=True, help="Path to reliability_weighted_v2 JSON config.")
    args = parser.parse_args()
    config = _load_config(args.config)
    audit = run_resource_audit(config)
    if audit.get("gate_failed"):
        print(json.dumps({"status": "invalid", "gate_reasons": audit.get("gate_reasons", [])}, ensure_ascii=False))
        return 2
    config["selected_dims_available"] = bool(audit.get("final_d4_selected_resources_available"))
    sources = load_all_embeddings(config)
    valid_sources = _valid_sources(sources)
    if not valid_sources:
        raise RuntimeError("no source has usable z/hard embeddings")
    canonical = valid_sources.get("R0_DataHub_Replay", next(iter(valid_sources.values())))
    splits = build_splits(config, canonical)
    pair_tables = build_pair_protocols(config, canonical, splits)
    build_all_bit_reliability(config, valid_sources, pair_tables, splits)
    build_weight_configs(config, valid_sources)
    selected = select_frozen_config(config, valid_sources, pair_tables)
    final_eval = evaluate_final_test(config, valid_sources, pair_tables["final_test"], selected, splits["final_test_indices"])
    nested_summary = run_nested_cv(config, valid_sources, canonical, splits["final_test_indices"])
    bootstrap = run_bootstrap_ci(config, final_eval["candidate_score_csv"], final_eval["baseline_pair_score_csv"])
    security = evaluate_security(config, selected)
    write_baseline_comparison(config, final_eval, nested_summary, security)
    decision = build_decision_report(config)
    write_final_report(config, decision)
    print(
        json.dumps(
            {
                "status": "completed",
                "final_test_eer": decision["final_test_eer"],
                "minimum_pass": decision["minimum_pass"],
                "strong_diagnostic": decision["strong_diagnostic"],
                "deploy_candidate": decision["deploy_candidate"],
                "selected_source": decision["selected_source"],
                "selected_weight_config_id": decision["selected_weight_config_id"],
                "bootstrap_p_improve": bootstrap.get("p_improve"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

