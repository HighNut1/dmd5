#!/usr/bin/env python3
"""Run Week5B2 adapter effect and pipeline wiring audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_config  # noqa: E402
from src import adapter_effect_decision, checkpoint_delta_audit, embedding_delta_audit, eval_routing_audit, export_routing_audit, kost_score_delta_audit, reporting, resource_audit, synthetic_perturbation_check  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    config = load_config(args.config)
    audit = resource_audit.run(config)
    if audit["blocking_issues"]:
        print(f"Blocking issues: {audit['blocking_issues']}")
        return 1
    checkpoint = checkpoint_delta_audit.run(config)
    embedding = embedding_delta_audit.run(config)
    export = export_routing_audit.run(config)
    score = kost_score_delta_audit.run(config)
    eval_route = eval_routing_audit.run(config, score)
    synthetic = synthetic_perturbation_check.run(config)
    adapter_effect_decision.run(checkpoint, embedding, export, score, eval_route, synthetic)
    reporting.run()
    print("Week5B2 adapter effect audit complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
