#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_json
from src import artifact_hash_audit
from src import ablation_table_builder
from src import decision_summary
from src import failure_history_builder
from src import final_candidate_registry
from src import fresh_validation_harness
from src import method_spec_builder
from src import metric_collector
from src import paper_report_builder
from src import reproduction_script_builder
from src import resource_audit
from src import security_table_builder
from src import threshold_table_builder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the KOST-CTM final frozen candidate package.")
    parser.add_argument("--config", required=True, help="Final candidate package config JSON.")
    parser.add_argument("--run", action="store_true", help="Run the package builder.")
    parser.add_argument("--allow-missing-optional", action="store_true", help="Do not fail on optional historical artifacts.")
    parser.add_argument("--write-paper-assets", action="store_true", help="Write paper assets.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.run:
        print("Nothing to do; pass --run.")
        return 0

    ensure_dirs()
    config_path = Path(args.config).resolve()
    if config_path.exists():
        load_json(config_path)

    resource_audit.run(allow_missing_optional=args.allow_missing_optional)
    final_candidate_registry.run()
    artifact_hash_audit.run(config_path)
    metrics = metric_collector.run()
    method_spec_builder.run()
    ablation_rows = ablation_table_builder.run()
    security_rows = security_table_builder.run()
    threshold_rows = threshold_table_builder.run()
    failure_history_builder.run()
    reproduction_script_builder.run()
    fresh_validation_harness.run()
    decision = decision_summary.run()
    if args.write_paper_assets:
        paper_report_builder.run(metrics, ablation_rows, security_rows, threshold_rows, decision)
    else:
        paper_report_builder.run(metrics, ablation_rows, security_rows, threshold_rows, decision)

    print("KOST-CTM FinalCandidate-v1 package written under newtry/KOST-CTM-FinalCandidate-v1/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
