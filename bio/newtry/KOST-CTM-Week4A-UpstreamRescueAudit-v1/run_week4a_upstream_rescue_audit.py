#!/usr/bin/env python3
"""Run Week4A upstream feature rescue feasibility audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import ensure_dirs  # noqa: E402
from src import active_threshold_oracle  # noqa: E402
from src import db1_feature_loader  # noqa: E402
from src import diagnostic_final_eval  # noqa: E402
from src import dim_reliability_audit  # noqa: E402
from src import feature_calibration_oracle  # noqa: E402
from src import full1024_vs_selected_audit  # noqa: E402
from src import fusion_weight_oracle  # noqa: E402
from src import oracle_upper_bound_summary  # noqa: E402
from src import per_dim_weight_oracle  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import selected_dim_rerank_oracle  # noqa: E402
from src import week4a_decision  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/week4a_upstream_rescue_audit_config.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    if not args.run:
        print("Use --run to execute Week4A.")
        return 0
    audit = resource_audit.run()
    if audit.get("missing_required"):
        raise SystemExit(f"Missing required resources: {audit['missing_required']}")
    db1_feature_loader.run()
    full1024_vs_selected_audit.run()
    dim_reliability_audit.run()
    fusion_weight_oracle.run()
    active_threshold_oracle.run()
    per_dim_weight_oracle.run()
    selected_dim_rerank_oracle.run()
    feature_calibration_oracle.run()
    diagnostic_final_eval.run()
    oracle_upper_bound_summary.run()
    week4a_decision.run()
    reporting.run()
    print("Week4A upstream rescue audit complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
