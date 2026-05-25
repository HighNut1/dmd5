#!/usr/bin/env python3
"""Run Week3C domain-robust KOST development on DB1 diagnostic data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import ensure_dirs  # noqa: E402
from src import active_bin_thresholds  # noqa: E402
from src import active_overlap_features  # noqa: E402
from src import candidate_eval_db1_diagnostic  # noqa: E402
from src import candidate_eval_dev  # noqa: E402
from src import candidate_registry  # noqa: E402
from src import candidate_selection  # noqa: E402
from src import db1_feature_loader  # noqa: E402
from src import db2_freeze_package_builder  # noqa: E402
from src import dynamic_fusion_candidates  # noqa: E402
from src import manuscript_update_builder  # noqa: E402
from src import quality_norm_candidates  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import score_component_builder  # noqa: E402
from src import security_guardrail_check  # noqa: E402
from src import week3c_decision  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/week3c_domain_robust_dev_config.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    if not args.run:
        print("Use --run to execute Week3C.")
        return 0
    audit = resource_audit.run()
    if audit.get("missing_required"):
        raise SystemExit(f"Missing required resources: {audit['missing_required']}")
    candidate_registry.run()
    db1_feature_loader.run()
    active_overlap_features.run()
    score_component_builder.run()
    dynamic_fusion_candidates.run()
    quality_norm_candidates.run()
    active_bin_thresholds.run()
    candidate_eval_dev.run()
    candidate_eval_db1_diagnostic.run()
    security_guardrail_check.run()
    candidate_selection.run()
    db2_freeze_package_builder.run()
    manuscript_update_builder.run()
    week3c_decision.run()
    reporting.run()
    print("Week3C domain-robust development complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
