#!/usr/bin/env python3
"""Run Week5A local/region/backbone audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import ensure_dirs  # noqa: E402
from src import architecture_option_ranker  # noqa: E402
from src import auxiliary_global_audit  # noqa: E402
from src import backbone_training_audit  # noqa: E402
from src import checkpoint_availability_audit  # noqa: E402
from src import existing_branch_scanner  # noqa: E402
from src import featuremap_hook_feasibility  # noqa: E402
from src import kost_integration_audit  # noqa: E402
from src import multiview_patch_audit  # noqa: E402
from src import rab_branch_audit  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import result_quality_audit  # noqa: E402
from src import week5b_plan_builder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/week5a_local_backbone_audit_config.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--smoke-hooks", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    if not args.run:
        print("Use --run to execute Week5A.")
        return 0
    audit = resource_audit.run()
    if audit.get("missing_required"):
        raise SystemExit(f"Missing required resources: {audit['missing_required']}")
    existing_branch_scanner.run()
    rab_branch_audit.run()
    auxiliary_global_audit.run()
    multiview_patch_audit.run()
    backbone_training_audit.run()
    featuremap_hook_feasibility.run(smoke_hooks=args.smoke_hooks)
    checkpoint_availability_audit.run()
    result_quality_audit.run()
    kost_integration_audit.run()
    architecture_option_ranker.run()
    week5b_plan_builder.run()
    reporting.run()
    print("Week5A local/backbone audit complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
