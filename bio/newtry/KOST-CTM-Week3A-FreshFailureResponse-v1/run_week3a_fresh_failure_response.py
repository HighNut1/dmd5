#!/usr/bin/env python3
"""Run Week3A fresh failure response.

This is a planning/reporting script only. It reads existing artifacts and
does not run training, matching, or fresh validation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, read_json  # noqa: E402
from src import ccfb_readiness_reassessment  # noqa: E402
from src import claim_update_builder  # noqa: E402
from src import domain_generalization_roadmap  # noqa: E402
from src import fresh_failure_lock  # noqa: E402
from src import h1_baseline_repair_plan  # noqa: E402
from src import manuscript_patch_plan  # noqa: E402
from src import next_fresh_dataset_reserver  # noqa: E402
from src import no_tuning_guardrail  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import risk_register_update  # noqa: E402
from src import week3_decision  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week3A fresh failure response")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    _config = read_json(Path(args.config), {})
    audit = resource_audit.run()
    if audit.get("blocking_issue"):
        print("Week3A blocked: missing required resources")
        return 1
    if not args.run:
        print("Week3A resource audit completed; pass --run to write response package")
        return 0
    lock = fresh_failure_lock.run()
    claims = claim_update_builder.run()
    readiness = ccfb_readiness_reassessment.run()
    h1 = h1_baseline_repair_plan.run()
    reservation = next_fresh_dataset_reserver.run()
    roadmap = domain_generalization_roadmap.run()
    patch = manuscript_patch_plan.run()
    risks = risk_register_update.run()
    guardrail = no_tuning_guardrail.run()
    decision = week3_decision.run()
    reporting.run(audit, lock, claims, readiness, h1, reservation, roadmap, patch, risks, guardrail, decision)
    print("Week3A fresh failure response completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

