#!/usr/bin/env python3
"""Run Week2F fresh-failure attribution.

This script performs read-only diagnostics over Week2E outputs. It never
modifies prior experiment directories and never reruns fresh validation with a
changed protocol.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, read_json  # noqa: E402
from src import baseline_gap_audit  # noqa: E402
from src import component_distribution_audit  # noqa: E402
from src import dataset_quality_audit  # noqa: E402
from src import exporter_domain_audit  # noqa: E402
from src import failure_decision  # noqa: E402
from src import manuscript_update_builder  # noqa: E402
from src import protocol_integrity_audit  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import score_distribution_audit  # noqa: E402
from src import security_failure_audit  # noqa: E402
from src import split_distribution_audit  # noqa: E402
from src import threshold_failure_audit  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week2F failure attribution")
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
        print("Week2F blocked: missing required resources")
        return 1
    if not args.run:
        print("Week2F resource audit completed; pass --run for attribution")
        return 0
    protocol = protocol_integrity_audit.run()
    quality = dataset_quality_audit.run()
    split = split_distribution_audit.run()
    component = component_distribution_audit.run()
    score = score_distribution_audit.run()
    threshold = threshold_failure_audit.run()
    domain = exporter_domain_audit.run()
    security = security_failure_audit.run()
    baseline = baseline_gap_audit.run()
    manuscript = manuscript_update_builder.run()
    decision = failure_decision.run(protocol, quality, split, component, score, threshold, domain, security, baseline)
    reporting.run(protocol, quality, split, component, score, threshold, domain, security, baseline, manuscript, decision)
    print("Week2F fresh failure attribution completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

