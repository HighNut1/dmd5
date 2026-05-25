#!/usr/bin/env python3
"""Run Week3B baseline repair diagnosis and dev protocol setup."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, read_json  # noqa: E402
from src import alternative_baseline_plan  # noqa: E402
from src import db1_diagnostic_protocol_builder  # noqa: E402
from src import db2_confirm_guardrail  # noqa: E402
from src import h1_db1_diagnostic_baseline  # noqa: E402
from src import h1_exporter_repair_wrapper  # noqa: E402
from src import h1_old_protocol_replay  # noqa: E402
from src import h1_preprocess_diagnosis  # noqa: E402
from src import h1_replay_gap_audit  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import risk_update  # noqa: E402
from src import week3b_decision  # noqa: E402
from src import week3c_dev_protocol_builder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week3B baseline repair and dev protocol")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--skip-h1-db1-baseline", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    _config = read_json(Path(args.config), {})
    audit = resource_audit.run()
    if audit.get("blocking_issue"):
        print("Week3B blocked: missing required resources")
        return 1
    if not args.run:
        print("Week3B resource audit completed; pass --run for full setup")
        return 0
    gap = h1_replay_gap_audit.run()
    preprocess = h1_preprocess_diagnosis.run()
    repair = h1_exporter_repair_wrapper.run(gap, preprocess)
    replay = h1_old_protocol_replay.run(repair)
    h1_db1 = h1_db1_diagnostic_baseline.run(replay, skip=args.skip_h1_db1_baseline)
    alt = alternative_baseline_plan.run(replay)
    db1 = db1_diagnostic_protocol_builder.run()
    db2 = db2_confirm_guardrail.run()
    dev = week3c_dev_protocol_builder.run()
    risk = risk_update.run(replay)
    decision = week3b_decision.run(replay, h1_db1, db1, db2, dev)
    reporting.run(audit, gap, preprocess, repair, replay, h1_db1, alt, db1, db2, dev, risk, decision)
    print("Week3B baseline repair and dev protocol setup completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

