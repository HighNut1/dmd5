#!/usr/bin/env python3
"""Run Week8D evaluator repair and A2 no-training baseline audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.week8d import run_week8d


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute the audit")
    parser.add_argument("--no-network", action="store_true", help="record that network is forbidden")
    parser.add_argument("--no-db2", action="store_true", help="record that DB2 is forbidden")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({"status": "dry_run", "run_required": True}, indent=2))
        return 0
    payload = run_week8d(no_network=args.no_network, no_db2=args.no_db2)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

