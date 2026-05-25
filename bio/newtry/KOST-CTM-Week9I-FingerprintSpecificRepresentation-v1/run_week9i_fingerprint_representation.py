#!/usr/bin/env python3
"""Run Week9I fingerprint-specific representation training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.week9i import run_week9i  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute Week9I")
    parser.add_argument("--no-network", action="store_true", help="record and enforce no network use")
    parser.add_argument("--no-db2", action="store_true", help="forbid DB2 access")
    parser.add_argument("--allow-cpu", action="store_true", help="allow CPU fallback")
    parser.add_argument("--py-compile-passed", action="store_true", help="record successful py_compile")
    args = parser.parse_args()
    if not args.run:
        parser.error("--run is required")
    payload = run_week9i(
        no_network=args.no_network,
        no_db2=args.no_db2,
        allow_cpu=args.allow_cpu,
        py_compile_passed=args.py_compile_passed,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

