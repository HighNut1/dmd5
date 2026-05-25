#!/usr/bin/env python3
"""Run Week11H PDS-pAUC feasibility spec and soft-decoder calibration."""

from __future__ import annotations

import argparse
import json

from src.week11h import _json_safe, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week11H no-training PDS-pAUC feasibility spec.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Device for frozen checkpoint replay.")
    args = parser.parse_args()
    print(json.dumps(_json_safe(run(device_arg=args.device)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
