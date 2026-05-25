#!/usr/bin/env python3
"""Run Week11D R1 replay + R1b-A first-line execution."""

from __future__ import annotations

import argparse
import json

from src.week11d import _json_safe, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week11D R1 replay and R1b-A first-line execution.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Training device.")
    args = parser.parse_args()
    print(json.dumps(_json_safe(run(device_arg=args.device)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

