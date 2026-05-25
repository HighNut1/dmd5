#!/usr/bin/env python3
"""Run Week11G R1b-B Geometry-Locked diagnostic execution."""

from __future__ import annotations

import argparse
import json

from src.week11g import _json_safe, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week11G R1b-B Geometry-Locked diagnostic execution.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Training device.")
    args = parser.parse_args()
    print(json.dumps(_json_safe(run(device_arg=args.device)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

