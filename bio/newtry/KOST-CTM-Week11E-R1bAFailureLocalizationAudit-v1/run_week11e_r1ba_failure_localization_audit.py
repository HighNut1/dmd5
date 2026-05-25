#!/usr/bin/env python3
"""Run Week11E R1b-A failure localization audit."""

from __future__ import annotations

import argparse
import json

from src.week11e import _json_safe, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week11E no-training R1b-A failure localization audit.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Device for replay/diagnostic gradients.")
    args = parser.parse_args()
    print(json.dumps(_json_safe(run(device_arg=args.device)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

