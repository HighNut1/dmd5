#!/usr/bin/env python3
"""Run Week11F no-training R1b-B Geometry-Locked diagnostic spec."""

from __future__ import annotations

import json

from src.week11f import _json_safe, run


def main() -> None:
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

