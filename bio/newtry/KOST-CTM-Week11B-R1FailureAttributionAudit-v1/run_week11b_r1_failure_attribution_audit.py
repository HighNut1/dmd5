#!/usr/bin/env python3
"""Run Week11B R1 failure attribution audit."""

from __future__ import annotations

import json

from src.week11b import _json_safe, run


def main() -> None:
    decision = run()
    print(json.dumps(_json_safe(decision), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

