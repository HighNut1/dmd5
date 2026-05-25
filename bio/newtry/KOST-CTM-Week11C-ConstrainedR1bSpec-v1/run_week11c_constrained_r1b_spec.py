#!/usr/bin/env python3
"""Run Week11C constrained R1b no-training specification freeze."""

from __future__ import annotations

import json

from src.week11c import _json_safe, run


def main() -> None:
    decision = run()
    print(json.dumps(_json_safe(decision), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

