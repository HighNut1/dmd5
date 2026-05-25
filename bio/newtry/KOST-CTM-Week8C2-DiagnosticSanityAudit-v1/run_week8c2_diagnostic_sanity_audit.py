#!/usr/bin/env python3
"""Run the Week8C2 diagnostic sanity audit.

This audit is read-only with respect to Week8C. It does not train, does not
touch DB2, and writes only under the Week8C2 directory.
"""

from __future__ import annotations

from src.audit import run


def main() -> int:
    run()
    print("[Week8C2] diagnostic sanity audit complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
