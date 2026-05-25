from __future__ import annotations

import argparse

from src.week10d import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Week10D fingerprint teacher asset gate")
    parser.add_argument("--week9h-dir", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--no-db2", action="store_true")
    args = parser.parse_args()
    if not args.run:
        raise SystemExit("pass --run to execute the asset gate")
    run(week9h_dir=args.week9h_dir, no_db2=args.no_db2)


if __name__ == "__main__":
    main()

