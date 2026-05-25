from __future__ import annotations

import argparse

from src.week10a import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Week10A reliability mask audit")
    parser.add_argument("--week9f-dir", required=True)
    parser.add_argument("--week9i-dir", required=True)
    parser.add_argument("--week9h-dir", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--no-network", action="store_true")
    parser.add_argument("--no-db2", action="store_true")
    args = parser.parse_args()
    if not args.run:
        raise SystemExit("pass --run to execute the audit")
    run(
        week9f_dir=args.week9f_dir,
        week9i_dir=args.week9i_dir,
        week9h_dir=args.week9h_dir,
        no_network=args.no_network,
        no_db2=args.no_db2,
    )


if __name__ == "__main__":
    main()

