#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_json
from src import citation_todo_inserter
from src import code_availability_builder
from src import ethics_security_note_builder
from src import figure_placeholder_inserter
from src import final_submission_checker
from src import manuscript_assembler
from src import reporting
from src import resource_audit
from src import table_numbering_builder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assemble KOST-CTM human-editable submission package.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.run:
        print("Nothing to do; pass --run.")
        return 0
    ensure_dirs()
    config_path = Path(args.config)
    if config_path.exists():
        load_json(config_path)
    resource = resource_audit.run(allow_missing_optional=args.allow_missing_optional)
    draft = manuscript_assembler.run()
    figures = figure_placeholder_inserter.run()
    tables = table_numbering_builder.run()
    citations = citation_todo_inserter.run()
    code_availability = code_availability_builder.run()
    ethics = ethics_security_note_builder.run()
    check = final_submission_checker.run()
    report = reporting.run(
        resource=resource,
        draft=draft,
        figures=figures,
        tables=tables,
        citations=citations,
        code_availability=code_availability,
        ethics=ethics,
        check=check,
    )
    print(f"Submission assembly package written to {ROOT}")
    print(f"Report written to {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
