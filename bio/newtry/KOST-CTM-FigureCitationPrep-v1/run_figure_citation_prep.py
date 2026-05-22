#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_json
from src import citation_mapping_builder
from src import figure_caption_builder
from src import figure_spec_builder
from src import manuscript_final_check
from src import reporting
from src import resource_audit
from src import submission_todo_builder
from src import table_final_check


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build KOST-CTM figure and citation preparation package.")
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
    figure_specs = figure_spec_builder.run()
    figure_captions = figure_caption_builder.run()
    citation = citation_mapping_builder.run()
    table_check = table_final_check.run()
    manuscript_check = manuscript_final_check.run()
    todo = submission_todo_builder.run()
    report = reporting.run(
        resource=resource,
        figure_specs=figure_specs,
        figure_captions=figure_captions,
        citation=citation,
        table_check=table_check,
        manuscript_check=manuscript_check,
        todo=todo,
    )
    print(f"Figure/citation prep package written to {ROOT}")
    print(f"Report written to {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
