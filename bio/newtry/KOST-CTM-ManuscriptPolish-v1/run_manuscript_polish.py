#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_json
from src import citation_placeholder_audit
from src import claim_safe_rewriter
from src import figure_plan_builder
from src import final_consistency_checker
from src import reporting
from src import resource_audit
from src import reviewer_risk_audit
from src import section_polisher
from src import submission_checklist_builder
from src import table_caption_builder
from src import terminology_normalizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build claim-safe manuscript polish package.")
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
    terminology = terminology_normalizer.run()
    manuscript_path = claim_safe_rewriter.run()
    section_notes = section_polisher.run()
    table_paths = table_caption_builder.run()
    figure_paths = figure_plan_builder.run()
    citation = citation_placeholder_audit.run()
    reviewer = reviewer_risk_audit.run()
    checklist = submission_checklist_builder.run()
    consistency = final_consistency_checker.run()
    report_path = reporting.run(
        resource=resource,
        terminology=terminology,
        manuscript_path=manuscript_path,
        section_notes=section_notes,
        table_paths=table_paths,
        figure_paths=figure_paths,
        citation=citation,
        reviewer=reviewer,
        checklist=checklist,
        consistency=consistency,
    )
    print(f"Manuscript polish package written to {ROOT}")
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
