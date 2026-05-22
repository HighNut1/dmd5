#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_json, write_text
from src import ablation_section_builder
from src import citation_placeholder_builder
from src import conclusion_builder
from src import consistency_checker
from src import experiment_section_builder
from src import intro_builder
from src import limitation_section_builder
from src import manuscript_outline_builder
from src import method_section_builder
from src import related_problem_builder
from src import reporting
from src import resource_audit
from src import result_section_builder
from src import security_section_builder
from src import threshold_section_builder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate KOST-CTM manuscript draft from frozen final candidate package.")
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
    config_path = Path(args.config).resolve()
    if config_path.exists():
        load_json(config_path)

    resource = resource_audit.run(allow_missing_optional=args.allow_missing_optional)
    outline = manuscript_outline_builder.build()
    table_paths = result_section_builder.build_tables()
    sections = [
        "# KOST-KG: Key-Gated Orthogonal Score-Preserving Templates for Cancelable Fingerprint Authentication",
        intro_builder.build_abstract(),
        intro_builder.build_intro(),
        related_problem_builder.build(),
        ablation_section_builder.build(),
        method_section_builder.build(),
        experiment_section_builder.build(),
        result_section_builder.build(),
        security_section_builder.build(),
        threshold_section_builder.build(),
        limitation_section_builder.build(),
        conclusion_builder.build(),
        citation_placeholder_builder.build(),
    ]
    manuscript_path = reporting.write_manuscript(sections)
    write_text(ROOT / "figures_placeholder/README_figures.md", "# Figure Placeholders\n\nSuggested figures: method diagram, failure-driven development flow, threshold-transfer comparison, and security diagnostic summary.")
    consistency = consistency_checker.run()
    reporting.write_report(resource, consistency, table_paths, outline)
    print(f"Manuscript draft written to {manuscript_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
