#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_json
from src import claim_language_audit
from src import final_claim_matrix
from src import limitations_audit
from src import metric_consistency_audit
from src import paper_asset_audit
from src import reproduction_package_audit
from src import resource_audit
from src import reporting
from src import security_claim_audit
from src import threshold_claim_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit KOST-CTM final candidate claims and manuscript readiness.")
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
    metrics = metric_consistency_audit.run()
    language = claim_language_audit.run()
    security = security_claim_audit.run()
    threshold = threshold_claim_audit.run()
    reproduction = reproduction_package_audit.run()
    paper_assets = paper_asset_audit.run()
    limitations = limitations_audit.run()
    matrix = final_claim_matrix.run()
    reporting.run(resource, metrics, language, security, threshold, reproduction, paper_assets, limitations, matrix)
    print("KOST-CTM ClaimAudit-v1 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
