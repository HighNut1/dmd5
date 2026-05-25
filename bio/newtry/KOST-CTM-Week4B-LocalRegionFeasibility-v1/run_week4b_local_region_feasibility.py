#!/usr/bin/env python3
"""Run Week4B local-region feasibility audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import ensure_dirs  # noqa: E402
from src import featuremap_token_extractor  # noqa: E402
from src import feasibility_decision  # noqa: E402
from src import image_patch_dataset  # noqa: E402
from src import local_region_eval_db1_diagnostic  # noqa: E402
from src import local_region_eval_dev  # noqa: E402
from src import local_region_score_builder  # noqa: E402
from src import model_featuremap_audit  # noqa: E402
from src import patch_embedding_extractor  # noqa: E402
from src import prebinary_block_tokens  # noqa: E402
from src import region_aggregation_oracle  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import security_implication_audit  # noqa: E402
from src import selected_dims_sanity_check  # noqa: E402
from src import week4c_plan_builder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/week4b_local_region_feasibility_config.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--max-patch-images", type=int, default=None)
    parser.add_argument("--skip-patch-forward", action="store_true")
    parser.add_argument("--skip-featuremap", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    if not args.run:
        print("Use --run to execute Week4B.")
        return 0
    audit = resource_audit.run()
    if audit.get("missing_required"):
        raise SystemExit(f"Missing required resources: {audit['missing_required']}")
    selected_dims_sanity_check.run()
    model_featuremap_audit.run()
    image_patch_dataset.run()
    patch_embedding_extractor.run(skip_patch_forward=args.skip_patch_forward, max_patch_images=args.max_patch_images)
    featuremap_token_extractor.run(skip_featuremap=args.skip_featuremap)
    prebinary_block_tokens.run()
    local_region_score_builder.run()
    region_aggregation_oracle.run()
    local_region_eval_dev.run()
    local_region_eval_db1_diagnostic.run()
    security_implication_audit.run()
    feasibility_decision.run()
    week4c_plan_builder.run()
    reporting.run()
    print("Week4B local-region feasibility audit complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
