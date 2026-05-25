#!/usr/bin/env python3
"""Run Week6A minutiae/local descriptor feasibility audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_config  # noqa: E402
from src import (  # noqa: E402
    complementarity_audit,
    db1_diagnostic_eval,
    db1_image_loader,
    dev_eval,
    global_local_hybrid_eval,
    local_patch_descriptor,
    local_score_builder,
    manual_tool_gate,
    minutiae_extractor_wrapper,
    minutiae_graph_descriptor,
    opencv_keypoint_extractor,
    protection_feasibility_audit,
    reporting,
    resource_audit,
    tool_availability_audit,
    week6a_decision,
    week6b_plan_builder,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--skip-external-tools", action="store_true")
    parser.add_argument("--allow-opencv-only", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    config = load_config(args.config)
    config["_runtime"] = {
        "run": bool(args.run),
        "allow_missing_optional": bool(args.allow_missing_optional),
        "max_images": args.max_images,
        "skip_external_tools": bool(args.skip_external_tools),
        "allow_opencv_only": bool(args.allow_opencv_only),
    }

    print("1/17 resource audit")
    audit = resource_audit.run(config)
    if audit["blocking_issues"]:
        print(f"Blocking issues: {audit['blocking_issues']}")
        return 1

    print("2/17 tool availability audit")
    tools = tool_availability_audit.run(config)
    print("3/17 manual tool gate")
    gate = manual_tool_gate.run(config, tools)
    print("4/17 DB1 image loader")
    db1_image_loader.run(config)
    print("5/17 minutiae extractor wrapper")
    minutiae_extractor_wrapper.run(config, tools, gate)
    print("6/17 OpenCV keypoint extractor")
    opencv_keypoint_extractor.run(config, tools)
    print("7/17 local patch descriptor")
    local_patch_descriptor.run(config, tools)
    print("8/17 minutiae graph descriptor")
    minutiae_graph_descriptor.run(config)
    print("9/17 local score builder")
    local_score_builder.run(config, gate)
    print("10/17 development eval")
    dev_rows = dev_eval.run(config)
    print("11/17 DB1 diagnostic eval")
    diag_rows = db1_diagnostic_eval.run(config, dev_rows)
    print("12/17 global-local hybrid eval")
    global_local_hybrid_eval.run(config, dev_rows)
    print("13/17 complementarity audit")
    complementarity_audit.run(config, dev_rows)
    print("14/17 protection feasibility audit")
    protection = protection_feasibility_audit.run(config)
    print("15/17 Week6A decision")
    decision = week6a_decision.run(config, dev_rows, diag_rows, protection)
    print("16/17 Week6B plan")
    week6b_plan_builder.run(config, decision)
    print("17/17 report")
    reporting.run()
    print("Week6A minutiae/local descriptor feasibility audit complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

