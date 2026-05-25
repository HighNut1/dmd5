#!/usr/bin/env python3
"""Run KOST-CTM Week8A2-Plus gated revival audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from src import ensure_dirs, load_config, set_seed  # noqa: E402
from src import a2_frozen_replay_audit, asset_manifest_schema, baseline_rebuild_feasibility  # noqa: E402
from src import external_asset_candidate_builder, external_gate_v2_builder, license_conflict_resolution  # noqa: E402
from src import license_policy_audit, local_asset_rescan, p1_anchor_policy_builder  # noqa: E402
from src import privacy_ethics_review, release_scope_builder, reporting, resource_audit  # noqa: E402
from src import revival_decision, trainable_baseline_policy, week8b_plan_builder, week9a_parallel_plan_builder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week8A2-Plus Gated Revival Audit")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[Week8A2-Plus] {message}", flush=True)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 20260523)))
    if not args.run:
        log("Dry run requested; pass --run to execute.")
        return 0

    log("1/17 resource audit")
    resources = resource_audit.run(config)
    log("2/17 external gate v2")
    gate = external_gate_v2_builder.run(config)
    log("3/17 P1 frozen anchor policy")
    p1_policy = p1_anchor_policy_builder.run(resources)
    log("4/17 trainable baseline policy")
    baseline_policy = trainable_baseline_policy.run(resources, p1_policy)
    log("5/17 A2 frozen replay audit")
    a2 = a2_frozen_replay_audit.run(resources, p1_policy)
    log("6/17 asset manifest schema")
    schema = asset_manifest_schema.run(gate)
    log("7/17 local asset rescan")
    local_assets = local_asset_rescan.run(config)
    log("8/17 external asset candidates")
    candidates = external_asset_candidate_builder.run()
    log("9/17 license policy audit")
    license_audit = license_policy_audit.run(candidates, gate)
    log("10/17 license conflict resolution")
    conflict = license_conflict_resolution.run(candidates, license_audit, schema)
    log("11/17 privacy / ethics review")
    privacy = privacy_ethics_review.run(local_assets, candidates)
    log("12/17 release scope matrix")
    release = release_scope_builder.run(candidates, privacy)
    log("13/17 baseline rebuild feasibility")
    feasibility = baseline_rebuild_feasibility.run(resources, baseline_policy, a2)
    log("14/17 revival decision")
    decision = revival_decision.run(gate, p1_policy, baseline_policy, candidates, license_audit, a2, schema, conflict, privacy, release, feasibility)
    log("15/17 Week8B plan")
    week8b_plan_builder.run(decision)
    log("16/17 Week9A parallel paper pack plan")
    week9a_parallel_plan_builder.run()
    log("17/17 final report")
    reporting.run()
    log("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
