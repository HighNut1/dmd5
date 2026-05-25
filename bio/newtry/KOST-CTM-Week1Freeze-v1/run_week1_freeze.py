#!/usr/bin/env python3
"""Run KOST-CTM Week1Freeze-v1.

This script only freezes metadata, protocols, and reports. It does not invoke
matchers, evaluators, threshold search, fresh validation, or model training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, read_json  # noqa: E402
from src import artifact_hash_audit  # noqa: E402
from src import data_inventory_audit  # noqa: E402
from src import eval_matrix_freezer  # noqa: E402
from src import final_method_freezer  # noqa: E402
from src import freeze_consistency_checker  # noqa: E402
from src import fresh_protocol_preregister  # noqa: E402
from src import no_tuning_policy_builder  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import risk_register_builder  # noqa: E402
from src import success_criteria_freezer  # noqa: E402
from src import venue_strategy_freezer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week1Freeze-v1")
    parser.add_argument("--config", required=True, help="Path to week1_freeze_config.json")
    parser.add_argument("--run", action="store_true", help="Write freeze outputs.")
    parser.add_argument("--allow-missing-optional", action="store_true", help="Allow optional artifacts to be absent.")
    parser.add_argument("--data-inventory-only", action="store_true", help="Only run resource audit and data inventory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_json(Path(args.config), {})
    if not args.run:
        print("Dry run requested. No outputs written.")
        print(f"Loaded config task: {config.get('task_name', 'unknown')}")
        return 0

    ensure_dirs()
    audit = resource_audit.run()
    if audit.get("required_missing"):
        reporting.write_blocked_report(audit)
        print("Blocking required resources are missing. Freeze stopped before protocol freezing.")
        return 2

    inventory = data_inventory_audit.run()
    if args.data_inventory_only:
        print("Data inventory completed. No freeze outputs beyond audit/inventory were requested.")
        return 0

    method_lock = final_method_freezer.run()
    venue_strategy = venue_strategy_freezer.run()
    fresh_protocol = fresh_protocol_preregister.run(inventory)
    eval_matrix = eval_matrix_freezer.run()
    success_criteria = success_criteria_freezer.run()
    no_tuning_policy = no_tuning_policy_builder.run()
    hashes = artifact_hash_audit.run()
    risks = risk_register_builder.run()
    consistency = freeze_consistency_checker.run(
        audit,
        method_lock,
        fresh_protocol,
        eval_matrix,
        success_criteria,
        no_tuning_policy,
        inventory,
    )
    decision = reporting.run(
        audit,
        method_lock,
        venue_strategy,
        inventory,
        fresh_protocol,
        eval_matrix,
        success_criteria,
        no_tuning_policy,
        hashes,
        risks,
        consistency,
    )
    print("Week1 freeze complete.")
    print(f"fresh_protocol_available={decision['fresh_protocol_available']}")
    print(f"ready_for_fresh_validation={decision['ready_for_fresh_validation']}")
    return 0 if consistency.get("freeze_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
