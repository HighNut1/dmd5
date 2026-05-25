#!/usr/bin/env python3
"""Run Week8A synthetic augmentation feasibility and gate audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from src import ensure_dirs, load_config, set_seed  # noqa: E402
from src import compute_fit_audit, decision, legacy_anchor_recoverability_audit, license_audit, local_enhancer_inventory  # noqa: E402
from src import local_generator_inventory, local_sample_smoke, manual_synth_gate, modality_fit_audit, paper_pivot_builder  # noqa: E402
from src import reporting, resource_audit, sample_quality_audit, week8b_plan_builder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week8A Synth Aug Audit")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[Week8A] {message}", flush=True)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 20260523)))
    if not args.run:
        log("Dry run requested; pass --run to execute.")
        return 0
    log("1/14 resource audit")
    resources = resource_audit.run(config)
    log("2/14 legacy anchor recoverability")
    recover = legacy_anchor_recoverability_audit.run(config, resources)
    log("3/14 manual synth gate")
    gate = manual_synth_gate.run(config)
    log("4/14 local generator inventory")
    generators = local_generator_inventory.run(config)
    log("5/14 local enhancer inventory")
    enhancers = local_enhancer_inventory.run(config)
    log("6/14 license audit")
    licenses = license_audit.run(generators, enhancers, gate)
    log("7/14 modality fit audit")
    modality = modality_fit_audit.run(generators, enhancers)
    log("8/14 compute fit audit")
    compute = compute_fit_audit.run(generators, enhancers)
    log("9/14 local sample smoke")
    smoke = local_sample_smoke.run(config, gate, licenses, compute)
    log("10/14 sample quality audit")
    sample_quality_audit.run(smoke)
    log("11/14 decision")
    dec = decision.run(recover, gate, licenses, modality, compute, smoke)
    log("12/14 Week8B plan")
    week8b_plan_builder.run(dec)
    log("13/14 paper pivot plan")
    paper_pivot_builder.run()
    log("14/14 report")
    reporting.run()
    log("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
