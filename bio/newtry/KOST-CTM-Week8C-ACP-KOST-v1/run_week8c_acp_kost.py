#!/usr/bin/env python3
"""Run Week8C ACP-KOST two-phase package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from src import ensure_dirs, load_config, set_seed  # noqa: E402
from src import approved_asset_gate, data_manifest, diagnostic_eval, e0_replay_gate, experiment_registry  # noqa: E402
from src import exporter, freeze_package_builder, kost_kg_adapter, model_build_smoke, reporting, resource_audit  # noqa: E402
from src import security_audit, trainer, decision  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week8C ACP-KOST")
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", choices=["scaffold", "train"], required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--no-network", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[Week8C ACP-KOST] {message}", flush=True)


def scaffold(config: dict, args: argparse.Namespace) -> dict:
    log("1/9 resource audit")
    resources = resource_audit.run(config, no_network=args.no_network)
    log("2/9 approved asset gate")
    assets = approved_asset_gate.run(config)
    log("3/9 data manifest")
    manifest = data_manifest.run(config)
    log("4/9 experiment registry")
    registry = experiment_registry.run(config, assets)
    log("5/9 E0 replay hard gate")
    e0 = e0_replay_gate.run(config, resources)
    log("6/9 model build smoke")
    smoke = model_build_smoke.run(config, registry, manifest, allow_cpu=args.allow_cpu)
    log("7/9 scaffold diagnostic/security placeholders")
    diagnostic_eval.run(config, registry, e0)
    security_audit.run(config, registry, phase="scaffold")
    log("8/9 freeze template")
    freeze_package_builder.write_template(config, registry)
    log("9/9 scaffold decision/report")
    dec = decision.run(config, registry, e0, phase="scaffold")
    freeze_package_builder.run(config, registry, dec)
    reporting.run(config, phase="scaffold")
    return {"resources": resources, "assets": assets, "manifest": manifest, "registry": registry, "e0": e0, "smoke": smoke, "decision": dec}


def train_phase(config: dict, args: argparse.Namespace) -> dict:
    log("1/9 load gates/manifests")
    resources = resource_audit.run(config, no_network=args.no_network)
    assets = approved_asset_gate.run(config)
    manifest = data_manifest.run(config)
    registry = experiment_registry.run(config, assets)
    e0 = e0_replay_gate.run(config, resources)
    if not e0.get("e0_replay_pass"):
        log("E0 replay failed; stopping before E1-E5 training")
        dec = decision.run(config, registry, e0, phase="train")
        security_audit.run(config, registry, phase="blocked")
        freeze_package_builder.run(config, registry, dec)
        reporting.run(config, phase="train")
        return {"e0": e0, "decision": dec}
    log("2/9 train fixed registry")
    train_rows = trainer.run(config, manifest, registry, allow_cpu=args.allow_cpu)
    log("3/9 export embeddings")
    export_rows = exporter.run(config, manifest, registry, train_rows, allow_cpu=args.allow_cpu)
    log("4/9 KOST-KG adapter")
    kost_rows = kost_kg_adapter.run(config, registry, export_rows)
    log("5/9 dev eval")
    dev_rows = decision.write_dev_summary(config, e0, registry)
    log("6/9 DB1 diagnostic eval on frozen checkpoints")
    diagnostic_eval.run(config, registry, e0)
    log("7/9 security audit")
    security_audit.run(config, registry, phase="train")
    log("8/9 decision/freeze package")
    dec = decision.run(config, registry, e0, phase="train")
    freeze_package_builder.run(config, registry, dec)
    log("9/9 final report")
    reporting.run(config, phase="train")
    return {"train_rows": train_rows, "export_rows": export_rows, "kost_rows": kost_rows, "dev_rows": dev_rows, "decision": dec}


def main() -> int:
    args = parse_args()
    ensure_dirs()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 20260523)))
    if not args.no_network or config.get("safety", {}).get("network_allowed", False):
        raise RuntimeError("Week8C requires --no-network and network_allowed=false")
    if not args.run:
        log("Dry run requested; pass --run to execute.")
        return 0
    if args.phase == "scaffold":
        scaffold(config, args)
    else:
        train_phase(config, args)
    log("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
