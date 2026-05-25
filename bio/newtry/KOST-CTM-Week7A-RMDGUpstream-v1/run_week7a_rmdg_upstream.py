#!/usr/bin/env python3
"""Run Week7A RMDG upstream smoke."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from src import ensure_dirs, load_config, set_seed  # noqa: E402
from src import data_manifest, db1_diagnostic_eval, decision, dev_eval, exporter, kost_adapter, losses, manual_external_gate  # noqa: E402
from src import model_registry, pseudo_label_builder, reporting, resource_audit, rmdg_model, security_smoke, trainer, training_groups  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week7A RMDG Upstream Smoke")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[Week7A] {message}", flush=True)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 20260523)))
    if not args.run:
        log("Dry run requested; pass --run to execute.")
        return 0
    log("1/15 resource audit")
    audit = resource_audit.run(config)
    log("2/15 manual external gate")
    gate = manual_external_gate.run(config)
    if audit.get("blocking_issue"):
        log("Blocking resource issue found; stopping before training and writing safety report.")
        empty_registry = training_groups.run(config, gate, {"pseudo_labels_available": False})
        decision.run(config, audit, empty_registry)
        reporting.run()
        return 2
    log("3/15 data manifest and DB1 inner split")
    manifest = data_manifest.run(config)
    log("4/15 model init")
    init_report = model_registry.select_init(config)
    if not init_report.get("selected_init"):
        raise RuntimeError("No compatible model init resource found")
    log("5/15 pseudo label manifest")
    pseudo = pseudo_label_builder.run(config, gate)
    log("6/15 pre-registered training groups")
    registry = training_groups.run(config, gate, pseudo)
    log("7/15 architecture and loss manifests")
    rmdg_model.write_architecture_manifest(config, registry["groups"], manifest["class_count"], init_report)
    losses.write_loss_manifest(config)
    log("8/15 smoke training")
    train_rows = trainer.run(config, manifest, registry, init_report, args.allow_cpu)
    log("9/15 embedding export")
    export_rows = exporter.run(config, manifest, registry, train_rows, args.allow_cpu)
    log("10/15 KOST adapter")
    kost_adapter.run(config, registry, export_rows)
    log("11/15 dev eval")
    dev_eval.run(config, registry)
    log("12/15 DB1 final diagnostic eval")
    db1_diagnostic_eval.run(registry)
    log("13/15 security smoke")
    security_smoke.run(registry)
    log("14/15 decision")
    decision.run(config, audit, registry)
    log("15/15 report")
    reporting.run()
    log("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
