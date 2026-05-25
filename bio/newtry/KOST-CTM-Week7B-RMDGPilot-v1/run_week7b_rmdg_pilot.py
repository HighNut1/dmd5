#!/usr/bin/env python3
"""Run Week7B RMDG controlled pilot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from src import ensure_dirs, load_config, set_seed  # noqa: E402
from src import absolute_anchor_replay_audit, candidate_selection, db1_diagnostic_eval, dev_eval, exporter, freeze_package_builder  # noqa: E402
from src import kost_adapter, label_quality_audit, multiview_attach_audit, pilot_groups, reporting, resource_audit, resume_model_builder  # noqa: E402
from src import decision, security_smoke, trainer, training_schedule  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week7B RMDG Pilot")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[Week7B] {message}", flush=True)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 20260523)))
    if not args.run:
        log("Dry run requested; pass --run to execute.")
        return 0
    log("1/16 resource audit and Week7A manifest reuse")
    audit, data_manifest = resource_audit.run(config)
    log("2/16 absolute anchor replay audit")
    anchor = absolute_anchor_replay_audit.run(config, audit)
    log("3/16 label quality audit")
    label = label_quality_audit.run(data_manifest)
    log("4/16 multiview attach audit")
    multiview = multiview_attach_audit.run(config, data_manifest)
    log("5/16 pre-registered pilot groups")
    registry = pilot_groups.run(config, anchor, multiview)
    log("6/16 model and training schedule manifests")
    resume_model_builder.write_model_manifest(config, registry["groups"], data_manifest["class_count"])
    training_schedule.run(config, registry, label)
    if audit.get("blocking_issue"):
        log("Blocking issue found; stopping before training.")
        selection = candidate_selection.run(config, anchor)
        freeze = freeze_package_builder.run(selection)
        decision.run(selection, freeze)
        reporting.run()
        return 2
    log("7/16 controlled pilot training")
    train_rows = trainer.run(config, data_manifest, registry, args.allow_cpu)
    log("8/16 embedding export")
    export_rows = exporter.run(config, data_manifest, registry, train_rows, args.allow_cpu)
    log("9/16 KOST adapter")
    kost_adapter.run(config, export_rows)
    log("10/16 dev eval")
    dev_eval.run(config, registry, anchor)
    log("11/16 DB1 final diagnostic eval")
    db1_diagnostic_eval.run(registry, anchor)
    log("12/16 security smoke")
    security_smoke.run(registry)
    log("13/16 candidate selection")
    selection = candidate_selection.run(config, anchor)
    log("14/16 freeze package builder")
    freeze = freeze_package_builder.run(selection)
    log("15/16 decision")
    decision.run(selection, freeze)
    log("16/16 report")
    reporting.run()
    log("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
