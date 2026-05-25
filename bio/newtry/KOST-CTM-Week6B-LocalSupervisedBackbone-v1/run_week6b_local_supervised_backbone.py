#!/usr/bin/env python3
"""Run Week6B local-supervised domain-robust backbone prototype."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_config, set_seed  # noqa: E402
from src import (  # noqa: E402
    candidate_registry,
    candidate_selection,
    data_manifest_builder,
    db1_diagnostic_eval,
    db2_freeze_candidate_builder,
    dev_eval,
    embedding_exporter,
    kost_adapter,
    local_global_model,
    model_init,
    pair_sampler,
    reporting,
    resource_audit,
    security_smoke_eval,
    trainer,
    training_losses,
    week6b_decision,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    config = load_config(args.config)
    max_steps = int(args.max_steps or config.get("training", {}).get("max_steps_default", 1000))
    if args.smoke_only:
        max_steps = min(max_steps, 10)
    config["_runtime"] = {
        "run": args.run,
        "allow_missing_optional": args.allow_missing_optional,
        "allow_cpu": args.allow_cpu,
        "max_steps": max_steps,
        "skip_training": args.skip_training,
        "smoke_only": args.smoke_only,
    }
    set_seed(int(config.get("seed", 20260523)))

    print("1/15 resource audit", flush=True)
    audit = resource_audit.run(config)
    if audit["blocking_issues"]:
        print(f"Blocking issues: {audit['blocking_issues']}", flush=True)
        return 1
    print("2/15 candidate registry", flush=True)
    registry = candidate_registry.run(config)
    print("3/15 data manifest", flush=True)
    data_manifest = data_manifest_builder.run(config)
    print("4/15 model init", flush=True)
    init_report = model_init.select_init(config)
    print("5/15 architecture + loss/sampler manifests", flush=True)
    local_global_model.write_architecture_manifest(registry["candidates"], data_manifest["num_train_classes"], config)
    training_losses.write_loss_manifest(config)
    pair_sampler.run(data_manifest)
    print("6/15 train B1-B4 / replay B0", flush=True)
    train_rows = trainer.run(config, data_manifest, init_report, max_steps=max_steps, allow_cpu=args.allow_cpu, skip_training=args.skip_training)
    print("7/15 export DB1 embeddings", flush=True)
    embeddings = embedding_exporter.run(config, data_manifest, train_rows, init_report, allow_cpu=args.allow_cpu)
    print("8/15 KOST adapter", flush=True)
    adapter_rows = kost_adapter.run(config, embeddings)
    print("9/15 dev eval", flush=True)
    dev_rows = dev_eval.run(config)
    print("10/15 DB1 diagnostic eval", flush=True)
    diag_rows = db1_diagnostic_eval.run(config, dev_rows)
    print("11/15 security smoke", flush=True)
    security_rows = security_smoke_eval.run(config, adapter_rows)
    print("12/15 candidate selection", flush=True)
    selection = candidate_selection.run(config, dev_rows, diag_rows, security_rows)
    print("13/15 DB2 freeze package", flush=True)
    db2_freeze_candidate_builder.run(config, selection)
    print("14/15 decision", flush=True)
    week6b_decision.run(config, selection, train_rows)
    print("15/15 report", flush=True)
    reporting.run()
    print("Week6B local-supervised backbone prototype complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

