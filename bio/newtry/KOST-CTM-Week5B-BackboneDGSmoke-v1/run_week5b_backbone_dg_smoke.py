#!/usr/bin/env python3
"""Run Week5B Backbone-DG-KOST smoke/prototype."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, load_config  # noqa: E402
from src import backbone_dg_model, data_source_builder, dg_losses, domain_augmentation, embedding_exporter, kost_kg_adapter, model_init_resolver, reporting, resource_audit, result_analyzer, security_smoke_eval, smoke_trainer, training_group_registry, week5c_decision  # noqa: E402
from src.db1_diagnostic_eval import run as run_db1_eval  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing-optional", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    config = load_config(args.config)
    audit = resource_audit.run(config)
    if audit["blocking_issues"]:
        print(f"Blocking issues: {audit['blocking_issues']}")
        return 1
    registry = training_group_registry.run(args.max_steps)
    data_source_builder.run(config)
    model_init_resolver.run(config)
    backbone_dg_model.run()
    domain_augmentation.run()
    dg_losses.run()
    train_summary = smoke_trainer.run(config, registry, args.max_steps, skip_training=args.skip_training)
    export_summary = embedding_exporter.run(config, train_summary)
    kost_kg_adapter.run(config, export_summary)
    eval_summary = run_db1_eval(config, registry)
    security_summary = security_smoke_eval.run(eval_summary)
    analysis = result_analyzer.run(config, eval_summary, security_summary)
    week5c_decision.run(analysis)
    reporting.run()
    print("Week5B Backbone-DG smoke complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
