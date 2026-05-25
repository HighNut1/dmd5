#!/usr/bin/env python3
"""Run KOST-CTM Week2 fresh validation.

The script enforces the manual gate before any split, embedding export, pair
building, matching, scoring, bootstrap, or decision logic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import ensure_dirs, read_json, write_csv, write_json, write_skipped_full_outputs  # noqa: E402
from src import baseline_h1_eval  # noqa: E402
from src import bootstrap_fresh_eval  # noqa: E402
from src import embedding_exporter  # noqa: E402
from src import exporter_alignment_decision  # noqa: E402
from src import exporter_alignment_diagnosis  # noqa: E402
from src import exporter_reference_check  # noqa: E402
from src import fresh_dataset_audit  # noqa: E402
from src import fresh_decision  # noqa: E402
from src import frozen_image_dataset  # noqa: E402
from src import fresh_split_builder  # noqa: E402
from src import g2_oracle_eval  # noqa: E402
from src import g2_oracle_caveat_builder  # noqa: E402
from src import kost_kg_final_eval  # noqa: E402
from src import kost_kg_old_protocol_replay_gate  # noqa: E402
from src import kost_v1_h2_eval  # noqa: E402
from src import h1_old_protocol_replay_gate  # noqa: E402
from src import manual_gate  # noqa: E402
from src import method_specific_exporter_gate  # noqa: E402
from src import model_resource_resolver  # noqa: E402
from src import g2_component_impact_audit  # noqa: E402
from src import old_protocol_replay_gate  # noqa: E402
from src import pair_table_builder  # noqa: E402
from src import preprocess_trace_audit  # noqa: E402
from src import reference_dtype_precision_audit  # noqa: E402
from src import reporting  # noqa: E402
from src import resource_audit  # noqa: E402
from src import resume_fresh_validation  # noqa: E402
from src import security_fresh_eval  # noqa: E402
from src import subgroup_fresh_eval  # noqa: E402
from src import week2d_decision  # noqa: E402
from src import znorm_t11_old_protocol_replay_gate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOST-CTM Week2 fresh validation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--skip-optional-baselines", action="store_true")
    parser.add_argument("--exporter-bridge", action="store_true")
    parser.add_argument("--reference-check-only", action="store_true")
    parser.add_argument("--resume-after-export", action="store_true")
    parser.add_argument("--allow-lower-confidence-export", action="store_true", default=False)
    parser.add_argument("--alignment-resolution", action="store_true")
    parser.add_argument("--old-protocol-replay", action="store_true")
    parser.add_argument("--continue-if-alignment-resolved", action="store_true")
    parser.add_argument("--method-specific-gate", action="store_true")
    parser.add_argument("--continue-if-method-gate-allowed", "--continue-if-method-gate-pass", action="store_true")
    return parser.parse_args()


def _write_skipped_split(reason: str) -> None:
    write_json(
        ROOT / "results/fresh_split_manifest.json",
        {
            "status": "skipped",
            "reason": reason,
            "written_before_embedding_export": False,
            "final_split_used_for_threshold_or_znorm": False,
        },
    )
    write_csv(
        ROOT / "results/fresh_split_manifest.csv",
        [],
        ["index", "path", "finger_id", "impression_id", "parser_confidence", "parse_rule", "split"],
    )


def _write_eval_summary(evals: list[dict[str, Any]]) -> None:
    rows = []
    for ev in evals:
        rows.append(
            {
                "method": ev.get("method"),
                "fresh_EER": ev.get("fresh_reference_EER"),
                "allpairs": ev.get("fresh_allpairs"),
                "FAR_at_threshold": ev.get("fresh_final_FAR", ev.get("FAR_at_threshold", ev.get("FAR_at_reference_threshold"))),
                "FRR_at_threshold": ev.get("fresh_final_FRR", ev.get("FRR_at_threshold", ev.get("FRR_at_reference_threshold"))),
                "balanced": ev.get("fresh_balanced_error", ev.get("balanced")),
                "notes": ev.get("notes", ""),
            }
        )
    write_csv(
        ROOT / "results/fresh_eval_summary.csv",
        rows,
        ["method", "fresh_EER", "allpairs", "FAR_at_threshold", "FRR_at_threshold", "balanced", "notes"],
    )


def main() -> int:
    args = parse_args()
    ensure_dirs()
    config = read_json(Path(args.config), {})

    if args.method_specific_gate:
        resource_audit.run()
        manual_gate.run()
        fresh_dataset_audit.run()
        h1_gate = h1_old_protocol_replay_gate.run(allow_cpu=args.allow_cpu)
        kost_gate = kost_kg_old_protocol_replay_gate.run()
        znorm_gate = znorm_t11_old_protocol_replay_gate.run()
        g2_caveat = g2_oracle_caveat_builder.run()
        method_gate = method_specific_exporter_gate.run(h1_gate, kost_gate, znorm_gate, g2_caveat)
        decision = week2d_decision.run(method_gate)
        reporting.run_week2d_method_gate_report(h1_gate, kost_gate, znorm_gate, g2_caveat, method_gate, decision)
        print("Week2D method-specific exporter gate completed.")
        return 0

    if args.continue_if_method_gate_allowed:
        audit = resource_audit.run()
        gate = manual_gate.run()
        dataset_audit = fresh_dataset_audit.run()
        split = read_json(ROOT / "results/fresh_split_manifest.json", {})
        decision = read_json(ROOT / "results/week2d_decision.json", {})
        if decision.get("full_validation_allowed") is not True:
            reporting.run_week2d_method_gate_report()
            print("Week2D continue blocked: method-specific gate does not allow full validation.")
            return 1
        embedding = embedding_exporter.run_after_week2d_decision(config, allow_cpu=args.allow_cpu, force_rebuild=args.force_rebuild)
        resumed = resume_fresh_validation.run(
            manual_gate=gate,
            resource_audit=audit,
            dataset_audit=dataset_audit,
            split=split,
            embedding=embedding,
            bootstrap_n=args.bootstrap_n,
            max_pairs=args.max_pairs or None,
            method_specific_gate=True,
        )
        reporting.run_week2d_method_gate_report(resumed=resumed)
        print("Week2D method gate allowed; fresh validation resumed.")
        return 0

    if args.alignment_resolution:
        audit = resource_audit.run()
        gate = manual_gate.run()
        dataset_audit = fresh_dataset_audit.run()
        resolver = model_resource_resolver.run()
        frozen_dataset = frozen_image_dataset.run()
        reference = read_json(ROOT / "results/exporter_reference_check.json", {})
        if not reference:
            reference = exporter_reference_check.run(resolver, frozen_dataset, allow_cpu=args.allow_cpu)
        dtype = reference_dtype_precision_audit.run()
        prep = preprocess_trace_audit.run()
        diagnosis = exporter_alignment_diagnosis.run()
        component = g2_component_impact_audit.run()
        replay = old_protocol_replay_gate.run(allow_cpu=args.allow_cpu) if args.old_protocol_replay else {"status": "skipped", "old_protocol_replay_pass": False}
        decision = exporter_alignment_decision.run()
        reporting.run_alignment_resolution_report(dtype, prep, diagnosis, component, replay, decision)
        print("Week2C exporter alignment resolution completed.")
        return 0

    if args.continue_if_alignment_resolved:
        audit = resource_audit.run()
        gate = manual_gate.run()
        dataset_audit = fresh_dataset_audit.run()
        split = read_json(ROOT / "results/fresh_split_manifest.json", {})
        decision = read_json(ROOT / "results/exporter_alignment_decision.json", {})
        if decision.get("full_validation_allowed") is not True:
            reporting.run_alignment_resolution_report()
            print("Week2C continue blocked: exporter alignment decision does not allow full validation.")
            return 1
        embedding = embedding_exporter.run_after_alignment_resolution(config, allow_cpu=args.allow_cpu, force_rebuild=args.force_rebuild)
        resumed = resume_fresh_validation.run(
            manual_gate=gate,
            resource_audit=audit,
            dataset_audit=dataset_audit,
            split=split,
            embedding=embedding,
            bootstrap_n=args.bootstrap_n,
            max_pairs=args.max_pairs or None,
        )
        reporting.run_alignment_resolution_report(resumed=resumed)
        print("Week2C alignment resolved; fresh validation resumed.")
        return 0

    if args.exporter_bridge:
        audit = resource_audit.run()
        gate = manual_gate.run()
        dataset_audit = fresh_dataset_audit.run()
        resolver = model_resource_resolver.run()
        frozen_dataset = frozen_image_dataset.run()
        reference = exporter_reference_check.run(
            resolver,
            frozen_dataset,
            allow_cpu=args.allow_cpu,
            allow_lower_confidence_export=args.allow_lower_confidence_export,
        )
        if args.reference_check_only:
            reporting.run_exporter_bridge_report(resolver, frozen_dataset, reference)
            print("Week2B exporter reference check completed.")
            return 0
        if not args.resume_after_export:
            reporting.run_exporter_bridge_report(resolver, frozen_dataset, reference)
            print("Week2B exporter bridge requires --reference-check-only or --resume-after-export.")
            return 0
        split = read_json(ROOT / "results/fresh_split_manifest.json", {})
        try:
            embedding = embedding_exporter.run_bridge(config, allow_cpu=args.allow_cpu, force_rebuild=args.force_rebuild)
        except Exception as exc:
            reporting.run_exporter_bridge_report(resolver, frozen_dataset, reference, read_json(ROOT / "results/fresh_embedding_export_summary.json", {}))
            print(f"Week2B export blocked: {exc}")
            return 1
        resumed = resume_fresh_validation.run(
            manual_gate=gate,
            resource_audit=audit,
            dataset_audit=dataset_audit,
            split=split,
            embedding=embedding,
            bootstrap_n=args.bootstrap_n,
            max_pairs=args.max_pairs or None,
        )
        reporting.run_exporter_bridge_report(resolver, frozen_dataset, reference, embedding, resumed)
        print("Week2B export and resumed fresh validation completed.")
        return 0

    audit = resource_audit.run()
    gate = manual_gate.run()
    dataset = fresh_dataset_audit.run()

    if args.audit_only or not gate.get("manual_gate_pass") or audit.get("blocking_issue") or not dataset.get("fresh_dataset_audit_pass"):
        reason_parts = []
        if args.audit_only:
            reason_parts.append("audit-only requested")
        if not gate.get("manual_gate_pass"):
            reason_parts.append("manual gate did not pass")
        if audit.get("blocking_issue"):
            reason_parts.append("required resource missing")
        if not dataset.get("fresh_dataset_audit_pass"):
            reason_parts.append("fresh dataset audit failed")
        reason = "; ".join(reason_parts) or "blocked before full validation"
        _write_skipped_split(reason)
        write_skipped_full_outputs(reason)
        reporting.run(gate, audit, dataset)
        print(f"Week2 audit completed; full validation skipped: {reason}")
        return 0

    if not args.run:
        reason = "full validation requires --run"
        _write_skipped_split(reason)
        write_skipped_full_outputs(reason)
        reporting.run(gate, audit, dataset)
        print(reason)
        return 0

    split = fresh_split_builder.run()
    try:
        embedding = embedding_exporter.run(config, allow_cpu=args.allow_cpu, force_rebuild=args.force_rebuild)
    except Exception as exc:
        reason = f"embedding export failed: {exc}"
        write_skipped_full_outputs(reason)
        reporting.run(gate, audit, dataset, split=split, embedding=read_json(ROOT / "results/embedding_export_report.json", {}))
        print(reason)
        return 1
    pairs = pair_table_builder.run(max_pairs=args.max_pairs or None)
    h1 = baseline_h1_eval.run()
    g2 = g2_oracle_eval.run()
    kost_v1 = kost_v1_h2_eval.run()
    final = kost_kg_final_eval.run()
    _write_eval_summary([h1, g2, kost_v1, final])
    security = security_fresh_eval.run(final, kost_v1)
    bootstrap = bootstrap_fresh_eval.run(final, bootstrap_n=args.bootstrap_n)
    subgroup = subgroup_fresh_eval.run()
    decision = fresh_decision.run(h1, final, security)
    reporting.run(gate, audit, dataset, split, embedding, pairs, security, bootstrap, subgroup, decision)
    print("Week2 full fresh validation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
