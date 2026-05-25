"""Pre-register the future fresh validation protocol without running it."""

from __future__ import annotations

from typing import Any

from . import METHOD_LOCK_FIELDS, ROOT, now_iso, write_json, write_text


EVAL_METRICS = [
    "reference EER",
    "allpairs",
    "FAR/FRR at frozen threshold",
    "balanced error",
    "unknown-key",
    "stolen-key",
    "revocation",
    "leakage no-key NN",
    "bootstrap CI",
    "subgroup stability",
]


BASELINES = [
    "H1 Final-D4",
    "G2 oracle",
    "KOST v1 H2",
    "KOST-KG-H2-zNorm-T11",
    "QCTF-SystemB best if resources available",
    "KSP-CTM best if resources available",
    "BioHashing/random projection baseline if implemented later",
]


def _select_dataset(inventory: dict[str, Any]) -> dict[str, Any] | None:
    candidates = inventory.get("clearly_unused_candidates", [])
    if not candidates:
        return None
    return sorted(candidates, key=lambda r: (r.get("priority_bucket", "zz"), r.get("path", "")))[0]


def _template(protocol: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": protocol["protocol_id"],
        "status": "pre_registered_not_run",
        "dataset": protocol["dataset"],
        "frozen_method": protocol["frozen_method"],
        "split_policy": protocol["split_policy"],
        "threshold_policy": protocol["threshold_policy"],
        "evaluation_metrics": protocol["evaluation_metrics"],
        "baselines": protocol["baselines"],
        "no_tuning": protocol["no_tuning"],
        "hash_requirements": [
            "Record split hash before matching/evaluation.",
            "Record frozen config hash before matching/evaluation.",
            "Record all result hashes after evaluation without changing this protocol.",
        ],
    }


def run(inventory: dict[str, Any]) -> dict[str, Any]:
    selected = _select_dataset(inventory)
    if selected:
        protocol_id = "P0_local_unused_fresh"
        fresh_protocol_available = True
        external_data_required = False
        dataset = {
            "dataset_id": selected["dataset_id"],
            "path": selected["path"],
            "selection_rule": "First clearly unused local candidate by fixed priority, then path lexicographic order.",
            "selection_uses_performance": False,
            "manual_freshness_confirmation_required": True,
        }
    else:
        protocol_id = "P0_external_required"
        fresh_protocol_available = False
        external_data_required = True
        dataset = {
            "dataset_id": "external_data_required",
            "path": None,
            "selection_rule": "No clearly unused local dataset was established by inventory; acquire external data before evaluation.",
            "selection_uses_performance": False,
            "manual_freshness_confirmation_required": True,
        }

    protocol = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "protocol_id": protocol_id,
        "fresh_protocol_available": fresh_protocol_available,
        "external_data_required": external_data_required,
        "preregistered_before_eval": True,
        "no_matching_or_eval_run": True,
        "dataset": dataset,
        "frozen_method": {
            "method_name": METHOD_LOCK_FIELDS["method_name"],
            "candidate": METHOD_LOCK_FIELDS["final_candidate"],
            "score_variant": METHOD_LOCK_FIELDS["score_variant"],
            "threshold_protocol": METHOD_LOCK_FIELDS["threshold_protocol"],
            "target_far": METHOD_LOCK_FIELDS["target_far"],
            "threshold": METHOD_LOCK_FIELDS["threshold"],
        },
        "split_policy": {
            "allowed_splits": "train/calibration/validation/final or calibration/validation/final depending on data availability",
            "preferred_disjointness": "subject/finger-disjoint if feasible",
            "fallback_disjointness": "impression-disjoint with explicit caveat if subject/finger-disjoint is infeasible",
            "split_timing": "Split must be generated and hashed before matching/evaluation.",
            "final_policy": "Final split is never used for threshold, candidate, cohort, or config selection.",
        },
        "threshold_policy": {
            "z_norm_cohort": "calibration+validation only",
            "threshold_rule": "T11 impostor-tail threshold from calibration+validation impostors",
            "target_far": 0.010,
            "no_final_feedback": True,
            "no_threshold_adjustment_after_results": True,
        },
        "evaluation_metrics": EVAL_METRICS,
        "baselines": BASELINES,
        "no_tuning": {
            "no_new_candidates": True,
            "no_threshold_adjustment": True,
            "no_fresh_final_feedback": True,
            "all_failures_reported": True,
        },
    }
    write_json(ROOT / "results/fresh_protocol_preregistration.json", protocol)
    template = _template(protocol)
    write_json(ROOT / "protocol_templates/fresh_protocol_template.json", template)
    write_json(ROOT / "configs/fresh_protocol_template.json", template)
    md = f"""# Fresh Validation Protocol

Protocol ID: `{protocol_id}`

Status: pre-registered and not run.

Fresh protocol available: {str(fresh_protocol_available).lower()}

External data required: {str(external_data_required).lower()}

## Frozen Method

- method: KOST-KG-H2-zNorm-T11
- candidate: H2_KG_shuffle_q8
- score variant: z_norm
- threshold protocol: T11 target FAR 0.010
- threshold: -2.097459635896624

## Dataset

- dataset_id: {dataset["dataset_id"]}
- path: {dataset["path"]}
- selection rule: {dataset["selection_rule"]}
- performance-based selection: false

## Split Policy

- Use train/calibration/validation/final or calibration/validation/final depending on data availability.
- Prefer subject/finger-disjoint splits; if infeasible, use impression-disjoint splits with an explicit caveat.
- Generate and hash the split before any matching or evaluation.
- Never use the final split for threshold/config/candidate/cohort selection.

## Threshold Policy

- z_norm cohort: calibration+validation only.
- T11 threshold: calibration+validation impostor-tail target FAR 0.010.
- No post-hoc threshold adjustment after seeing fresh/final results.

## Metrics

{chr(10).join(f"- {metric}" for metric in EVAL_METRICS)}

## Baselines

{chr(10).join(f"- {baseline}" for baseline in BASELINES)}

## No Tuning

No new candidates, threshold adjustment, fresh-final feedback, or selective failure hiding is permitted. All failures must be reported.
"""
    write_text(ROOT / "reports/fresh_validation_protocol.md", md)
    return protocol
