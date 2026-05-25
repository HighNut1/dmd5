"""Final Week2C decision gate."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json
from .frozen_image_dataset import EXPECTED_SPLIT_HASH


def run() -> dict[str, Any]:
    ref = read_json(ROOT / "results/exporter_reference_check.json", {})
    dtype = read_json(ROOT / "results/reference_dtype_precision_audit.json", {})
    prep = read_json(ROOT / "results/preprocess_trace_audit.json", {})
    replay = read_json(ROOT / "results/old_protocol_replay_gate.json", {})
    gate = read_json(ROOT / "results/manual_gate_status.json", {})
    split = read_json(ROOT / "results/fresh_split_manifest.json", {})
    unresolved_preprocess = bool(prep.get("mismatched_items"))
    full_allowed = bool(
        ref.get("g2_shape_match")
        and ref.get("g2_path_order_match")
        and not unresolved_preprocess
        and replay.get("old_protocol_replay_pass") is True
        and gate.get("manual_gate_pass") is True
        and split.get("split_hash") == EXPECTED_SPLIT_HASH
    )
    lower_gate = bool((replay.get("old_protocol_replay_near_pass") is True or dtype.get("quantization_likely_explains_diff") is True) and not full_allowed)
    reasons = []
    if unresolved_preprocess:
        reasons.append("unresolved preprocessing mismatch")
    if replay.get("old_protocol_replay_pass") is not True:
        reasons.append("old protocol replay did not pass")
    if gate.get("manual_gate_pass") is not True:
        reasons.append("manual gate did not pass")
    if split.get("split_hash") != EXPECTED_SPLIT_HASH:
        reasons.append("fresh split hash mismatch")
    payload = {
        "full_validation_allowed": full_allowed,
        "component_only_allowed": False,
        "lower_confidence_manual_gate_required": lower_gate,
        "full_validation_blocked": not full_allowed,
        "reason": "; ".join(reasons) if reasons else "alignment resolved by old protocol replay",
        "g2_shape_path_order_match": bool(ref.get("g2_shape_match") and ref.get("g2_path_order_match")),
        "no_preprocessing_mismatch_unresolved": not unresolved_preprocess,
        "old_protocol_replay_pass": bool(replay.get("old_protocol_replay_pass")),
        "no_h1_substitution_for_g2": True,
        "fresh_split_unchanged": split.get("split_hash") == EXPECTED_SPLIT_HASH,
        "manual_gate_pass": bool(gate.get("manual_gate_pass")),
        "fresh_results_used_for_decision": False,
        "deploy_claim_allowed": False,
    }
    write_json(ROOT / "results/exporter_alignment_decision.json", payload)
    return payload
