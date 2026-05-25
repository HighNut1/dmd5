"""Frozen embedding export wrapper.

The project has historical exporters, but they are tied to the old train/test
protocol. Week2 only proceeds if a manually confirmed run is requested and a
valid frozen fresh exporter/precomputed fresh embedding source is provided.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, read_json, rel_path, sha256_file, write_json
from .frozen_image_dataset import EXPECTED_SPLIT_HASH
from . import h1_arbitrary_exporter, g2_arbitrary_exporter


def _copy_npz(src: Path, dst: Path) -> dict[str, Any]:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {"path": rel_path(dst), "source": rel_path(src), "sha256": sha256_file(dst)}


def run(config: dict[str, Any], allow_cpu: bool = False, force_rebuild: bool = False) -> dict[str, Any]:
    h1_out = ROOT / "embeddings/fvc2002_db1_h1_embeddings.npz"
    g2_out = ROOT / "embeddings/fvc2002_db1_g2_embeddings.npz"
    precomputed = config.get("precomputed_fresh_embeddings", {})
    checkpoint = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
    if precomputed.get("h1") and precomputed.get("g2"):
        h1 = _copy_npz(BIO_ROOT / precomputed["h1"], h1_out)
        g2 = _copy_npz(BIO_ROOT / precomputed["g2"], g2_out)
        payload = {
            "status": "completed_from_precomputed_fresh_npz",
            "h1_embeddings": h1,
            "g2_embeddings": g2,
            "model_checkpoint": rel_path(checkpoint),
            "checkpoint_hash": sha256_file(checkpoint),
            "allow_cpu": allow_cpu,
            "force_rebuild": force_rebuild,
            "training_run": False,
            "old_embeddings_overwritten": False,
        }
        write_json(ROOT / "results/embedding_export_report.json", payload)
        return payload
    payload = {
        "status": "failed",
        "reason": "No frozen arbitrary-dataset G2 exporter or precomputed fresh G2 NPZ is configured; full validation must fail rather than substitute H1 for G2.",
        "h1_embeddings": {"path": rel_path(h1_out), "exists": h1_out.exists()},
        "g2_embeddings": {"path": rel_path(g2_out), "exists": g2_out.exists()},
        "model_checkpoint": rel_path(checkpoint),
        "checkpoint_hash": sha256_file(checkpoint),
        "training_run": False,
        "old_embeddings_overwritten": False,
    }
    write_json(ROOT / "results/embedding_export_report.json", payload)
    raise RuntimeError(payload["reason"])


def run_bridge(config: dict[str, Any], allow_cpu: bool = True, force_rebuild: bool = False) -> dict[str, Any]:
    """Run the Week2B bridge export after manual gate and reference check.

    The G2 reference alignment check is a hard gate. H1 is never substituted
    for G2.
    """
    gate = read_json(ROOT / "results/manual_gate_status.json", {})
    split = read_json(ROOT / "results/fresh_split_manifest.json", {})
    ref = read_json(ROOT / "results/exporter_reference_check.json", {})
    h1_out = ROOT / "embeddings/fvc2002_db1_h1_embeddings.npz"
    g2_out = ROOT / "embeddings/fvc2002_db1_g2_embeddings.npz"
    split_hash_match = split.get("split_hash") == EXPECTED_SPLIT_HASH
    summary: dict[str, Any] = {
        "manual_gate_pass": bool(gate.get("manual_gate_pass")),
        "split_hash": split.get("split_hash"),
        "expected_split_hash": EXPECTED_SPLIT_HASH,
        "split_hash_match": bool(split_hash_match),
        "g2_reference_alignment_pass": bool(ref.get("g2_reference_alignment_pass")),
        "full_validation_allowed": bool(ref.get("full_validation_allowed")),
        "h1_export_ok": False,
        "g2_export_ok": False,
        "h1_npz_path": rel_path(h1_out),
        "g2_npz_path": rel_path(g2_out),
        "no_h1_substitution_for_g2": True,
        "training_run": False,
        "force_rebuild": bool(force_rebuild),
    }
    blockers = []
    if not summary["manual_gate_pass"]:
        blockers.append("manual gate did not pass")
    if not split_hash_match:
        blockers.append("split hash does not match frozen Week1/Week2 split")
    if not ref.get("g2_reference_alignment_pass"):
        blockers.append("G2 reference alignment did not pass")
    if not ref.get("full_validation_allowed"):
        blockers.append("full validation is not allowed by exporter reference check")
    if blockers:
        summary.update({"status": "blocked", "blocking_issues": blockers})
        write_json(ROOT / "results/fresh_embedding_export_summary.json", summary)
        write_json(ROOT / "results/embedding_export_report.json", summary)
        raise RuntimeError("; ".join(blockers))

    h1_report = h1_arbitrary_exporter.run(allow_cpu=allow_cpu)
    g2_report = g2_arbitrary_exporter.run(allow_cpu=allow_cpu)
    summary.update(
        {
            "status": "completed",
            "h1_export_ok": h1_report.get("status") == "completed",
            "g2_export_ok": g2_report.get("status") == "completed",
            "h1_npz_path": h1_report.get("npz_path", rel_path(h1_out)),
            "g2_npz_path": g2_report.get("npz_path", rel_path(g2_out)),
            "h1_npz_sha256": h1_report.get("npz_sha256"),
            "g2_npz_sha256": g2_report.get("npz_sha256"),
            "image_count": g2_report.get("image_count"),
            "h1_report": h1_report,
            "g2_report": g2_report,
        }
    )
    write_json(ROOT / "results/fresh_embedding_export_summary.json", summary)
    write_json(ROOT / "results/embedding_export_report.json", summary)
    return summary


def run_after_alignment_resolution(config: dict[str, Any], allow_cpu: bool = True, force_rebuild: bool = False) -> dict[str, Any]:
    decision = read_json(ROOT / "results/exporter_alignment_decision.json", {})
    if decision.get("full_validation_allowed") is not True:
        summary = {
            "status": "blocked",
            "reason": "exporter_alignment_decision.full_validation_allowed is not true",
            "decision": decision,
            "h1_export_ok": False,
            "g2_export_ok": False,
            "no_h1_substitution_for_g2": True,
            "training_run": False,
        }
        write_json(ROOT / "results/fresh_embedding_export_summary.json", summary)
        write_json(ROOT / "results/embedding_export_report.json", summary)
        raise RuntimeError(summary["reason"])
    h1_report = h1_arbitrary_exporter.run(allow_cpu=allow_cpu)
    g2_report = g2_arbitrary_exporter.run(allow_cpu=allow_cpu)
    summary = {
        "status": "completed",
        "alignment_resolution_used": True,
        "h1_export_ok": h1_report.get("status") == "completed",
        "g2_export_ok": g2_report.get("status") == "completed",
        "h1_npz_path": h1_report.get("npz_path"),
        "g2_npz_path": g2_report.get("npz_path"),
        "h1_npz_sha256": h1_report.get("npz_sha256"),
        "g2_npz_sha256": g2_report.get("npz_sha256"),
        "image_count": g2_report.get("image_count"),
        "no_h1_substitution_for_g2": True,
        "training_run": False,
        "force_rebuild": bool(force_rebuild),
    }
    write_json(ROOT / "results/fresh_embedding_export_summary.json", summary)
    write_json(ROOT / "results/embedding_export_report.json", summary)
    return summary


def run_after_week2d_decision(config: dict[str, Any], allow_cpu: bool = True, force_rebuild: bool = False) -> dict[str, Any]:
    decision = read_json(ROOT / "results/week2d_decision.json", {})
    h1_gate = read_json(ROOT / "results/h1_old_protocol_replay_gate.json", {})
    gate = read_json(ROOT / "results/manual_gate_status.json", {})
    split = read_json(ROOT / "results/fresh_split_manifest.json", {})
    split_hash_match = split.get("split_hash") == EXPECTED_SPLIT_HASH
    if decision.get("full_validation_allowed") is not True:
        summary = {
            "status": "blocked",
            "reason": "week2d_decision.full_validation_allowed is not true",
            "decision": decision,
            "manual_gate_pass": bool(gate.get("manual_gate_pass")),
            "split_hash": split.get("split_hash"),
            "expected_split_hash": EXPECTED_SPLIT_HASH,
            "split_hash_match": bool(split_hash_match),
            "h1_export_ok": False,
            "g2_export_ok": False,
            "no_h1_substitution_for_g2": True,
            "training_run": False,
        }
        write_json(ROOT / "results/fresh_embedding_export_summary.json", summary)
        write_json(ROOT / "results/embedding_export_report.json", summary)
        raise RuntimeError(summary["reason"])
    blockers = []
    if gate.get("manual_gate_pass") is not True:
        blockers.append("manual gate did not pass")
    if not split_hash_match:
        blockers.append("split hash does not match frozen Week2 split")
    if blockers:
        summary = {
            "status": "blocked",
            "reason": "; ".join(blockers),
            "decision": decision,
            "manual_gate_pass": bool(gate.get("manual_gate_pass")),
            "split_hash": split.get("split_hash"),
            "expected_split_hash": EXPECTED_SPLIT_HASH,
            "split_hash_match": bool(split_hash_match),
            "h1_export_ok": False,
            "g2_export_ok": False,
            "no_h1_substitution_for_g2": True,
            "training_run": False,
        }
        write_json(ROOT / "results/fresh_embedding_export_summary.json", summary)
        write_json(ROOT / "results/embedding_export_report.json", summary)
        raise RuntimeError(summary["reason"])
    g2_report = g2_arbitrary_exporter.run(allow_cpu=allow_cpu)
    if h1_gate.get("h1_replay_pass") is True:
        h1_report = h1_arbitrary_exporter.run(allow_cpu=allow_cpu)
    else:
        h1_report = {
            "status": "blocked_by_h1_old_protocol_replay_gate",
            "reason": "H1 replay did not pass; H1 fresh baseline row will be marked blocked",
            "npz_path": "not run",
            "training_run": False,
        }
        write_json(ROOT / "results/H1_export_report.json", h1_report)
    summary = {
        "status": "completed",
        "week2d_method_specific_gate_used": True,
        "manual_gate_pass": bool(gate.get("manual_gate_pass")),
        "split_hash": split.get("split_hash"),
        "expected_split_hash": EXPECTED_SPLIT_HASH,
        "split_hash_match": bool(split_hash_match),
        "h1_export_ok": h1_report.get("status") == "completed",
        "h1_baseline_blocked": h1_report.get("status") != "completed",
        "g2_export_ok": g2_report.get("status") == "completed",
        "h1_npz_path": h1_report.get("npz_path"),
        "g2_npz_path": g2_report.get("npz_path"),
        "g2_npz_sha256": g2_report.get("npz_sha256"),
        "image_count": g2_report.get("image_count"),
        "no_h1_substitution_for_g2": True,
        "raw_g2_oracle_exact_replay_claimed": False,
        "training_run": False,
        "force_rebuild": bool(force_rebuild),
    }
    write_json(ROOT / "results/fresh_embedding_export_summary.json", summary)
    write_json(ROOT / "results/embedding_export_report.json", summary)
    return summary
