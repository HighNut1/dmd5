"""Freeze the future fresh-validation evaluation matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, markdown_table, now_iso, write_json, write_text


def _exists(rel: str) -> bool:
    return (BIO_ROOT / rel).exists()


def run() -> dict[str, Any]:
    required = [
        {
            "method": "H1_FinalD4_baseline",
            "purpose": "Existing protected baseline comparison.",
            "protected_or_oracle": "protected",
            "expected_source_artifact": "CTM-chaotic/Final-D4-Freeze/final_d4_results.json",
            "metrics_to_compute": "EER, FAR/FRR, balanced, threshold transfer where applicable",
            "required_for_primary_claim": True,
            "optional": False,
        },
        {
            "method": "G2_score_oracle",
            "purpose": "Upper/reference score-oracle geometry anchor.",
            "protected_or_oracle": "oracle",
            "expected_source_artifact": "newtry/OFGG2ProtectedMatcher-SystemB-v1/results/g2_score_replay_report.json",
            "metrics_to_compute": "reference EER, allpairs",
            "required_for_primary_claim": True,
            "optional": False,
        },
        {
            "method": "KOST_v1_H2_hadamard_q8",
            "purpose": "Orthogonal score-preserving predecessor without final key-gated/zNorm/T11 package.",
            "protected_or_oracle": "protected",
            "expected_source_artifact": "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/H2_hadamard_q8_m768",
            "metrics_to_compute": "EER, security diagnostics, threshold transfer",
            "required_for_primary_claim": True,
            "optional": False,
        },
        {
            "method": "KOST_KG_H2_zNorm_T11_final",
            "purpose": "Frozen final candidate.",
            "protected_or_oracle": "protected",
            "expected_source_artifact": "newtry/KOST-CTM-FinalCandidate-v1/results/final_candidate_metrics.json",
            "metrics_to_compute": "all frozen primary metrics and security diagnostics",
            "required_for_primary_claim": True,
            "optional": False,
        },
    ]
    optional_specs = [
        ("QCTF_SystemB_best", "newtry/OFGG2ProtectedMatcher-SystemB-v1/results/systemb_eval_summary.json", "QCTF protected quantization baseline."),
        ("KSP_CTM_best", "newtry/KeyedScoreProjection-CTM-v1/results/ksp_eval_summary.json", "KSP CountSketch baseline."),
        ("BioHashing_like_random_orthogonal_sign", "", "Optional future implemented comparator; not currently required."),
        ("RandomProjection_q8", "", "Optional future simple random projection comparator; not currently required."),
        ("RandomPermutation_CTM", "", "Optional future permutation-only comparator; not currently required."),
    ]
    optional = []
    for method, artifact, purpose in optional_specs:
        optional.append(
            {
                "method": method,
                "purpose": purpose,
                "protected_or_oracle": "protected",
                "expected_source_artifact": artifact or "not implemented in current freeze",
                "artifact_available": bool(artifact and _exists(artifact)),
                "metrics_to_compute": "same core metrics if implementation/resources exist",
                "required_for_primary_claim": False,
                "optional": True,
            }
        )
    rows = required + optional
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "fresh_eval_matrix_frozen": True,
        "required_rows": required,
        "optional_rows": optional,
        "all_rows": rows,
    }
    write_json(ROOT / "results/fresh_eval_matrix_lock.json", payload)
    md = f"""# Fresh Evaluation Matrix

This matrix freezes rows for future fresh validation. It does not run any evaluation.

## Required Rows

{markdown_table(["Method", "Purpose", "Source", "Metrics"], [(r["method"], r["purpose"], r["expected_source_artifact"], r["metrics_to_compute"]) for r in required])}

## Optional Rows

{markdown_table(["Method", "Available", "Purpose", "Source"], [(r["method"], r["artifact_available"], r["purpose"], r["expected_source_artifact"]) for r in optional])}
"""
    write_text(ROOT / "reports/fresh_eval_matrix.md", md)
    return payload
