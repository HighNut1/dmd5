from __future__ import annotations

from typing import Any

from . import RESULTS_DIR, write_json


def run_security_failure_attribution(
    *,
    reproduce: dict[str, Any],
    unknown: dict[str, Any],
    threshold: dict[str, Any],
    leakage: dict[str, Any],
    revocation: dict[str, Any],
) -> dict[str, Any]:
    unknown_reasons = {row["candidate"]: row["failure_reason"] for row in unknown["rows"]}
    payload = {
        "why_sub7_works": "Full-rank orthogonal transforms preserve the G2 sufficient-statistic dot products; q8/q6 quantization keeps rank geometry close enough, and H2/H3/B2 remain reference sub-7.",
        "why_unknown_key_fails": "The matcher still compares numeric transformed score vectors under wrong-key conditions. Orthogonal isometry and the active denominator leave too much compatible score structure, so wrong-key genuine scores do not collapse to pure impostor behavior.",
        "why_revocation_passes": "Changing version/key rotates templates enough that direct cross-version template linkage is weak and revocation scores exceed the H1 guardrail.",
        "why_leakage_severe": "Stored full-rank transformed vectors preserve nearest-neighbor biometric geometry; NN identification from stored template alone remains 1.0.",
        "conceptual_or_bug": "conceptual_not_implementation_bug",
        "unknown_key_failure_reasons_by_candidate": unknown_reasons,
        "recommended_phase2b_mitigation_ranked": [
            {"rank": 1, "mitigation": "A_key_gated_matcher", "reason": "wrong key should not be able to compute a compatible dot product; use keyed challenge/probe-side transient transform so enrollment template alone is insufficient"},
            {"rank": 2, "mitigation": "B_non_invertible_block_dropout", "reason": "drop key-specific block subsets to reduce leakage and wrong-key similarity; risk EER increase"},
            {"rank": 3, "mitigation": "E_cohort_normalized_threshold_protocol", "reason": "addresses threshold transfer separately after key gating"},
            {"rank": 4, "mitigation": "D_secure_sketch_wrapper", "reason": "may protect vectors but integration with score matcher is complex"},
            {"rank": 5, "mitigation": "C_dual_template_split", "reason": "could reduce leakage but adds threshold complexity"},
        ],
        "primary_next": "A_key_gated_matcher",
        "secondary_next": "B_non_invertible_block_dropout_then_E_threshold_protocol",
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "security_failure_attribution.json", payload)
    return payload

