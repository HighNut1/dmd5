"""Feasibility audit for connecting local descriptors to KOST-KG protection."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_json, write_text


def run(config: dict[str, Any]) -> dict[str, Any]:
    options = [
        {
            "option": "A_per_minutia_descriptor_hashing_key_gated_storage",
            "KOST-compatible": "partial",
            "storage_cost": "high",
            "storage_multiplier": "16x-64x tokens before pruning",
            "leakage_risk": "medium_high",
            "unknown_key_mechanism": "keyed descriptor projection plus token salt",
            "revocation_mechanism": "rotate per-token projection keys and salts",
            "expected_security_challenges": "token linkage, minutia position leakage, helper-data accounting",
            "complexity": "high",
            "recommendation": "do_not_start_here",
        },
        {
            "option": "B_bag_of_local_descriptor_vector_to_KOST_transform",
            "KOST-compatible": "yes",
            "storage_cost": "medium",
            "storage_multiplier": "1x-4x depending on bag dimension",
            "leakage_risk": "medium",
            "unknown_key_mechanism": "same KOST orthogonal/key-gated transform on pooled vector",
            "revocation_mechanism": "rotate KOST key and pooling salt",
            "expected_security_challenges": "bag vector may retain ridge statistics and domain bias",
            "complexity": "medium",
            "recommendation": "best Week6B prototype if signal exists",
        },
        {
            "option": "C_graph_histogram_vector_to_KOST_KG",
            "KOST-compatible": "yes",
            "storage_cost": "low",
            "storage_multiplier": "1x",
            "leakage_risk": "medium_low",
            "unknown_key_mechanism": "KOST-KG on graph histogram",
            "revocation_mechanism": "rotate graph bin salt and KOST key",
            "expected_security_challenges": "coarse geometry may be weak and partially invertible statistically",
            "complexity": "low_medium",
            "recommendation": "safe companion branch",
        },
        {
            "option": "D_token_level_KOST_KG_with_quorum",
            "KOST-compatible": "yes_but_complex",
            "storage_cost": "high",
            "storage_multiplier": "number_of_tokens plus quorum metadata",
            "leakage_risk": "medium_high",
            "unknown_key_mechanism": "independent token keys with quorum acceptance",
            "revocation_mechanism": "rotate token keys and quorum salt",
            "expected_security_challenges": "cross-impression token alignment and leakage from matched token counts",
            "complexity": "very_high",
            "recommendation": "defer_until_local_signal_is_strong",
        },
        {
            "option": "E_secure_sketch_or_fuzzy_extractor_wrapper",
            "KOST-compatible": "external_wrapper",
            "storage_cost": "medium_high",
            "storage_multiplier": "depends on helper data and error correction",
            "leakage_risk": "unknown_until_formalized",
            "unknown_key_mechanism": "extract key from stable local code then KOST protect",
            "revocation_mechanism": "new sketch salt and KOST key",
            "expected_security_challenges": "helper-data leakage proof and instability under DB1 domain shift",
            "complexity": "very_high",
            "recommendation": "paper-discussion only for now",
        },
    ]
    payload = {
        "options": options,
        "protection_feasibility_not_impossible": True,
        "recommended_if_signal": "B_bag_of_local_descriptor_vector_to_KOST_transform plus C_graph_histogram_vector_to_KOST_KG",
        "deploy_ready_claim": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/protection_feasibility_audit.json", payload)

    rows = [
        [
            o["option"],
            o["KOST-compatible"],
            o["storage_cost"],
            o["leakage_risk"],
            o["complexity"],
            o["recommendation"],
        ]
        for o in options
    ]
    report = "# Protection Feasibility Audit\n\n"
    report += markdown_table(["option", "KOST-compatible", "storage cost", "leakage risk", "complexity", "recommendation"], rows)
    report += "\n\nNo deploy-ready security claim is made in Week6A.\n"
    write_text(ROOT / "reports/protection_feasibility_audit.md", report)
    return payload

