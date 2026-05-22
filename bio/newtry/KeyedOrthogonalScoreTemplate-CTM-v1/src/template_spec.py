from __future__ import annotations

from typing import Any

from . import ALPHA_SOFT, ALPHA_TERNARY, RESULTS_DIR, SELECTED_G, TAU_TERNARY, write_json


def kost_candidates() -> list[dict[str, Any]]:
    base = {
        "selected_dims": "Final-D4/G768",
        "alpha_soft": ALPHA_SOFT,
        "alpha_ternary": ALPHA_TERNARY,
        "tau": TAU_TERNARY,
        "quant_scale_source": "calibration_validation_only",
        "final_test_used_for_selection": False,
    }
    rows = [
        {"candidate": "O0_G2_oracle_reference", "transform": "oracle", "M": 0, "q_bits": None, "block_size": None, "protected_oracle": "oracle", "leakage_preflag": "oracle_only_not_protected"},
        {"candidate": "I0_identity_float_components", "transform": "identity", "M": SELECTED_G, "q_bits": None, "block_size": None, "protected_oracle": "diagnostic_float", "leakage_preflag": "float_components_not_protected"},
        {"candidate": "I1_identity_q8_components", "transform": "identity", "M": SELECTED_G, "q_bits": 8, "block_size": None, "protected_oracle": "diagnostic_quant", "leakage_preflag": "direct_components_not_protected"},
        {"candidate": "R1_signedperm_float_m768", "transform": "signed_permutation", "M": SELECTED_G, "q_bits": None, "block_size": None, "protected_oracle": "diagnostic_float", "leakage_preflag": "signedperm_float_warning"},
        {"candidate": "R2_signedperm_q8_m768", "transform": "signed_permutation", "M": SELECTED_G, "q_bits": 8, "block_size": None, "protected_oracle": "protected_q", "leakage_preflag": "signedperm_q8_warning"},
        {"candidate": "H1_hadamard_float_m768", "transform": "hadamard_orthogonal", "M": SELECTED_G, "q_bits": None, "block_size": None, "protected_oracle": "diagnostic_float", "leakage_preflag": "hadamard_float_warning"},
        {"candidate": "H2_hadamard_q8_m768", "transform": "hadamard_orthogonal", "M": SELECTED_G, "q_bits": 8, "block_size": None, "protected_oracle": "protected_q", "leakage_preflag": "hadamard_q8_warning"},
        {"candidate": "H3_hadamard_q6_m768", "transform": "hadamard_orthogonal", "M": SELECTED_G, "q_bits": 6, "block_size": None, "protected_oracle": "protected_q", "leakage_preflag": "hadamard_q6_warning"},
        {"candidate": "B1_block32_orthogonal_q8_m768", "transform": "block_orthogonal", "M": SELECTED_G, "q_bits": 8, "block_size": 32, "protected_oracle": "protected_q", "leakage_preflag": "block32_q8_warning"},
        {"candidate": "B2_block32_orthogonal_q6_m768", "transform": "block_orthogonal", "M": SELECTED_G, "q_bits": 6, "block_size": 32, "protected_oracle": "protected_q", "leakage_preflag": "block32_q6_warning"},
        {"candidate": "B3_block64_orthogonal_q8_m768", "transform": "block_orthogonal", "M": SELECTED_G, "q_bits": 8, "block_size": 64, "protected_oracle": "protected_q", "leakage_preflag": "block64_q8_warning"},
        {"candidate": "C1_hadamard_q8_m640", "transform": "compressed_hadamard", "M": 640, "q_bits": 8, "block_size": None, "protected_oracle": "compressed_diagnostic", "leakage_preflag": "compressed_q8_warning"},
        {"candidate": "C2_hadamard_q8_m512", "transform": "compressed_hadamard", "M": 512, "q_bits": 8, "block_size": None, "protected_oracle": "compressed_diagnostic", "leakage_preflag": "compressed_q8_warning"},
    ]
    return [{**base, **row} for row in rows]


def candidate_by_name(name: str) -> dict[str, Any]:
    for row in kost_candidates():
        if row["candidate"] == name:
            return row
    raise KeyError(name)


def storage_bits(candidate: dict[str, Any]) -> int:
    if candidate["candidate"] == "O0_G2_oracle_reference":
        return 0
    m = int(candidate["M"])
    q = candidate.get("q_bits")
    if q is None:
        return 3 * m * 32
    return 3 * m * int(q)


def write_template_spec() -> dict[str, Any]:
    variants = []
    for row in kost_candidates():
        variants.append({**row, "storage_bits": storage_bits(row), "raw_z_stored": False, "per_dim_confidence_stored": False})
    payload = {
        "scheme": "KOST-CTM v1",
        "exploratory_notice": "KOST-CTM v1 is exploratory because previous final-reference results have already been observed. Any formal deploy claim requires a later frozen single-candidate confirmatory protocol or fresh held-out data.",
        "math": {
            "u": "tanh(10*z)",
            "t": "sign(z)*I(abs(z)>=0.02)",
            "a": "I(abs(z)>=0.02)",
            "full_rank_transform": "x' = R x, R orthogonal; dot products preserved for correct key/version",
            "score": "0.05*((1-<u'e,u'p>/G)/2) + 0.95*((1-<t'e,t'p>/max(<a'e,a'p>,eps))/2)",
        },
        "variants": variants,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "template_spec.json", payload)
    return payload

