from __future__ import annotations

from pathlib import Path
from typing import Any

from . import RESULTS_DIR, REPORTS_DIR, write_json


ALPHA_SOFT = 0.05
ALPHA_TERNARY = 0.95
TAU = 0.02
SELECTED_DIMS = "Final-D4/G768"


def systemb_variants() -> list[dict[str, Any]]:
    return [
        {
            "variant": "V0_replay_float_oracle",
            "protected_oracle": "oracle",
            "quant_bins": 0,
            "bits_per_bin": 0,
            "mask_threshold": TAU,
            "selected_dims": SELECTED_DIMS,
            "permutation": False,
            "keyed_bins": False,
            "deploy_allowed": False,
            "leakage_flag": "oracle_only_not_protected",
        },
        {
            "variant": "V1_q8_conf_t02",
            "protected_oracle": "protected",
            "quant_bins": 8,
            "bits_per_bin": 3,
            "mask_threshold": TAU,
            "selected_dims": SELECTED_DIMS,
            "permutation": False,
            "keyed_bins": False,
            "deploy_allowed": False,
            "leakage_flag": "quantized_confidence_warning",
        },
        {
            "variant": "V2_q16_conf_t02",
            "protected_oracle": "protected",
            "quant_bins": 16,
            "bits_per_bin": 4,
            "mask_threshold": TAU,
            "selected_dims": SELECTED_DIMS,
            "permutation": False,
            "keyed_bins": False,
            "deploy_allowed": False,
            "leakage_flag": "higher_confidence_leakage_warning",
        },
        {
            "variant": "V3_q4_conf_t02",
            "protected_oracle": "protected",
            "quant_bins": 4,
            "bits_per_bin": 2,
            "mask_threshold": TAU,
            "selected_dims": SELECTED_DIMS,
            "permutation": False,
            "keyed_bins": False,
            "deploy_allowed": False,
            "leakage_flag": "lower_confidence_leakage",
        },
        {
            "variant": "V4_q8_conf_t02_perm",
            "protected_oracle": "protected",
            "quant_bins": 8,
            "bits_per_bin": 3,
            "mask_threshold": TAU,
            "selected_dims": SELECTED_DIMS,
            "permutation": True,
            "keyed_bins": False,
            "deploy_allowed": False,
            "leakage_flag": "permuted_quantized_confidence_warning",
        },
        {
            "variant": "V5_q8_conf_t02_keyed_bins",
            "protected_oracle": "protected",
            "quant_bins": 8,
            "bits_per_bin": 3,
            "mask_threshold": TAU,
            "selected_dims": SELECTED_DIMS,
            "permutation": True,
            "keyed_bins": True,
            "deploy_allowed": False,
            "leakage_flag": "keyed_bins_expected_lower_linkability",
        },
    ]


def write_template_spec() -> dict[str, Any]:
    variants = systemb_variants()
    payload = {
        "scheme": "QCTF-SystemB-v1",
        "full_name": "Quantized Confidence Ternary Fusion Protected Matcher",
        "score_formula": "0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel",
        "alpha_soft": ALPHA_SOFT,
        "alpha_ternary": ALPHA_TERNARY,
        "tau": TAU,
        "tau_note": "Existing G2 script defines g2_ternary_t02_sel with tau=0.02; this overrides the ambiguous t02=0.2 reading.",
        "template_forbidden_fields": [
            "raw image",
            "full prebinary float vector",
            "full 1024 continuous confidence",
            "final_test labels",
            "unprotected raw embedding",
        ],
        "metadata_hash_only": True,
        "variants": variants,
        "final_test_used_for_template_config": False,
    }
    write_json(RESULTS_DIR / "template_spec.json", payload)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# QCTF-SystemB-v1 Template Spec",
        "",
        "The template stores selected sign bits, ternary activity mask, and quantized confidence bins only.",
        "V0 is an oracle replay and is not a protected/deployable template.",
        "",
        "| variant | protected/oracle | quant bins | tau | selected dims | permutation | keyed bins | leakage flag |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for row in variants:
        lines.append(
            f"| {row['variant']} | {row['protected_oracle']} | {row['quant_bins']} | {row['mask_threshold']} | {row['selected_dims']} | {row['permutation']} | {row['keyed_bins']} | {row['leakage_flag']} |"
        )
    (REPORTS_DIR / "template_spec.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def variant_by_name(name: str) -> dict[str, Any]:
    for variant in systemb_variants():
        if variant["variant"] == name:
            return variant
    raise KeyError(name)
