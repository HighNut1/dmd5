from __future__ import annotations

import json

from . import CONFIGS_DIR, NOTICE, REPORTS_DIR, SCRIPTS_DIR, write_json, write_text


def run() -> dict[str, str]:
    harness_config = CONFIGS_DIR / "fresh_validation_harness_template.json"
    payload = {
        "notice": NOTICE,
        "method_name": "KOST-KG-H2-zNorm-T11",
        "candidate": "H2_KG_shuffle_q8",
        "score_variant": "z_norm",
        "threshold_protocol": "T11_znorm_imp_far_0p010",
        "target_far": 0.010,
        "fixed": {
            "transform": "H2_hadamard_q8_m768",
            "storage_wrapper": "key_gated_shuffle_sign",
            "z_norm": "median/IQR enrollment cohort",
            "cohort_source": "fresh train/calibration/validation only",
        },
        "required_inputs": {
            "train_split": "<path>",
            "calibration_split": "<path>",
            "validation_split": "<path>",
            "final_split": "<path>",
            "g2_or_h2_prebinary_embeddings": "<path>",
            "pair_tables": "<path>",
            "key_files": "<path>",
            "selected_dims": "<path>",
        },
        "prohibited": [
            "candidate search",
            "score-variant search",
            "threshold-protocol search",
            "final-set threshold tuning",
        ],
        "fresh_validation_required_for_formal_claim": True,
    }
    write_json(harness_config, payload)

    script = SCRIPTS_DIR / "run_fresh_validation_template.sh"
    write_text(script, """#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/cui/bio}"
CONFIG="${1:-$ROOT/newtry/KOST-CTM-FinalCandidate-v1/configs/fresh_validation_harness_template.json}"

echo "Fresh validation harness template:"
echo "$CONFIG"
echo "This is a pre-registration scaffold. Fill in fresh split/data paths before viewing results."
echo "Run the frozen H2_KG_shuffle_q8 / z_norm / T11 protocol only; do not search candidates or thresholds."
""")
    script.chmod(script.stat().st_mode | 0o111)

    plan = f"""# Fresh Validation Plan

{NOTICE}

Formal deployment needs fresh held-out evidence. The current final-reference set has already been observed during Phase2C/2D, so it must not be used for additional tuning.

## Required Inputs

- Fresh train/calibration/validation/final split definitions.
- G2/H2 prebinary embeddings compatible with the frozen H2 KOST transform.
- Pair tables for the fresh protocol.
- Key files and selected dimensions.

## Frozen Procedure

1. Build `H2_KG_shuffle_q8` templates.
2. Fit z-norm cohort statistics on fresh train/calibration/validation only.
3. Set T11 threshold from fresh calibration+validation impostor FAR=0.010.
4. Evaluate the untouched fresh final split once.
5. Report threshold transfer, unknown-key, stolen-key, revocation, leakage, allpairs, bootstrap, and subgroup metrics.

No candidate/protocol search is allowed in this harness.
"""
    write_text(REPORTS_DIR / "fresh_validation_plan.md", plan)
    return {"harness_config": str(harness_config), "script": str(script), "plan": str(REPORTS_DIR / "fresh_validation_plan.md")}
