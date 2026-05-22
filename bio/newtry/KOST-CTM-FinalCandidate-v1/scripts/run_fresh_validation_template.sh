#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/cui/bio}"
CONFIG="${1:-$ROOT/newtry/KOST-CTM-FinalCandidate-v1/configs/fresh_validation_harness_template.json}"

echo "Fresh validation harness template:"
echo "$CONFIG"
echo "This is a pre-registration scaffold. Fill in fresh split/data paths before viewing results."
echo "Run the frozen H2_KG_shuffle_q8 / z_norm / T11 protocol only; do not search candidates or thresholds."
