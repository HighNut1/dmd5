#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/cui/bio}"
OUT="$ROOT/newtry/KOST-CTM-FinalCandidate-v1/reproduction_run"
mkdir -p "$OUT"

python "$ROOT/newtry/KOST-CTM-FinalCandidate-v1/run_final_candidate_package.py" \
  --config "$ROOT/newtry/KOST-CTM-FinalCandidate-v1/configs/final_candidate_package.json" \
  --run \
  --allow-missing-optional \
  --write-paper-assets

cp "$ROOT/newtry/KOST-CTM-FinalCandidate-v1/results/final_candidate_metrics.json" "$OUT/final_candidate_metrics.json"
cp "$ROOT/newtry/KOST-CTM-FinalCandidate-v1/results/final_decision.json" "$OUT/final_decision.json"
echo "Reproduction artifacts written to $OUT"
