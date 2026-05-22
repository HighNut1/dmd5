#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/cui/bio}"
OUT="$ROOT/newtry/KOST-CTM-FinalCandidate-v1/reproduction_run"
mkdir -p "$OUT"

python - "$ROOT" "$OUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = Path(sys.argv[2])
phase2d = root / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results"
final_eval = json.loads((phase2d / "final_confirm_eval.json").read_text())
security = json.loads((phase2d / "security_confirm_summary.json").read_text())
bootstrap = json.loads((phase2d / "bootstrap_stability.json").read_text())
payload = {
    "source": "Phase2D frozen artifacts, read-only replay",
    "final_reference_eer": final_eval["final_reference_eer"],
    "allpairs_eer": final_eval["allpairs_eer"],
    "final_far": final_eval["final_far"],
    "final_frr": final_eval["final_frr"],
    "balanced_error": final_eval["final_balanced_error"],
    "threshold_transfer_pass": final_eval["threshold_transfer_pass"],
    "unknown_pass": security["unknown_pass"],
    "stolen_sub7": security["stolen_sub7"],
    "revocation_pass": security["revocation_pass"],
    "leakage_improved": security["leakage_improved"],
    "bootstrap_stability_pass": bootstrap["bootstrap_stability_pass"],
}
(out / "replayed_metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

echo "Metric replay written to $OUT/replayed_metrics.json"
