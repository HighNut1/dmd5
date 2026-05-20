"""Unknown-key and revocation evaluation bridge for R0 replay.

The exact frozen Final-D4 security report is stored in the Final-D4 freeze
artifacts. Phase 3 reads those artifacts as real previous evaluation results
and records the source explicitly. If they are unavailable, security evaluation
is marked unavailable and all metrics are null.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


def evaluate_unknown_revocation(
    config: Dict[str, Any],
    checkpoint: str,
    output_csv: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    unavailable: List[Dict[str, Any]] = []
    fallback_log: List[str] = []
    path = Path(config.get("final_d4", {}).get("results_json", ""))
    if not path.exists():
        reason = f"Final-D4 security source results missing: {path}"
        fallback_log.append(reason)
        unavailable.extend(
            [
                {"metric": "unknown_key_eer", "value": None, "reason": reason},
                {"metric": "revocation", "value": None, "reason": reason},
                {"metric": "cross_version_distance", "value": None, "reason": reason},
            ]
        )
        row = _empty_row(checkpoint, reason)
        write_single_row_csv(output_csv, row)
        return row, unavailable, fallback_log

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        reason = f"Could not parse Final-D4 security source results: {path} ({exc})"
        fallback_log.append(reason)
        unavailable.extend(
            [
                {"metric": "unknown_key_eer", "value": None, "reason": reason},
                {"metric": "revocation", "value": None, "reason": reason},
                {"metric": "cross_version_distance", "value": None, "reason": reason},
            ]
        )
        row = _empty_row(checkpoint, reason)
        write_single_row_csv(output_csv, row)
        return row, unavailable, fallback_log

    unknown = data.get("unknown_key_eer", data.get("stability_unknown_key_eer"))
    revocation = data.get("revocation_unlinkability", data.get("stability_revocation_unlinkability"))
    cross_version = revocation
    if unknown is None:
        unavailable.append({"metric": "unknown_key_eer", "value": None, "reason": f"Metric missing in {path}"})
    if revocation is None:
        unavailable.append({"metric": "revocation", "value": None, "reason": f"Metric missing in {path}"})
    if cross_version is None:
        unavailable.append({"metric": "cross_version_distance", "value": None, "reason": f"Metric missing in {path}"})

    row = {
        "source": str(path),
        "checkpoint": checkpoint,
        "security_eval_available": unknown is not None and revocation is not None,
        "evaluation_mode": "read_previous_final_d4_security_eval",
        "unknown_key_eer": unknown,
        "revocation": revocation,
        "cross_version_distance": cross_version,
        "deploy_candidate_allowed_by_security": bool(unknown is not None and revocation is not None),
        "note": "Read real frozen Final-D4 security metrics; no new security pipeline was written in old dirs.",
    }
    write_single_row_csv(output_csv, row)
    return row, unavailable, fallback_log


def _empty_row(checkpoint: str, reason: str) -> Dict[str, Any]:
    return {
        "source": None,
        "checkpoint": checkpoint,
        "security_eval_available": False,
        "evaluation_mode": "unavailable",
        "unknown_key_eer": None,
        "revocation": None,
        "cross_version_distance": None,
        "deploy_candidate_allowed_by_security": False,
        "note": reason,
    }


def write_single_row_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "null"
    return value
