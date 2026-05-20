from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["exists"] = True
            data["path"] = str(path)
            return data
        return {"exists": True, "path": str(path), "payload_type": type(data).__name__}
    except (OSError, json.JSONDecodeError) as exc:
        return {"exists": True, "path": str(path), "error": str(exc)}


def _read_csv_rows(path: Path, limit: int = 200) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(dict(row))
            if len(rows) >= limit:
                break
        return rows


def run_protocol_audit(bio_root: Path, results_dir: Path) -> dict[str, Any]:
    ctm_root = bio_root / "CTM-Net-v1"
    decision = _read_json(ctm_root / "results" / "ctm_net_v1_decision_report.json")
    best = _read_json(ctm_root / "results" / "best_ctm_net_v1_candidate.json")
    r0_eval = _read_json(ctm_root / "results" / "r0_replay_eval.json")
    r0_meta = _read_json(ctm_root / "cache" / "r0_replay" / "meta.json")
    trace_rows = _read_csv_rows(ctm_root / "results" / "checkpoint_trace_eval.csv")
    summary_rows = _read_csv_rows(ctm_root / "results" / "experiment_summary.csv")

    baseline_eer = None
    r0_eer = None
    try:
        baseline_eer = float(best.get("source_baseline_eer"))
    except (TypeError, ValueError):
        pass
    try:
        r0_eer = float(r0_eval.get("stolen_key_eer", r0_eval.get("EER")))
    except (TypeError, ValueError):
        pass

    payload = {
        "ctm_root": str(ctm_root),
        "decision_report": decision,
        "best_candidate": best,
        "r0_replay_eval": r0_eval,
        "r0_replay_meta": r0_meta,
        "checkpoint_trace_eval_rows": trace_rows,
        "experiment_summary_rows": summary_rows,
        "source_baseline_eer": baseline_eer,
        "r0_replay_eer": r0_eer,
        "final_d4_protocol_note": (
            "Final evaluation should keep the current FVC2004/Final-D4 train-test protocol fixed; "
            "external data may be used for pretraining but not to redefine the held-out test."
        ),
    }
    (results_dir / "protocol_r0_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return payload

