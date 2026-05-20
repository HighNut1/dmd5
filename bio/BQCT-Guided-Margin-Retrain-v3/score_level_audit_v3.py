from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from load_margin_v3_resources import RESULTS_DIR, SCORE_RECORDS_DIR, parse_float, read_json, write_csv


AUDIT_FIELDS = [
    "object_id",
    "source",
    "group_name",
    "seed",
    "checkpoint_tag",
    "score_record_available",
    "frozen_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "genuine_mean",
    "impostor_mean",
    "genuine_p95",
    "impostor_p5",
    "overlap_proxy",
    "revocation",
    "bit_flip",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() == "true"


def _score_key(row: dict[str, Any]) -> tuple[Any, ...]:
    role = str(row.get("bqct_role", "not_candidate"))
    priority = {
        "stable_deploy_margin_candidate": 0,
        "deploy_margin_candidate": 1,
        "deploy_tie_candidate": 2,
        "safe_margin_quality_improvement": 3,
        "ctm_favorable_but_gate_failed": 4,
    }.get(role, 9)
    return (
        priority,
        -int(_bool(row.get("deploy_feasible"))),
        parse_float(row.get("full1024_gate_eer", math.inf)),
        parse_float(row.get("allpairs_eer", math.inf)),
        parse_float(row.get("overlap_proxy", math.inf)),
        parse_float(row.get("frozen_ctm_stolen_key_eer", math.inf)),
    )


def _record_path(group_name: str, checkpoint_tag: str) -> Path:
    return SCORE_RECORDS_DIR / f"{group_name}_{checkpoint_tag}_score_record.json"


def _audit_row(object_id: str, source: str, row: dict[str, Any]) -> dict[str, Any]:
    group_name = str(row.get("group_name", ""))
    checkpoint_tag = str(row.get("checkpoint_tag", ""))
    score_path = _record_path(group_name, checkpoint_tag)
    score_available = score_path.exists()
    score_payload = read_json(score_path) if score_available else {}
    allpairs = score_payload.get("allpairs", {}) if isinstance(score_payload, dict) else {}
    return {
        "object_id": object_id,
        "source": source,
        "group_name": group_name,
        "seed": row.get("seed", ""),
        "checkpoint_tag": checkpoint_tag,
        "score_record_available": bool(score_available),
        "frozen_ctm_stolen_key_eer": row.get("frozen_ctm_stolen_key_eer", ""),
        "unknown_key_eer": row.get("unknown_key_eer", ""),
        "fixed_unknown_far": row.get("fixed_unknown_far", ""),
        "genuine_mean": row.get("genuine_mean", allpairs.get("genuine_mean", "")),
        "impostor_mean": row.get("impostor_mean", allpairs.get("impostor_mean", "")),
        "genuine_p95": row.get("genuine_p95", allpairs.get("genuine_p95", "")),
        "impostor_p5": row.get("impostor_p5", allpairs.get("impostor_p5", "")),
        "overlap_proxy": row.get("overlap_proxy", ""),
        "revocation": row.get("revocation", ""),
        "bit_flip": row.get("bit_flip_vs_R0", row.get("bit_flip", "")),
    }


def build_score_level_audit(*, results_dir: str | Path = RESULTS_DIR) -> dict[str, Any]:
    root = Path(results_dir)
    bqct_rows = _read_csv(root / "v3_bqct_checkpoint_eval.csv")
    summary_rows = _read_csv(root / "v3_margin_retrain_summary.csv")
    best_payload = read_json(root / "v3_best_candidate.json") if (root / "v3_best_candidate.json").exists() else {}
    v2_rows = _read_csv(Path("/root/autodl-tmp/cui/bio/BQCT-Guided-Margin-Retrain-v2/results/v2_margin_retrain_summary.csv"))
    by_key = {(row.get("group_name"), row.get("checkpoint_tag")): row for row in bqct_rows}

    audit_rows: list[dict[str, Any]] = []
    r0 = next((row for row in bqct_rows if row.get("group_name") == "R0_eval"), None)
    if r0:
        audit_rows.append(_audit_row("R0_main_CTM", "v3_r0", r0))

    v2_ref = next((row for row in v2_rows if row.get("group_name") == "V2_B_m5_ultralow_lr" and row.get("checkpoint_tag") == "batch8"), None)
    if v2_ref:
        audit_rows.append(_audit_row("V2_B_reference_candidate", "v2_readonly_summary", v2_ref))

    best_key = (best_payload.get("group_name"), best_payload.get("checkpoint_tag"))
    if best_key in by_key:
        audit_rows.append(_audit_row("V3_best_candidate", "v3_score_record", by_key[best_key]))

    replication_rows = [row for row in summary_rows if str(row.get("group_name", "")).startswith("V3_R_exact_replication")]
    for seed in sorted({str(row.get("seed")) for row in replication_rows if row.get("seed")}):
        seed_rows = [row for row in replication_rows if str(row.get("seed")) == seed]
        if not seed_rows:
            continue
        best_seed_summary = sorted(seed_rows, key=_score_key)[0]
        key = (best_seed_summary.get("group_name"), best_seed_summary.get("checkpoint_tag"))
        if key in by_key:
            audit_rows.append(_audit_row(f"V3_best_seed_{seed}", "v3_seed_best", by_key[key]))

    write_csv(root / "v3_score_level_audit.csv", audit_rows, fieldnames=AUDIT_FIELDS)
    return {
        "available": bool(any(_bool(row.get("score_record_available")) for row in audit_rows)),
        "num_rows": int(len(audit_rows)),
        "rows": audit_rows,
    }


def main() -> None:
    build_score_level_audit()


if __name__ == "__main__":
    main()
