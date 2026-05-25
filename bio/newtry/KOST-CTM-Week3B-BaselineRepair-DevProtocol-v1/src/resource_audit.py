"""Read-only resource audit for Week3B."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import DB1, DB2, FINAL_D4, FUSION_V2, H1_ROOT, ROOT, WEEK2, WEEK3A, count_files, file_record, write_json


def run() -> dict[str, Any]:
    groups: dict[str, list[tuple[Path, str, bool]]] = {
        "Week3A": [
            (WEEK3A / "results/fvc2002_db1_fresh_failure_lock.json", "DB1 fresh failure lock", True),
            (WEEK3A / "results/week3a_decision.json", "Week3A decision", True),
            (WEEK3A / "protocol_reservations/next_fresh_confirm_reservation.json", "next fresh reservation", True),
            (WEEK3A / "reports/h1_baseline_repair_plan.md", "H1 repair plan", True),
            (WEEK3A / "results/week3_no_tuning_guardrail.json", "Week3 guardrail", True),
        ],
        "Week2": [
            (WEEK2 / "results/h1_old_protocol_replay_gate.json", "H1 old replay gate", True),
            (WEEK2 / "results/method_specific_exporter_gate.json", "method-specific gate", True),
            (WEEK2 / "results/week2d_decision.json", "Week2D decision", True),
            (WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "DB1 G2 embeddings", True),
            (WEEK2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs", True),
            (WEEK2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs", True),
            (WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 final pairs", True),
            (WEEK2 / "pair_tables/pairs_final_allpairs.csv", "DB1 allpairs", True),
            (WEEK2 / "results/fresh_eval_summary.csv", "Week2 fresh eval summary", True),
            (WEEK2 / "results/fresh_split_manifest.json", "DB1 frozen split manifest", True),
        ],
        "H1Artifacts": [
            (H1_ROOT / "checkpoints/H1_datahub_score_soft_step6.pth", "H1 checkpoint", True),
            (H1_ROOT / "embeddings/H1_datahub_score_soft_step6/test_embeddings.npz", "H1 old test embeddings", True),
            (H1_ROOT / "embeddings/H1_datahub_score_soft_step6/train_embeddings.npz", "H1 old train embeddings", True),
            (H1_ROOT / "results/H1_datahub_score_soft_step6_100seed/eval_summary.json", "H1 current eval summary 100seed", False),
            (H1_ROOT / "results/H1_datahub_score_soft_summary_eval_rows.csv", "H1 summary eval rows", True),
            (Path("/root/autodl-tmp/cui/bio/models/backbone/resnet34/model.py"), "H1 model definition", True),
            (FUSION_V2 / "src/distill_dataset.py", "H1 preprocessing source", True),
            (FINAL_D4 / "final_d4_config.json", "Final-D4 config", True),
            (FINAL_D4 / "final_d4_manifest.json", "Final-D4 manifest", True),
            (FINAL_D4 / "final_d4_results.json", "Final-D4 results", True),
        ],
        "DB1": [
            (DB1, "FVC2002 DB1_A diagnostic dataset", True),
            (WEEK2 / "results/fresh_split_manifest.csv", "DB1 split manifest csv", True),
        ],
        "DB2": [
            (DB2, "FVC2002 DB2_A reserved confirm dataset", True),
        ],
    }
    out: dict[str, Any] = {"groups": {}, "resources": [], "read_only": True}
    for group, entries in groups.items():
        records = [file_record(path, role, required) for path, role, required in entries]
        out["groups"][group] = {
            "found": sum(1 for r in records if r["found"]),
            "total": len(records),
            "missing_required": [r["path"] for r in records if r["required"] and not r["found"]],
            "resources": records,
        }
        out["resources"].extend(records)
    out["DB1_file_count"] = count_files(DB1)
    out["DB2_file_count"] = count_files(DB2)
    missing_required = [r["path"] for r in out["resources"] if r["required"] and not r["found"]]
    out["missing_required"] = missing_required
    out["blocking_issue"] = bool(missing_required)
    out["h1_repair_blocked"] = bool(out["groups"]["H1Artifacts"]["missing_required"])
    write_json(ROOT / "results/input_resource_audit.json", out)
    return out

