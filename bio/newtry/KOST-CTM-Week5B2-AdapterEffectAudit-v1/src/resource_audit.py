"""Resource audit for Week5B2."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, WEEK2, WEEK5B, file_record, write_json


def run(config: dict[str, Any]) -> dict[str, Any]:
    groups = config["groups"]
    paths = [
        (WEEK5B / "results/db1_diagnostic_eval_summary.csv", "Week5B DB1 diagnostic eval", True),
        (WEEK5B / "results/smoke_train_summary.csv", "Week5B smoke train summary", True),
        (WEEK5B / "results/week5b_result_analysis.json", "Week5B result analysis", True),
        (WEEK5B / "results/week5c_decision.json", "Week5B Week5C decision", True),
        (WEEK5B / "results/pre_registered_week5b_training_groups.json", "Week5B training registry", True),
        (WEEK5B / "configs/week5b_backbone_dg_smoke_config.json", "Week5B config", True),
        (WEEK5B / "results/model_init_resolver_report.json", "Week5B init resolver", True),
        (WEEK5B / "results/data_source_manifest.json", "Week5B data source manifest", True),
        (WEEK5B / "results/embedding_export_summary.csv", "Week5B embedding export summary", True),
        (WEEK2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs", True),
        (WEEK2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs", True),
        (WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 final pairs", True),
        (WEEK2 / "results/fresh_split_manifest.json", "DB1 split metadata", True),
    ]
    for g in groups:
        paths.append((WEEK5B / "embeddings" / f"{g}_db1_embeddings.npz", f"{g} embeddings", True))
        paths.append((WEEK5B / "results" / g / "kost_threshold.json", f"{g} threshold", True))
        for split in ["calibration", "validation", "final_test"]:
            paths.append((WEEK5B / "results" / g / f"kost_scores_{split}.csv", f"{g} {split} scores", True))
    for g in config["trained_groups"]:
        paths.append((WEEK5B / "checkpoints" / g / "adapter.pth", f"{g} adapter checkpoint", True))
        paths.append((WEEK5B / "logs" / f"{g}_loss.csv", f"{g} loss log", True))
    resources = [file_record(p, role, required) for p, role, required in paths]
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    payload = {
        "resources": resources,
        "missing_required": missing_required,
        "blocking_issues": missing_required,
        "read_only": True,
        "DB2_accessed": False,
        "DB2_evaluated": False,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
