from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import stable_int, write_csv, write_json
from .manifest_builder import MASTER_FIELDS


def assign_splits(master_rows: list[dict[str, Any]]) -> None:
    for row in master_rows:
        ds = row.get("dataset_name")
        if row.get("recommended_use") == "excluded" or row.get("exclusion_reason"):
            row["split_recommendation"] = "excluded_or_unsafe"
        elif ds == "FVC2004train":
            row["split_recommendation"] = "fvc2004_current_finetune_train"
        elif ds == "FVC2004test":
            row["split_recommendation"] = "fvc2004_current_final_test"
        elif ds in {"FVC2002", "FVC2006"} and row.get("supervised_ready"):
            bucket = stable_int(row.get("global_finger_id", ""), 10)
            row["split_recommendation"] = "external_supervised_val" if bucket == 0 else "external_supervised_train"
        elif ds == "NIST14" and row.get("ssl_ready"):
            row["split_recommendation"] = "external_ssl_train"
        elif ds in {"FVC2002", "FVC2006"} and row.get("ssl_ready"):
            row["split_recommendation"] = "external_ssl_train"
        else:
            row["split_recommendation"] = "excluded_or_unsafe"


def _summary(split_name: str, rows: list[dict[str, Any]], notes: str) -> dict[str, Any]:
    return {
        "split_name": split_name,
        "dataset_names": sorted({r.get("dataset_name", "") for r in rows}),
        "image_count": len(rows),
        "unique_global_fingers": len({r.get("global_finger_id") for r in rows if r.get("global_finger_id")}),
        "supervised_ready_count": sum(1 for r in rows if r.get("supervised_ready")),
        "ssl_ready_count": sum(1 for r in rows if r.get("ssl_ready")),
        "final_eval_forbidden_count": sum(1 for r in rows if r.get("final_eval_forbidden")),
        "notes": notes,
    }


def write_splits(master_rows: list[dict[str, Any]], manifests_dir: Path, results_dir: Path, leakage_payload: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    split_dir = manifests_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    train = [r for r in master_rows if r.get("split_recommendation") == "external_supervised_train"]
    val = [r for r in master_rows if r.get("split_recommendation") == "external_supervised_val"]
    ssl = [r for r in master_rows if r.get("dataset_name") in {"FVC2002", "FVC2006", "NIST14"} and r.get("ssl_ready") and not r.get("final_eval_forbidden") and not r.get("exclusion_reason")]
    current_train = [r for r in master_rows if r.get("split_recommendation") == "fvc2004_current_finetune_train"]
    current_test = [r for r in master_rows if r.get("split_recommendation") == "fvc2004_current_final_test"]
    split_rows = {
        "external_supervised_train_split.csv": train,
        "external_supervised_val_split.csv": val,
        "external_ssl_train_split.csv": ssl,
        "fvc2004_current_finetune_train.csv": current_train,
        "fvc2004_current_final_test.csv": current_test,
    }
    for name, rows in split_rows.items():
        write_csv(split_dir / name, rows, MASTER_FIELDS)

    train_gids = {r.get("global_finger_id") for r in train if r.get("global_finger_id")}
    val_gids = {r.get("global_finger_id") for r in val if r.get("global_finger_id")}
    final_gids = {r.get("global_finger_id") for r in current_test if r.get("global_finger_id")}
    fine_gids = {r.get("global_finger_id") for r in current_train if r.get("global_finger_id")}
    fvc2004_test_paths = {r.get("original_image_path") for r in current_test}
    external_train_paths = {r.get("original_image_path") for r in train}
    external_val_paths = {r.get("original_image_path") for r in val}
    external_ssl_paths = {r.get("original_image_path") for r in ssl}
    leakage = {
        "fvc2004_test_in_external_train": bool(fvc2004_test_paths & external_train_paths),
        "fvc2004_test_in_external_ssl": bool(fvc2004_test_paths & external_ssl_paths),
        "fvc2004_test_in_external_val": bool(fvc2004_test_paths & external_val_paths),
        "duplicate_or_near_duplicate_in_external": bool(
            leakage_payload.get("new_external_exact_duplicate_with_test_found")
            or leakage_payload.get("new_external_near_duplicate_with_test_found")
        ),
        "train_val_identity_overlap": sorted(train_gids & val_gids),
        "final_test_identity_overlap_with_train": sorted(final_gids & fine_gids),
    }
    leakage["leakage_free"] = not leakage["fvc2004_test_in_external_train"] and not leakage["fvc2004_test_in_external_ssl"] and not leakage["fvc2004_test_in_external_val"] and not leakage["duplicate_or_near_duplicate_in_external"] and not leakage["train_val_identity_overlap"] and not leakage["final_test_identity_overlap_with_train"]

    summaries = [
        _summary("external_supervised_train_split", train, "FVC2002/FVC2006 split by global_finger_id hash bucket 1-9"),
        _summary("external_supervised_val_split", val, "FVC2002/FVC2006 split by global_finger_id hash bucket 0"),
        _summary("external_ssl_train_split", ssl, "All safe external SSL-ready samples, including NIST14 without labels"),
        _summary("fvc2004_current_finetune_train", current_train, "Current FVC2004 Final-D4/R0 train only"),
        _summary("fvc2004_current_final_test", current_test, "Current FVC2004 Final-D4/R0 final evaluation only"),
    ]
    write_csv(results_dir / "split_summary.csv", summaries)
    write_json(results_dir / "split_leakage_check.json", leakage)
    return split_rows, leakage

