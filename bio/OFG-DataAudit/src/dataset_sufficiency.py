from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _path_row(scan_payload: dict[str, Any], path: str) -> dict[str, Any]:
    return dict(scan_payload.get("by_path", {}).get(path, {}))


def _task_rows(
    current_train: dict[str, Any],
    current_test: dict[str, Any],
    prior_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    train_images = int(current_train.get("image_count") or 0)
    test_images = int(current_test.get("image_count") or 0)
    train_ids = int(current_train.get("unique_finger_count") or 0)
    test_ids = int(current_test.get("unique_finger_count") or 0)
    prior_ok = bool(prior_payload.get("prior_generation_feasible"))
    status = f"{train_images} train images over {train_ids} train fingers; {test_images} test images over {test_ids} test fingers"

    return [
        {
            "task": "Task A: OFG-v0 prior generation + dataloader joint-transform test",
            "enough_current_data": True,
            "reason": "This is a feasibility and plumbing task; current aligned 224x224 images and small-sample prior audit are sufficient.",
            "minimum_required_data": "A few hundred readable aligned fingerprint images plus fixed train/test splits.",
            "current_data_status": f"{status}; prior_feasible={prior_ok}",
            "recommended_next_action": "Generate priors on a small subset, implement image+prior dataset output, and verify no geometry transforms are applied independently.",
        },
        {
            "task": "Task B: OFG-v1 4-channel / dual-stream small ablation",
            "enough_current_data": True,
            "reason": "Current data is enough for a controlled small ablation, but conclusions should be diagnostic because only 560 original train images are expanded to 3360 by augmentation.",
            "minimum_required_data": "Current Final-D4 train/test protocol, at least the 70 train fingers and 30 held-out test fingers already present.",
            "current_data_status": status,
            "recommended_next_action": "Run geometry-off OFG-v1 against the unchanged Final-D4 protocol, using core or _orig-only checks before augmented training.",
        },
        {
            "task": "Task C: OFG-v2 quality-gated attention",
            "enough_current_data": False,
            "reason": "Quality-gated attention adds capacity and can overfit the small identity set; current data is suitable for smoke tests, not stable claims.",
            "minimum_required_data": "More fingers and cross-database validation, or strict cross-validation with checkpoint-specific security evaluation.",
            "current_data_status": status,
            "recommended_next_action": "Postpone as a main experiment until OFG-v1 shows stable gains; add external pretraining or CV first.",
        },
        {
            "task": "Task D: Fingerprint SSL / SupCon pretraining",
            "enough_current_data": False,
            "reason": "3360 train images are mostly generated from 560 originals, which is too small and too correlated for robust SSL/SupCon pretraining.",
            "minimum_required_data": "Thousands to tens of thousands of real fingerprint images from additional sensors/datasets, labels optional for SSL.",
            "current_data_status": status,
            "recommended_next_action": "Use FVC2000/FVC2002/FVC2006 and preferably NIST-style larger unlabeled data for pretraining, then fine-tune/evaluate on current protocol.",
        },
        {
            "task": "Task E: Final paper main-result stability validation",
            "enough_current_data": False,
            "reason": "A main claim needs repeated seeds, strict CV or external training data, and the held-out Final-D4 protocol fixed. CTM-Net-v1 did not improve over the source baseline.",
            "minimum_required_data": "Fixed FVC2004/Final-D4 test plus additional training/pretraining data or strong cross-validation evidence.",
            "current_data_status": status,
            "recommended_next_action": "Keep Final-D4 as the final test protocol; use external data only for pretraining or auxiliary validation, never to redefine the test set.",
        },
    ]


def run_sufficiency(
    bio_root: Path,
    results_dir: Path,
    scan_payload: dict[str, Any],
    protocol_payload: dict[str, Any],
    prior_payload: dict[str, Any],
    augmentation_payload: dict[str, Any],
) -> dict[str, Any]:
    processed_root = bio_root / "data" / "processed"
    current_train_path = str(processed_root / "FVC2004enhance" / "train")
    current_test_path = str(processed_root / "FVC2004core" / "test")
    current_train = _path_row(scan_payload, current_train_path)
    current_test = _path_row(scan_payload, current_test_path)
    rows = _task_rows(current_train, current_test, prior_payload)

    fields = [
        "task",
        "enough_current_data",
        "reason",
        "minimum_required_data",
        "current_data_status",
        "recommended_next_action",
    ]
    with (results_dir / "task_sufficiency_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})

    decision = {
        "current_train_path": current_train_path,
        "current_test_path": current_test_path,
        "current_train_image_count": int(current_train.get("image_count") or 0),
        "current_test_image_count": int(current_test.get("image_count") or 0),
        "unique_train_fingers": int(current_train.get("unique_finger_count") or 0),
        "unique_test_fingers": int(current_test.get("unique_finger_count") or 0),
        "prior_generation_feasible": bool(prior_payload.get("prior_generation_feasible")),
        "augmentation_geometry_risk": augmentation_payload.get("augmentation_geometry_risk", "unknown"),
        "source_baseline_eer": protocol_payload.get("source_baseline_eer"),
        "r0_replay_eer": protocol_payload.get("r0_replay_eer"),
        "tasks": rows,
        "recommend_add_external_data": True,
        "recommended_external_data_types": ["FVC2000", "FVC2002", "FVC2006", "NIST SD300/SD302", "unlabeled fingerprint corpora"],
    }
    (results_dir / "dataset_sufficiency_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return decision

