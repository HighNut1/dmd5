from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _path_row(scan_payload: dict[str, Any], path: Path) -> dict[str, Any]:
    return dict(scan_payload.get("by_path", {}).get(str(path), {}))


def _bool_task(sufficiency: dict[str, Any], task_prefix: str) -> bool:
    for row in sufficiency.get("tasks", []):
        if str(row.get("task", "")).startswith(task_prefix):
            return bool(row.get("enough_current_data"))
    return False


def _identity_overlap(scan_payload: dict[str, Any]) -> dict[str, Any]:
    overlap = scan_payload.get("train_test_overlap", {})
    pairs = overlap.get("pairs", [])
    current = pairs[0] if pairs else {}
    return current


def write_external_recommendation(results_dir: Path) -> None:
    text = """# External Dataset Recommendation

No external dataset was downloaded by this audit.

## Recommended Roles

- FVC2000/FVC2002/FVC2006: best first additions for same-domain fingerprint pretraining and cross-database generalization checks.
- NIST SD300/SD302: useful for larger-scale fingerprint pretraining and orientation/quality learning when available under the right license/access rules.
- LivDet: useful for texture, quality, spoof/noise robustness pretraining. It should not be treated as the primary identity-verification training set.

## Recommendation

Use external-data pretraining before making large OFG-v2 or SSL claims. Keep the current FVC2004/Final-D4 test protocol as the final held-out evaluation. External data can initialize the backbone, tune prior heads, or stress-test generalization, but it must not change the identity split, selected-bit protocol, thresholding convention, or final test set used for Final-D4 comparisons.

## Fairness Rules

- Report whether external data was used for pretraining, training, validation, or only diagnostics.
- Do not mix external identities into the current Final-D4 held-out test.
- Freeze the Final-D4 protocol before model selection.
- Run checkpoint-specific unknown/revocation evaluation for any improving checkpoint.
- Keep an internal no-external-data baseline for attribution.
"""
    (results_dir / "external_dataset_recommendation.md").write_text(text, encoding="utf-8")


def build_decision(
    bio_root: Path,
    scan_payload: dict[str, Any],
    dataloader_payload: dict[str, Any],
    augmentation_payload: dict[str, Any],
    prior_payload: dict[str, Any],
    sufficiency: dict[str, Any],
) -> dict[str, Any]:
    processed_root = bio_root / "data" / "processed"
    current_train = _path_row(scan_payload, processed_root / "FVC2004enhance" / "train")
    current_test = _path_row(scan_payload, processed_root / "FVC2004core" / "test")
    overlap = _identity_overlap(scan_payload)
    integrity = scan_payload.get("image_integrity", {})
    enhance_audit = integrity.get("enhance_from_core_audit", {})
    decision = {
        "current_train_image_count": int(current_train.get("image_count") or 0),
        "current_test_image_count": int(current_test.get("image_count") or 0),
        "unique_train_fingers": int(current_train.get("unique_finger_count") or 0),
        "unique_test_fingers": int(current_test.get("unique_finger_count") or 0),
        "impressions_per_finger_summary": {
            "train": current_train.get("impressions_per_finger"),
            "test": current_test.get("impressions_per_finger"),
        },
        "train_test_identity_overlap": {
            "overlap_count": int(overlap.get("identity_overlap_count") or 0),
            "overlap_ids": overlap.get("identity_overlap", []),
        },
        "augmentation_geometry_risk": augmentation_payload.get("augmentation_geometry_risk", dataloader_payload.get("augmentation_geometry_risk")),
        "prior_generation_feasible": bool(prior_payload.get("prior_generation_feasible")),
        "current_data_enough_for_ofg_v1": _bool_task(sufficiency, "Task B"),
        "current_data_enough_for_ofg_v2": _bool_task(sufficiency, "Task C"),
        "current_data_enough_for_ssl": _bool_task(sufficiency, "Task D"),
        "current_data_enough_for_main_claim": _bool_task(sufficiency, "Task E"),
        "recommend_add_external_data": True,
        "recommended_external_data_types": [
            "FVC2000/FVC2002/FVC2006 for same-domain pretraining and generalization",
            "NIST SD300/SD302 for larger fingerprint pretraining and orientation-quality learning",
            "LivDet for texture/quality robustness only, not as the main identity-verification set",
        ],
        "recommended_first_experiment": (
            "OFG-v0 prior generation plus dataloader joint-transform test, followed by OFG-v1 "
            "4-channel or dual-stream small ablation with geometry augmentation disabled."
        ),
        "enhance_data_appears_derived_from_core_train": enhance_audit.get("enhance_data_appears_derived_from_core_train"),
        "r0_replay_alignment": integrity.get("r0_replay_alignment", {}),
    }
    return decision


def write_report(
    report_path: Path,
    bio_root: Path,
    scan_payload: dict[str, Any],
    dataloader_payload: dict[str, Any],
    augmentation_payload: dict[str, Any],
    prior_payload: dict[str, Any],
    sufficiency: dict[str, Any],
    decision: dict[str, Any],
) -> None:
    processed_root = bio_root / "data" / "processed"
    core_train = _path_row(scan_payload, processed_root / "FVC2004core" / "train")
    core_test = _path_row(scan_payload, processed_root / "FVC2004core" / "test")
    enhance_train = _path_row(scan_payload, processed_root / "FVC2004enhance" / "train")
    overlap = decision["train_test_identity_overlap"]
    integrity = scan_payload.get("image_integrity", {})
    r0 = integrity.get("r0_replay_alignment", {})
    current_pipeline = dataloader_payload.get("current_pipeline", {})

    task_lines = []
    for row in sufficiency.get("tasks", []):
        task_lines.append(
            f"- {row['task']}: enough_current_data={row['enough_current_data']}. {row['reason']}"
        )

    text = f"""# OFG Data Audit Report

## Executive Decision

Current data is enough for OFG-v0 plumbing and an OFG-v1 small ablation, but not enough for OFG-v2, SSL pretraining, or a final paper main claim without more data or stricter validation. The first OFG experiment should disable geometry augmentation and verify image+prior joint-transform behavior.

## 1. Current Data Volume

- FVC2004core/train: {core_train.get('image_count')} images, {core_train.get('unique_finger_count')} fingers, impressions per finger {core_train.get('impressions_per_finger')}.
- FVC2004core/test: {core_test.get('image_count')} images, {core_test.get('unique_finger_count')} fingers, impressions per finger {core_test.get('impressions_per_finger')}.
- FVC2004enhance/train: {enhance_train.get('image_count')} images, {enhance_train.get('unique_finger_count')} fingers, impressions per finger {enhance_train.get('impressions_per_finger')}.
- Current R0/Final-D4 train source: FVC2004enhance/train.
- Current R0/Final-D4 test source: FVC2004core/test.
- R0 train_embeddings=3360 match readable real image paths: {r0.get('train_embeddings_3360_match_real_images')}.
- R0 test_embeddings=240 match readable real image paths: {r0.get('test_embeddings_240_match_real_images')}.

## 2. Current Dataloader And Transform Flow

- Primary dataset file: {current_pipeline.get('primary_dataset_file')}.
- Train directory: /root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train.
- Test directory: /root/autodl-tmp/cui/bio/data/processed/FVC2004core/test.
- Online transform: {current_pipeline.get('online_train_transform')}.
- Train/test online transform difference: {current_pipeline.get('online_train_test_transform_diff')}.
- Offline augmentation source: {current_pipeline.get('primary_enhance_file')}.
- Offline augmentation: {current_pipeline.get('offline_augmentation')}.

## 3. Does Augmentation Break Orientation Fields?

Yes for cached priors if geometry augmentation is applied independently. The existing enhanced train set was generated with random rotation/translation and elastic deformation. A cached orientation_sin/orientation_cos/quality map from the original image will not match an already warped image unless the prior is generated after the warp or transformed jointly with the image.

Detected geometry risk: {decision.get('augmentation_geometry_risk')}.

## 4. Should OFG First Stage Close Geometry Augmentation?

Yes. OFG-v0/v1 should begin with geometry augmentation disabled. Keep ToTensor and Normalize. Deterministic resize/crop is acceptable only if image and prior share the same coordinate system. Elastic transform should be disabled in OFG-v1 first stage.

## 5. Prior Generation Feasibility

Small-sample structure-tensor prior generation is feasible: {decision.get('prior_generation_feasible')}. Debug panels were written under `results/prior_debug_samples/`. The audit generated only small debug images and did not create a full prior cache.

## 6. Is Current Data Enough?

{chr(10).join(task_lines)}

## 7. External Data Recommendation

Add FVC2000/FVC2002/FVC2006 first for same-domain pretraining and generalization checks. Add NIST SD300/SD302 or other larger fingerprint corpora when available for orientation-quality learning and SSL-style pretraining. LivDet is better treated as texture/quality robustness data rather than a primary identity-verification training set.

## 8. Fair Final Evaluation

External data must not redefine the current FVC2004/Final-D4 held-out protocol. Use external data for pretraining or auxiliary validation, then return to the current Final-D4 protocol for final EER/unknown/revocation reporting. Any improving OFG checkpoint needs checkpoint-specific security evaluation rather than reused anchors.

## Required Decision Fields

```json
{json.dumps(decision, indent=2, sort_keys=True)}
```

## Key Files

- `results/dataset_inventory.csv`
- `results/dataset_identity_summary.csv`
- `results/train_test_overlap_audit.json`
- `results/image_integrity_audit.json`
- `results/dataloader_transform_audit.json`
- `results/augmentation_risk_report.csv`
- `results/prior_feasibility_summary.csv`
- `results/prior_generation_audit.json`
- `results/dataset_sufficiency_decision.json`
- `results/task_sufficiency_table.csv`
- `results/external_dataset_recommendation.md`
"""
    report_path.write_text(text, encoding="utf-8")


def write_final_outputs(
    bio_root: Path,
    results_dir: Path,
    reports_dir: Path,
    scan_payload: dict[str, Any],
    dataloader_payload: dict[str, Any],
    augmentation_payload: dict[str, Any],
    prior_payload: dict[str, Any],
    sufficiency: dict[str, Any],
) -> dict[str, Any]:
    write_external_recommendation(results_dir)
    decision = build_decision(
        bio_root=bio_root,
        scan_payload=scan_payload,
        dataloader_payload=dataloader_payload,
        augmentation_payload=augmentation_payload,
        prior_payload=prior_payload,
        sufficiency=sufficiency,
    )
    (results_dir / "ofg_data_audit_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_report(
        reports_dir / "ofg_data_audit_report.md",
        bio_root=bio_root,
        scan_payload=scan_payload,
        dataloader_payload=dataloader_payload,
        augmentation_payload=augmentation_payload,
        prior_payload=prior_payload,
        sufficiency=sufficiency,
        decision=decision,
    )
    return decision

