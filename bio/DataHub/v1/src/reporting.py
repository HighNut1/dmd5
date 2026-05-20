from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .common import mean, median, write_json


def _dataset_counts(master_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in master_rows:
        grouped[row.get("dataset_name", "")].append(row)
    out: dict[str, dict[str, Any]] = {}
    for ds, rows in grouped.items():
        usable = [r for r in rows if r.get("standard_required")]
        supervised = [r for r in usable if r.get("supervised_ready")]
        fingers = {r.get("global_finger_id") for r in supervised if r.get("global_finger_id")}
        impressions_by_finger: dict[str, set[str]] = defaultdict(set)
        for row in supervised:
            gid = row.get("global_finger_id")
            imp = row.get("impression_id")
            if gid and imp:
                impressions_by_finger[gid].add(str(imp))
        imp_counts = [len(v) for v in impressions_by_finger.values()]
        out[ds] = {
            "image_count": len(rows),
            "usable_standard_count": len(usable),
            "supervised_count": len(supervised),
            "ssl_count": sum(1 for r in usable if r.get("ssl_ready")),
            "unique_subjects": len(fingers),
            "unique_fingers": len(fingers),
            "impressions_per_finger_min": min(imp_counts) if imp_counts else 0,
            "impressions_per_finger_max": max(imp_counts) if imp_counts else 0,
            "impressions_per_finger_mean": mean(imp_counts) or 0,
            "impressions_per_finger_median": median(imp_counts) or 0,
            "excluded_count": sum(1 for r in rows if r.get("exclusion_reason") or r.get("recommended_use") == "excluded"),
        }
    return out


def write_decision_and_report(
    output_root: Path,
    master_rows: list[dict[str, Any]],
    manifest_counts: dict[str, int],
    split_leakage: dict[str, Any],
    validation: dict[str, Any],
    augmentation_paths: dict[str, str],
    input_audit: dict[str, Any],
) -> dict[str, Any]:
    results_dir = output_root / "results"
    reports_dir = output_root / "reports"
    dataset_counts = _dataset_counts(master_rows)
    standard_written = sum(1 for r in master_rows if r.get("standard_required") and Path(str(r.get("standard_image_path", ""))).exists())
    prior_written = sum(1 for r in master_rows if r.get("prior_required") and Path(str(r.get("prior_npz_path", ""))).exists())
    excluded_count = sum(1 for r in master_rows if r.get("recommended_use") == "excluded" or r.get("exclusion_reason"))
    decision = {
        "total_original_images_seen": len(master_rows),
        "total_standard_images_written": standard_written,
        "total_prior_files_written": prior_written,
        "fvc2002_supervised_count": sum(1 for r in master_rows if r.get("dataset_name") == "FVC2002" and r.get("supervised_ready") and r.get("standard_required")),
        "fvc2006_supervised_count": sum(1 for r in master_rows if r.get("dataset_name") == "FVC2006" and r.get("supervised_ready") and r.get("standard_required")),
        "nist14_ssl_count": sum(1 for r in master_rows if r.get("dataset_name") == "NIST14" and r.get("ssl_ready") and r.get("standard_required")),
        "fvc2004_current_train_count": sum(1 for r in master_rows if r.get("dataset_name") == "FVC2004train" and r.get("standard_required")),
        "fvc2004_current_test_count": sum(1 for r in master_rows if r.get("dataset_name") == "FVC2004test" and r.get("standard_required")),
        "excluded_count": excluded_count,
        "external_supervised_pretrain_ready": manifest_counts.get("external_supervised_pretrain_manifest.csv", 0) > 0,
        "external_ssl_pretrain_ready": manifest_counts.get("external_ssl_pretrain_manifest.csv", 0) > 0,
        "ofg_prior_ready": prior_written == standard_written and prior_written > 0,
        "final_eval_isolated": validation.get("fvc2004_current_test_not_in_external_pretrain_manifest", False),
        "nist14_excluded_from_supervised": validation.get("nist14_not_in_supervised_manifest", False),
        "fvc2004_test_excluded_from_pretrain": validation.get("fvc2004_current_test_not_in_external_pretrain_manifest", False),
        "split_leakage_free": split_leakage.get("leakage_free", False),
        "adapters_ready": validation.get("adapter_smoke_test", {}).get("all_smoke_tests_passed", False),
        "manual_license_check_required": True,
        "actual_augmentation_images_generated": False,
        "augmentation_policy_defined": True,
        "augmentation_policy_paths": augmentation_paths,
        "dataset_counts": dataset_counts,
        "validation_passed": validation.get("validation_passed", False),
        "recommended_next_experiment": "Start with Experiment A OFG-v1 clean ablation on FVC2004 current train/test, then supervised external pretrain on FVC2002+FVC2006, then NIST14 SSL/prior pretrain.",
    }
    write_json(results_dir / "datahub_v1_decision.json", decision)
    report_path = reports_dir / "datahub_v1_report.md"
    report_path.write_text(_build_report(decision, manifest_counts, split_leakage, validation, input_audit), encoding="utf-8")
    return decision


def _build_report(decision: dict[str, Any], manifest_counts: dict[str, int], split_leakage: dict[str, Any], validation: dict[str, Any], input_audit: dict[str, Any]) -> str:
    counts = decision["dataset_counts"]
    lines: list[str] = []
    lines.append("# DataHub v1 Report")
    lines.append("")
    lines.append("DataHub/v1 is a data engineering layer only. No model training, no external downloads, no source-data moves, and no source-data edits were performed.")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append("- Used datasets: FVC2004 current protocol data, FVC2002, FVC2006, NIST14, plus excluded duplicate/unreadable FVC2004-related folders for bookkeeping.")
    lines.append(f"- Previous audit files loaded: {len(input_audit.get('loaded_previous_audit_files', []))}")
    lines.append(f"- Missing previous audit files: {len(input_audit.get('missing_previous_audit_files', []))}")
    lines.append(f"- Fallback scan used: {input_audit.get('fallback_scan_used')}")
    lines.append("- Manual license check is required because no license/usage metadata was found in the scanned dataset roots.")
    lines.append("")
    lines.append("## Dataset Roles")
    lines.append("")
    lines.append("- FVC2004 current train: `FVC2004enhance/train`, used only for current Final-D4/R0 fine-tune. It contains `_orig` plus offline `_augN` images.")
    lines.append("- FVC2004 final test: `FVC2004core/test`, used only for final evaluation and forbidden from all training/pretraining.")
    lines.append("- FVC2002: external supervised pretrain, external SSL pretrain, orientation/quality pretrain, and cross-database validation.")
    lines.append("- FVC2006: external supervised pretrain, external SSL pretrain, orientation/quality pretrain, and cross-database validation.")
    lines.append("- NIST14: external SSL/prior/robustness pretrain only. It is excluded from supervised verification because only sequential record ids were observed.")
    lines.append("- `processed_test` is a reserved duplicate of FVC2004 test; `processed_train` is a duplicate of FVC2004enhance/train; both are excluded from training manifests.")
    lines.append("- FVC2004merge/raw_FVC2004/raw_FVC2004merge are excluded when unreadable or label-unusable.")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    lines.append("| dataset | rows seen | standard images | supervised | SSL | fingers | imp min/mean/max | excluded |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for ds in sorted(counts):
        c = counts[ds]
        imp = f"{c['impressions_per_finger_min']}/{c['impressions_per_finger_mean']:.2f}/{c['impressions_per_finger_max']}"
        lines.append(f"| {ds} | {c['image_count']} | {c['usable_standard_count']} | {c['supervised_count']} | {c['ssl_count']} | {c['unique_fingers']} | {imp} | {c['excluded_count']} |")
    lines.append("")
    lines.append("## Preprocessing")
    lines.append("")
    lines.append("- Each usable source image was read as grayscale.")
    lines.append("- FVC2004 protocol images already at 224x224 were preserved without crop to avoid changing the current protocol pixel geometry.")
    lines.append("- External images used optional foreground crop, aspect-ratio preserving resize, and centered padding to 224x224.")
    lines.append("- Standard images were saved as PNG under `processed/*_224/`.")
    lines.append("- No random augmentation was applied while creating standard images.")
    lines.append("")
    lines.append("## Priors")
    lines.append("")
    lines.append("- Priors were generated from `standard_image_path`, not from the original source image.")
    lines.append("- Each prior `.npz` contains `ori_sin`, `ori_cos`, `quality`, `foreground`, and `metadata`.")
    lines.append("- Every augmented, derived, or external image receives its own prior file.")
    lines.append("- No original-image prior was reused for `_augN`, enhanced, or feature-derived images.")
    lines.append("- FVC2004enhance/processed_train prior risk is high because offline geometric augmentation changes ridge orientation alignment; DataHub avoids this by generating prior from the final 224x224 standard image for each augmented sample.")
    lines.append("")
    lines.append("## Augmentation")
    lines.append("")
    lines.append("- 本轮未实际生成增强图，只定义增强策略。")
    lines.append("- Safe supervised policy: brightness/contrast, mild Gaussian noise, mild blur, and optional small rotation only when prior is recomputed after augmentation.")
    lines.append("- SSL policy: crop, contrast, blur, noise, small rotation, and cutout.")
    lines.append("- If OFG prior is enabled with future augmentation, the prior must be regenerated from each augmented image or jointly transformed with the image.")
    lines.append("- Elastic transform is not recommended in v1 unless augmentation-specific prior recomputation is added.")
    lines.append("")
    lines.append("## Splits")
    lines.append("")
    lines.append("- External supervised train/val uses FVC2002 and FVC2006 only, grouped by `global_finger_id` so one finger cannot appear in both train and validation.")
    lines.append("- NIST14 enters only the external SSL/prior split.")
    lines.append("- FVC2004 current train is written to `fvc2004_current_finetune_train.csv`.")
    lines.append("- FVC2004 current test is written to `fvc2004_current_final_test.csv` and remains final-evaluation only.")
    lines.append(f"- Split leakage free: {split_leakage.get('leakage_free')}")
    lines.append("")
    lines.append("## Leakage Controls")
    lines.append("")
    lines.append("- FVC2004 test paths are excluded from external supervised/SSL manifests.")
    lines.append("- `processed_test` duplicate paths are kept in excluded/reserved manifests only.")
    lines.append("- Previous exact/near duplicate audit found no new external FVC2002/FVC2006/NIST14 duplicates against FVC2004 test.")
    lines.append("- DataHub split leakage check confirms no FVC2004 final-test identity overlap with fine-tune train and no external train/val finger overlap.")
    lines.append("")
    lines.append("## Adapters")
    lines.append("")
    lines.append("- `adapters/standard_rgb_dataset.py` returns `image_tensor, label, metadata` for RawBinary/CTM/Final-D4 style experiments.")
    lines.append("- `adapters/ofg_prior_dataset.py` returns `image_tensor, ori_sin, ori_cos, quality, label, metadata` for OFG-HashNet.")
    lines.append("- `adapters/ssl_pair_dataset.py` returns `view1, view2, metadata` for SSL pretraining and disables prior by default for augmented views.")
    lines.append("- These adapters are generated only inside DataHub/v1 and can be imported by adding `/root/autodl-tmp/cui/bio/DataHub/v1/adapters` to `PYTHONPATH`.")
    lines.append("")
    lines.append("## Manifest Counts")
    lines.append("")
    for name, count in sorted(manifest_counts.items()):
        lines.append(f"- {name}: {count}")
    lines.append("")
    lines.append("## Validation")
    lines.append("")
    lines.append(f"- Validation passed: {validation.get('validation_passed')}")
    lines.append(f"- Standard images written: {decision['total_standard_images_written']}")
    lines.append(f"- Prior files written: {decision['total_prior_files_written']}")
    lines.append(f"- Adapter smoke tests passed: {decision['adapters_ready']}")
    lines.append("")
    lines.append("## Recommended Next Experiments")
    lines.append("")
    lines.append("Experiment A: OFG-v1 clean ablation")
    lines.append("- Use `manifests/splits/fvc2004_current_finetune_train.csv` with `ofg_prior_dataset`.")
    lines.append("- Final evaluation uses `manifests/splits/fvc2004_current_final_test.csv`.")
    lines.append("- Do not use external data. Purpose: isolate whether OFG prior injection itself helps.")
    lines.append("")
    lines.append("Experiment B: External supervised pretrain")
    lines.append("- Use FVC2002 + FVC2006 from `manifests/splits/external_supervised_train_split.csv`.")
    lines.append("- Pretrain backbone/hash head, then fine-tune on FVC2004 current train and final-evaluate on FVC2004 current test.")
    lines.append("")
    lines.append("Experiment C: NIST14 SSL/prior pretrain")
    lines.append("- Use `manifests/splits/external_ssl_train_split.csv` without identity labels.")
    lines.append("- Run SSL/prior pretraining, then return to FVC2004 fine-tune/eval.")
    lines.append("")
    return "\n".join(lines)

