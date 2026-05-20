from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.adapter_export import export_adapters
from src.augmentation_policy import write_augmentation_policies
from src.common import read_json
from src.discover_sources import assign_dataset_roles, build_source_rows
from src.generate_priors import generate_priors
from src.label_mapper import build_global_label_map
from src.load_audit_results import load_previous_audits
from src.manifest_builder import apply_label_map, write_core_manifests
from src.preprocess_image import preprocess_rows
from src.reporting import write_decision_and_report
from src.split_builder import assign_splits, write_splits
from src.validate_datahub import validate_datahub


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DataHub v1 standard data layer.")
    parser.add_argument("--config", required=True, help="Path to DataHub config JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_root = Path(config["output_root"]).resolve()
    manifests_dir = output_root / "manifests"
    results_dir = output_root / "results"
    reports_dir = output_root / "reports"
    configs_dir = output_root / "configs"
    adapters_dir = output_root / "adapters"
    for path in (manifests_dir, results_dir, reports_dir, configs_dir, adapters_dir):
        path.mkdir(parents=True, exist_ok=True)

    print("[1/10] Loading previous audit results")
    audit_data = load_previous_audits(config, results_dir)
    leakage_payload = audit_data["external"].get("fvc2004_test_leakage_audit_json", {})

    print("[2/10] Assigning dataset roles and building source rows")
    assign_dataset_roles(audit_data, results_dir)
    master_rows = build_source_rows(audit_data, config, output_root)
    print(f"  master source rows: {len(master_rows)}")

    print("[3/10] Assigning grouped splits")
    assign_splits(master_rows)

    print("[4/10] Preprocessing standard 224x224 images")
    preprocess_summary, preprocess_failures = preprocess_rows(master_rows, config, results_dir)
    print(f"  standard images written: {len(preprocess_summary)}, failures: {len(preprocess_failures)}")

    print("[5/10] Generating priors from standard images")
    prior_summary, prior_failures = generate_priors(master_rows, config, results_dir)
    print(f"  prior files written: {len(prior_summary)}, failures: {len(prior_failures)}")

    print("[6/10] Building global label map")
    label_map, label_rows = build_global_label_map(master_rows, manifests_dir)
    apply_label_map(master_rows, label_map)
    print(f"  global labels: {len(label_rows)}")

    print("[7/10] Writing augmentation policies and adapters")
    augmentation_paths = write_augmentation_policies(configs_dir)
    export_adapters(adapters_dir)

    print("[8/10] Writing split manifests")
    split_rows, split_leakage = write_splits(master_rows, manifests_dir, results_dir, leakage_payload)

    print("[9/10] Writing master and role manifests")
    manifest_counts = write_core_manifests(master_rows, manifests_dir)

    print("[10/10] Validating DataHub and writing report")
    validation = validate_datahub(output_root, config, split_leakage)
    decision = write_decision_and_report(
        output_root,
        master_rows,
        manifest_counts,
        split_leakage,
        validation,
        augmentation_paths,
        audit_data["input_audit"],
    )
    print("DataHub v1 build complete")
    print(f"  validation_passed={decision['validation_passed']}")
    print(f"  standard_images={decision['total_standard_images_written']}")
    print(f"  prior_files={decision['total_prior_files_written']}")
    print(f"  report={reports_dir / 'datahub_v1_report.md'}")


if __name__ == "__main__":
    main()

