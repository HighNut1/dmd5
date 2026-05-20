from __future__ import annotations

from pathlib import Path

from src.dataset_role_decision import audit_augmentation_structure, decide_roles
from src.discover_datasets import discover_datasets
from src.duplicate_check import run_duplicate_audit
from src.image_quality_audit import write_image_quality_audit
from src.leakage_check import write_leakage_report
from src.parse_identity import audit_identity
from src.prior_feasibility import run_prior_feasibility
from src.reporting import write_decision_and_report
from src.scan_images import scan_datasets, write_inventory_outputs
from src.split_recommendation import write_manifests


AUDIT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path("/root/autodl-tmp/cui/bio/data")
RESULTS_DIR = AUDIT_ROOT / "results"
CACHE_DIR = AUDIT_ROOT / "cache"
REPORTS_DIR = AUDIT_ROOT / "reports"
CURRENT_FVC2004_TRAIN = DATA_ROOT / "processed" / "FVC2004enhance" / "train"
CURRENT_FVC2004_TEST = DATA_ROOT / "processed" / "FVC2004core" / "test"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/9] Discovering dataset roots")
    datasets = discover_datasets(DATA_ROOT)
    print(f"  discovered {len(datasets)} candidate dataset roots")

    print("[2/9] Scanning images, hashes, readability, metadata")
    records = scan_datasets(datasets, DATA_ROOT, CACHE_DIR)
    inventory = write_inventory_outputs(RESULTS_DIR, datasets, records)
    print(f"  scanned {len(records)} image candidates")

    print("[3/9] Auditing identity/finger parsing")
    records, identity_summary, _ = audit_identity(records, RESULTS_DIR)

    print("[4/9] Auditing image quality")
    write_image_quality_audit(records, RESULTS_DIR)

    print("[5/9] Checking FVC2004 test leakage with exact and perceptual hashes")
    duplicate_summary = run_duplicate_audit(records, CURRENT_FVC2004_TEST, RESULTS_DIR)
    leakage_payload = write_leakage_report(duplicate_summary, RESULTS_DIR)

    print("[6/9] Auditing augmentation structure and orientation prior risk")
    _, augmentation_risk = audit_augmentation_structure(datasets, records, RESULTS_DIR)

    print("[7/9] Running small-sample prior feasibility only")
    prior_summary, _ = run_prior_feasibility(records, RESULTS_DIR)

    print("[8/9] Deciding dataset roles")
    role_rows, _ = decide_roles(
        datasets,
        identity_summary,
        prior_summary,
        leakage_payload,
        duplicate_summary,
        augmentation_risk,
        CURRENT_FVC2004_TRAIN,
        CURRENT_FVC2004_TEST,
        RESULTS_DIR,
    )

    print("[9/9] Writing split manifests and final report")
    manifest_counts = write_manifests(records, duplicate_summary, CURRENT_FVC2004_TRAIN, CURRENT_FVC2004_TEST, RESULTS_DIR)
    decision = write_decision_and_report(
        datasets,
        records,
        inventory,
        identity_summary,
        role_rows,
        leakage_payload,
        prior_summary,
        augmentation_risk,
        manifest_counts,
        CURRENT_FVC2004_TRAIN,
        CURRENT_FVC2004_TEST,
        RESULTS_DIR,
        REPORTS_DIR,
    )
    print("Audit complete")
    print(f"  external_data_safe_for_pretraining={decision['external_data_safe_for_pretraining']}")
    print(f"  report={REPORTS_DIR / 'external_data_audit_report.md'}")


if __name__ == "__main__":
    main()

