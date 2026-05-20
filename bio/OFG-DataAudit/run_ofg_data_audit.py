from __future__ import annotations

from pathlib import Path

from src.audit_augmentation import run_augmentation_audit
from src.audit_dataloader import run_dataloader_audit
from src.audit_protocol import run_protocol_audit
from src.dataset_sufficiency import run_sufficiency
from src.prior_feasibility import run_prior_feasibility
from src.reporting import write_final_outputs
from src.scan_dataset import run_dataset_scan


AUDIT_ROOT = Path(__file__).resolve().parent
BIO_ROOT = AUDIT_ROOT.parent
RESULTS_DIR = AUDIT_ROOT / "results"
REPORTS_DIR = AUDIT_ROOT / "reports"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Scanning dataset files and image integrity...")
    scan_payload = run_dataset_scan(BIO_ROOT, RESULTS_DIR)

    print("[2/6] Auditing dataloader and transform code...")
    dataloader_payload = run_dataloader_audit(BIO_ROOT, RESULTS_DIR)

    print("[3/6] Building augmentation risk report...")
    augmentation_payload = run_augmentation_audit(dataloader_payload, RESULTS_DIR)

    print("[4/6] Reading current Final-D4 / CTM-Net-v1 protocol artifacts...")
    protocol_payload = run_protocol_audit(BIO_ROOT, RESULTS_DIR)

    print("[5/6] Running small-sample OFG prior feasibility check...")
    prior_payload = run_prior_feasibility(scan_payload, RESULTS_DIR)

    print("[6/6] Writing sufficiency decisions and final report...")
    sufficiency = run_sufficiency(
        BIO_ROOT,
        RESULTS_DIR,
        scan_payload,
        protocol_payload,
        prior_payload,
        augmentation_payload,
    )
    decision = write_final_outputs(
        BIO_ROOT,
        RESULTS_DIR,
        REPORTS_DIR,
        scan_payload,
        dataloader_payload,
        augmentation_payload,
        prior_payload,
        sufficiency,
    )

    print("Audit complete.")
    print(f"current_train_image_count={decision['current_train_image_count']}")
    print(f"current_test_image_count={decision['current_test_image_count']}")
    print(f"prior_generation_feasible={decision['prior_generation_feasible']}")
    print(f"augmentation_geometry_risk={decision['augmentation_geometry_risk']}")


if __name__ == "__main__":
    main()
