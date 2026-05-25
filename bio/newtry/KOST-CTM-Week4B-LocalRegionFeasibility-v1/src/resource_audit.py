"""Resource audit for Week4B local-region feasibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, WEEK2, WEEK3B, WEEK3C, WEEK4A, file_record, load_npz, write_json


def _search_existing_region_code() -> list[str]:
    patterns = ["RAB-CTM", "RAB-Align-v1", "Fingerprint-MultiView-Feature-Fusion", "Auxiliary-Enhanced-Global-Representation"]
    out = []
    for name in patterns:
        path = BIO_ROOT / name
        if path.exists():
            out.append(str(path.relative_to(BIO_ROOT)))
    return out


def _search_model_resources() -> dict[str, list[str]]:
    hits = {"g2": [], "h1": [], "exporter": []}
    for path in BIO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        s = str(path.relative_to(BIO_ROOT))
        low = s.lower()
        if len(hits["g2"]) < 30 and ("g2" in low or "ofg" in low) and path.suffix in {".py", ".json", ".pth", ".pt", ".npz"}:
            hits["g2"].append(s)
        if len(hits["h1"]) < 30 and ("h1" in low or "resnet34" in low) and path.suffix in {".py", ".json", ".pth", ".pt", ".npz"}:
            hits["h1"].append(s)
        if len(hits["exporter"]) < 30 and "export" in low and path.suffix == ".py":
            hits["exporter"].append(s)
        if all(len(v) >= 30 for v in hits.values()):
            break
    return hits


def run() -> dict[str, Any]:
    required = [
        (WEEK4A / "results/week4a_decision.json", "Week4A decision"),
        (WEEK4A / "results/week4a_oracle_upper_bound_summary.json", "Week4A upper bound"),
        (WEEK4A / "reports/week4a_upstream_rescue_audit_report.md", "Week4A report"),
        (WEEK3C / "results/week3c_decision.json", "Week3C decision"),
        (WEEK3C / "results/week3c_dev_eval_summary.csv", "Week3C dev eval"),
        (WEEK3C / "results/week3c_db1_diagnostic_eval_summary.csv", "Week3C DB1 diagnostic eval"),
        (WEEK3B / "protocol_dev/db1_diagnostic_protocol.json", "DB1 diagnostic protocol"),
        (WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", "DB2 guardrail JSON"),
        (WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "DB1 G2 embeddings"),
        (WEEK2 / "pair_tables/pairs_calibration.csv", "DB1 calibration pairs"),
        (WEEK2 / "pair_tables/pairs_validation.csv", "DB1 validation pairs"),
        (WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 final pairs"),
        (WEEK2 / "results/fresh_image_manifest.csv", "DB1 fresh image manifest"),
    ]
    resources = [file_record(p, role, True) for p, role in required]
    data = load_npz()
    image_paths_exist = all(Path(p).exists() for p in data["image_paths"][:20])
    model_hits = _search_model_resources()
    existing_region = _search_existing_region_code()
    missing_required = [r["path"] for r in resources if r["required"] and not r["found"]]
    payload: dict[str, Any] = {
        "resources": resources,
        "required_found": sum(1 for r in resources if r["found"]),
        "required_total": len(resources),
        "missing_required": missing_required,
        "DB2_accessed": False,
        "DB2_images_read": False,
        "DB2_evaluated": False,
        "DB1_image_paths_available": bool(len(data["image_paths"]) > 0),
        "DB1_image_paths_exist_sample": image_paths_exist,
        "model_resource_hits": model_hits,
        "featuremap_extraction_possible": bool(model_hits["g2"] or model_hits["h1"]),
        "patch_forward_possible": bool(model_hits["g2"] or model_hits["h1"]),
        "existing_region_code_found": existing_region,
        "blocking_issue": bool(missing_required),
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
