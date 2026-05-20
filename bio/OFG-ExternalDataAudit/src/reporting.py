from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import ensure_dir, path_is_under, write_json


def _count_records(records: list[dict[str, Any]], predicate) -> int:
    return sum(1 for r in records if predicate(r))


def _status_for_dataset(name_token: str, identity_summary: list[dict], role_rows: list[dict]) -> dict[str, Any]:
    identities = [r for r in identity_summary if name_token.lower() in r["dataset_name"].lower()]
    roles = [r for r in role_rows if name_token.lower() in r["dataset_name"].lower()]
    if not identities and not roles:
        return {"found": False, "status": "not discovered"}
    identity = identities[0] if identities else {}
    role = roles[0] if roles else {}
    return {
        "found": True,
        "identity_parseable": identity.get("identity_parseable", False),
        "unique_subjects": identity.get("unique_subjects", 0),
        "unique_fingers": identity.get("unique_fingers", 0),
        "supervised_verification_ready": identity.get("supervised_verification_ready", False),
        "ssl_pretraining_ready": identity.get("ssl_pretraining_ready", False),
        "recommended_roles": role.get("recommended_roles", []),
        "notes": identity.get("notes", ""),
    }


def write_decision_and_report(
    datasets: list[dict],
    records: list[dict[str, Any]],
    inventory: list[dict],
    identity_summary: list[dict],
    role_rows: list[dict],
    leakage_payload: dict[str, Any],
    prior_summary: list[dict],
    augmentation_risk: list[dict],
    manifest_counts: dict[str, int],
    current_train_root: Path,
    current_test_root: Path,
    results_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    ensure_dir(results_dir)
    ensure_dir(reports_dir)
    readable = [r for r in records if r.get("readable")]
    corrupt = [r for r in records if not r.get("readable")]
    external_records = [
        r
        for r in readable
        if "fvc2004" not in str(r.get("dataset_name", "")).lower()
        and "fvc2004" not in str(r.get("image_path", "")).lower()
        and not path_is_under(r["image_path"], current_train_root)
        and not path_is_under(r["image_path"], current_test_root)
        and "/data/processed/train/" not in r["image_path"]
        and "/data/processed/test/" not in r["image_path"]
    ]
    external_identity_parseable = [r for r in external_records if r.get("identity_parseable")]
    external_supervised = [r for r in external_records if r.get("supervised_verification_ready")]
    external_ssl = [r for r in external_records if r.get("ssl_pretraining_ready")]
    feasible_prior = [r for r in prior_summary if r.get("orientation_prior_generation_feasible")]
    risk_summary = {r["dataset_name"]: r.get("orientation_prior_risk") for r in augmentation_risk}
    manual_license = any(d.get("manual_license_check_required", True) for d in datasets)
    role_by_dataset = {r["dataset_name"]: r for r in role_rows}

    supervised_sets = [
        r["dataset_name"]
        for r in role_rows
        if "external_pretrain_supervised" in r.get("recommended_roles", [])
    ]
    ssl_sets = [
        r["dataset_name"]
        for r in role_rows
        if "external_pretrain_ssl" in r.get("recommended_roles", [])
    ]
    first_supervised = supervised_sets[0] if supervised_sets else ""
    first_ssl = "NIST14" if any("NIST14" in x for x in ssl_sets) else (ssl_sets[0] if ssl_sets else "")
    decision = {
        "discovered_dataset_names": [d["dataset_name"] for d in datasets],
        "total_image_count": len(records),
        "readable_image_count": len(readable),
        "corrupt_image_count": len(corrupt),
        "current_fvc2004_train_count": _count_records(records, lambda r: r.get("readable") and path_is_under(r["image_path"], current_train_root)),
        "current_fvc2004_test_count": _count_records(records, lambda r: r.get("readable") and path_is_under(r["image_path"], current_test_root)),
        "external_image_count": len(external_records),
        "external_identity_parseable_count": len(external_identity_parseable),
        "external_ssl_ready_count": len(external_ssl),
        "external_supervised_ready_count": len(external_supervised),
        "fvc2004_test_duplicate_found": leakage_payload.get("fvc2004_test_duplicate_found", False),
        "fvc2004_test_near_duplicate_found": leakage_payload.get("fvc2004_test_near_duplicate_found", False),
        "external_data_safe_for_pretraining": leakage_payload.get("external_data_safe_for_pretraining", False),
        "recommended_first_external_pretrain_set": first_supervised or first_ssl,
        "recommended_first_ofg_training_set": "current FVC2004 protocol train for fine-tune/eval; use external supervised pretrain first if license is cleared",
        "recommended_first_ssl_set": first_ssl,
        "nist14_label_status": _status_for_dataset("NIST14", identity_summary, role_rows),
        "fvc2002_status": _status_for_dataset("FVC2002", identity_summary, role_rows),
        "fvc2006_status": _status_for_dataset("FVC2006", identity_summary, role_rows),
        "fvc2004_status": _status_for_dataset("FVC2004", identity_summary, role_rows),
        "orientation_prior_generation_feasible": bool(feasible_prior),
        "orientation_prior_risk_summary": risk_summary,
        "manual_license_check_required": manual_license,
        "manifest_counts": manifest_counts,
        "recommended_next_experiment": (
            "After manual license check, run SSL/pretraining on safe external manifests, "
            "then supervised pretrain on FVC2002/FVC2006 if labels remain parseable, "
            "and fine-tune/evaluate only through the current FVC2004 Final-D4/R0 protocol."
        ),
    }
    write_json(results_dir / "external_data_audit_decision.json", decision)

    inv_by_name = {r["dataset_name"]: r for r in inventory}
    id_by_name = {r["dataset_name"]: r for r in identity_summary}
    prior_by_name = {r["dataset_name"]: r for r in prior_summary}
    lines: list[str] = []
    lines.append("# External Data Audit Report")
    lines.append("")
    lines.append("This audit used local file discovery, real image reads, sha256/md5 hashes, pixel hashes, perceptual hashes, filename/path identity parsing, and small-sample prior debug only. No model training, no external downloads, no full orientation prior cache generation, and no source data edits were performed.")
    lines.append("")
    lines.append("## Discovery")
    lines.append("")
    status_keys = {
        "FVC2002": "fvc2002_status",
        "FVC2006": "fvc2006_status",
        "NIST14": "nist14_label_status",
    }
    for token, key in status_keys.items():
        status = decision[key]
        lines.append(f"- {token}: {'found' if status.get('found') else 'not found'}")
    lines.append("")
    lines.append("## Dataset Inventory and Identity")
    lines.append("")
    lines.append("| dataset | images | readable | corrupt | subjects | fingers | supervised ready | ssl ready | prior feasible | role |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|---|---|")
    for dataset in datasets:
        name = dataset["dataset_name"]
        inv = inv_by_name.get(name, {})
        ident = id_by_name.get(name, {})
        prior = prior_by_name.get(name, {})
        role = role_by_dataset.get(name, {})
        roles = ",".join(role.get("recommended_roles", []))
        lines.append(
            f"| {name} | {inv.get('image_count', 0)} | {inv.get('readable_image_count', 0)} | {inv.get('corrupt_image_count', 0)} | "
            f"{ident.get('unique_subjects', 0)} | {ident.get('unique_fingers', 0)} | "
            f"{ident.get('supervised_verification_ready', False)} | {ident.get('ssl_pretraining_ready', False)} | "
            f"{prior.get('orientation_prior_generation_feasible', False)} | {roles} |"
        )
    lines.append("")
    lines.append("## Leakage")
    lines.append("")
    lines.append(f"- Current FVC2004 test exact duplicates found anywhere in scanned candidates: {leakage_payload.get('fvc2004_test_duplicate_found')}")
    lines.append(f"- Current FVC2004 test near duplicates found anywhere in scanned candidates: {leakage_payload.get('fvc2004_test_near_duplicate_found')}")
    lines.append(f"- New external exact duplicates with FVC2004 test: {leakage_payload.get('new_external_exact_duplicate_with_test_count')}")
    lines.append(f"- New external near duplicates with FVC2004 test: {leakage_payload.get('new_external_near_duplicate_with_test_count')}")
    lines.append(f"- External data safe for pretraining after excluding reserved FVC2004 protocol data: {decision['external_data_safe_for_pretraining']}")
    lines.append("")
    lines.append("## Supervised vs SSL Use")
    lines.append("")
    lines.append(f"- Suitable supervised external pretrain candidates: {', '.join(supervised_sets) if supervised_sets else 'none'}")
    lines.append(f"- Suitable SSL/prior pretrain candidates: {', '.join(ssl_sets) if ssl_sets else 'none'}")
    lines.append("- NIST14 is treated cautiously: the observed files have sequential record ids, not reliable finger/impression labels, so it is SSL/prior only unless separate metadata is found.")
    lines.append("")
    lines.append("## Orientation Prior Guidance")
    lines.append("")
    lines.append("- Small-sample prior feasibility panels were generated with at most 20 images per dataset.")
    lines.append("- Offline augmented/enhanced images must get their own orientation/quality priors. Do not reuse an original image prior for `_augN` or enhanced variants unless a later pixel-level alignment proof is added.")
    lines.append(f"- Risk summary: {risk_summary}")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    lines.append("For OFG-HashNet/RidgePrior-HashNet protocol safety, keep current FVC2004 Final-D4/R0 test isolated. Use current FVC2004 train only for current protocol fine-tuning or baseline continuation. After manual license checks, FVC2002 and FVC2006 are the first supervised external pretraining choices if no dataset-specific leakage rows contradict them. NIST14 should be used for SSL/prior pretraining only under the currently observed labels.")
    lines.append("")
    lines.append("## Recommended Next Experiment")
    lines.append("")
    lines.append(decision["recommended_next_experiment"])
    lines.append("")
    lines.append("## Manifests")
    lines.append("")
    for key, value in manifest_counts.items():
        lines.append(f"- {key}: {value}")

    report_path = reports_dir / "external_data_audit_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decision
