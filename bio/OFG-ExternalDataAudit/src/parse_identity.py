from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .common import mean, median, write_csv, write_json


FVC_AUG_RE = re.compile(
    r"^(?P<prefix>[bm])?(?P<finger>\d{1,4})_(?P<imp>\d{1,2})(?:\(\d+\))?(?:_(?P<variant>orig|aug\d+))?$",
    re.I,
)
FVC_RE = re.compile(r"^(?P<prefix>[bm])?(?P<finger>\d{1,4})_(?P<imp>\d{1,2})(?:\(\d+\))?$", re.I)
NIST_RE = re.compile(r"^(?P<prefix>[a-z]+F?)(?P<record>\d+)$", re.I)


def _db_id(path: Path) -> str:
    for part in path.parts:
        if re.match(r"^DB\d+_[A-Z]$", part, re.I):
            return part
    return ""


def parse_identity(record: dict[str, Any]) -> dict[str, Any]:
    path = Path(record["image_path"])
    stem = path.stem
    dataset = record["dataset_name"]
    db = _db_id(path)
    lower_path = str(path).lower()
    result = {
        "subject_id": "",
        "finger_id": "",
        "impression_id": "",
        "hand": "",
        "sensor_db_id": db,
        "parse_rule_used": "none",
        "identity_parseable": False,
        "identity_parse_confidence": 0.0,
        "supervised_verification_ready": False,
        "ssl_pretraining_ready": bool(record.get("readable")),
        "ssl_pretraining_only": False,
        "identity_notes": "",
    }
    if not record.get("readable"):
        result["ssl_pretraining_ready"] = False
        result["identity_notes"] = "unreadable image"
        return result

    if "nist14" in lower_path or dataset.lower().startswith("nist"):
        m = NIST_RE.match(stem)
        if m:
            result.update(
                {
                    "subject_id": f"record_{m.group('record')}",
                    "parse_rule_used": "nist14_sequential_record_id_only",
                    "identity_parse_confidence": 0.25,
                    "ssl_pretraining_only": True,
                    "identity_notes": "sequential record id found, but no reliable finger/impression grouping in path or filename",
                }
            )
        else:
            result.update(
                {
                    "parse_rule_used": "nist14_unmatched_filename",
                    "ssl_pretraining_only": True,
                    "identity_notes": "no reliable NIST14 finger identity metadata found",
                }
            )
        return result

    m = FVC_AUG_RE.match(stem) or FVC_RE.match(stem)
    if m and ("fvc" in dataset.lower() or "fvc" in lower_path):
        finger = m.group("finger").zfill(3)
        impression = m.group("imp")
        variant = m.groupdict().get("variant") or ""
        prefix = m.groupdict().get("prefix") or ""
        db_prefix = db or dataset
        finger_id = f"{db_prefix}:{finger}"
        source_note = "derived/prefixed or copied feature image" if prefix or "(1)" in stem or "/feature/" in lower_path else "plain FVC image"
        result.update(
            {
                "subject_id": finger_id,
                "finger_id": finger_id,
                "impression_id": impression,
                "sensor_db_id": db,
                "parse_rule_used": "fvc_numeric_finger_impression_with_optional_aug",
                "identity_parseable": True,
                "identity_parse_confidence": 0.95 if db else 0.85,
                "supervised_verification_ready": True,
                "ssl_pretraining_only": False,
                "identity_notes": f"FVC-style finger/impression parsed; variant={variant or 'none'}; source={source_note}",
            }
        )
        return result

    if m:
        finger = m.group("finger").zfill(3)
        impression = m.group("imp")
        result.update(
            {
                "subject_id": f"{dataset}:{finger}",
                "finger_id": f"{dataset}:{finger}",
                "impression_id": impression,
                "parse_rule_used": "numeric_finger_impression_no_dataset_keyword",
                "identity_parseable": True,
                "identity_parse_confidence": 0.7,
                "supervised_verification_ready": True,
                "identity_notes": "numeric finger/impression pattern parsed without explicit FVC token",
            }
        )
        return result

    result.update(
        {
            "parse_rule_used": "unparseable_filename_and_directory",
            "ssl_pretraining_only": True,
            "identity_notes": "no reliable subject/finger/impression pattern found",
        }
    )
    return result


def audit_identity(records: list[dict[str, Any]], results_dir: Path) -> tuple[list[dict], list[dict], dict]:
    parsed_records: list[dict] = []
    examples: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"parsed": [], "unparsed": []})
    for record in records:
        parsed = parse_identity(record)
        merged = dict(record)
        merged.update(parsed)
        parsed_records.append(merged)
        key = "parsed" if parsed["identity_parseable"] else "unparsed"
        if len(examples[record["dataset_name"]][key]) < 12:
            examples[record["dataset_name"]][key].append(
                {
                    "image_path": record["image_path"],
                    "parse_rule_used": parsed["parse_rule_used"],
                    "subject_id": parsed["subject_id"],
                    "finger_id": parsed["finger_id"],
                    "impression_id": parsed["impression_id"],
                    "notes": parsed["identity_notes"],
                }
            )

    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for record in parsed_records:
        by_dataset[record["dataset_name"]].append(record)

    summary_rows: list[dict] = []
    for dataset_name, items in sorted(by_dataset.items()):
        readable = [r for r in items if r.get("readable")]
        parseable = [r for r in readable if r.get("identity_parseable")]
        subjects = {r["subject_id"] for r in parseable if r.get("subject_id")}
        fingers = {r["finger_id"] for r in parseable if r.get("finger_id")}
        impressions_by_finger: dict[str, set[str]] = defaultdict(set)
        for r in parseable:
            if r.get("finger_id") and r.get("impression_id"):
                impressions_by_finger[r["finger_id"]].add(str(r["impression_id"]))
        imp_counts = [len(v) for v in impressions_by_finger.values()]
        rule_counts = Counter(r.get("parse_rule_used", "") for r in items)
        identity_parseable = bool(readable) and len(parseable) / max(1, len(readable)) >= 0.95
        supervised_ready = identity_parseable and len(fingers) > 0 and (max(imp_counts) if imp_counts else 0) >= 2
        ssl_ready = any(r.get("readable") for r in items)
        notes = []
        if not identity_parseable:
            notes.append("identity not reliable for supervised verification")
        if "nist14" in dataset_name.lower():
            notes.append("NIST14 filenames are sequential records only in this scan")
        if not readable:
            notes.append("no readable images")
        summary_rows.append(
            {
                "dataset_name": dataset_name,
                "parse_rule_used": dict(rule_counts),
                "identity_parseable": identity_parseable,
                "unique_subjects": len(subjects),
                "unique_fingers": len(fingers),
                "impressions_per_finger_min": min(imp_counts) if imp_counts else "",
                "impressions_per_finger_max": max(imp_counts) if imp_counts else "",
                "impressions_per_finger_mean": mean(imp_counts),
                "impressions_per_finger_median": median(imp_counts),
                "samples_without_identity": len(readable) - len(parseable),
                "supervised_verification_ready": supervised_ready,
                "ssl_pretraining_ready": ssl_ready,
                "ssl_pretraining_only": ssl_ready and not supervised_ready,
                "notes": "; ".join(notes) if notes else "identity parsed from observed filenames/directories",
            }
        )

    identity_fields = [
        "dataset_name",
        "image_path",
        "readable",
        "parse_rule_used",
        "identity_parseable",
        "subject_id",
        "finger_id",
        "impression_id",
        "hand",
        "sensor_db_id",
        "identity_parse_confidence",
        "supervised_verification_ready",
        "ssl_pretraining_ready",
        "ssl_pretraining_only",
        "identity_notes",
    ]
    write_csv(results_dir / "identity_parse_audit.csv", parsed_records, identity_fields)
    write_csv(results_dir / "dataset_identity_summary.csv", summary_rows)
    write_json(results_dir / "identity_parse_examples.json", examples)
    return parsed_records, summary_rows, examples
