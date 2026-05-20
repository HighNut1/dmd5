from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .load_datahub import PROJECT_ROOT, RESULTS_DIR, write_csv


SCAN_DIRS = {
    "models": PROJECT_ROOT / "models",
    "RawBinary-Backbone-TailImprove": PROJECT_ROOT / "RawBinary-Backbone-TailImprove",
    "CTM-Net-v1": PROJECT_ROOT / "CTM-Net-v1",
    "CTM-chaotic": PROJECT_ROOT / "CTM-chaotic",
    "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining": PROJECT_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining",
    "OFG-HashNet-v1": PROJECT_ROOT / "OFG-HashNet-v1",
}

TEXT_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".toml", ".txt", ".md", ".sh"}

PATTERNS = [
    {
        "name": "hardcoded_fvc2004_processed_path",
        "regex": re.compile(r"(/root/autodl-tmp/cui/bio/data/processed|data/processed|FVC2004enhance|FVC2004core|processed/train|processed/test)"),
        "risk_level": "high",
        "why": "Hardcoded old data path can bypass DataHub manifests and leak reserved final-test data.",
        "fix_hint": "Replace path constants with DataHub manifest/config arguments.",
    },
    {
        "name": "hardcoded_num_classes",
        "regex": re.compile(r"\b(num_classes|NUM_CLASSES)\s*[:=]\s*(70|100)\b|--num-classes[^\n]*(70|100)"),
        "risk_level": "high",
        "why": "External supervised labels need a computed classifier size or a split-local remap.",
        "fix_hint": "Infer num_classes from manifest labels or global_label_map.",
    },
    {
        "name": "hardcoded_filename_identity_parser",
        "regex": re.compile(r"split\([\"']_[\"']\)\s*\[\s*0\s*\]|001_1\.bmp|filename.*split\([\"']_[\"']\)"),
        "risk_level": "high",
        "why": "Filename parsers assume FVC naming and are unsafe for NIST14/DataHub standard names.",
        "fix_hint": "Use manifest subject_id/local_finger_id/global_finger_id instead.",
    },
    {
        "name": "assumes_data_processed_train_test",
        "regex": re.compile(r"data/processed/(train|test)|processed/(train|test)"),
        "risk_level": "high",
        "why": "Old processed_train/processed_test copies are reserved or duplicates and must not drive training.",
        "fix_hint": "Use fvc2004_current_finetune_train.csv and fvc2004_current_final_test.csv.",
    },
    {
        "name": "hardcoded_image_size_224",
        "regex": re.compile(r"Resize\(\s*\(?\s*224|CenterCrop\(\s*224|image_size\s*[:=]\s*224|\(224,\s*224\)"),
        "risk_level": "low",
        "why": "DataHub standard images are 224x224, so this is compatible but should remain configurable.",
        "fix_hint": "Keep 224 as config tied to DataHub standard image policy.",
    },
    {
        "name": "imagenet_normalize",
        "regex": re.compile(r"Normalize\(\s*\[?0\.485|ImageNet|IMAGENET_MEAN|IMAGENET_STD"),
        "risk_level": "low",
        "why": "DataHub adapters use ImageNet normalization for RGB backbone compatibility.",
        "fix_hint": "Retain for ResNet34/RawBinary/CTM unless a new backbone policy is introduced.",
    },
    {
        "name": "hardcoded_dataset_class",
        "regex": re.compile(r"FingerprintDataset|FVC2004Dataset|ImageFolder"),
        "risk_level": "medium",
        "why": "Existing dataset classes may ignore DataHub priors, labels, or split isolation.",
        "fix_hint": "Swap to DataHub adapters or wrap existing code around manifest rows.",
    },
    {
        "name": "label_start_assumption",
        "regex": re.compile(r"label[^=\n]*-\s*1|int\([^)\n]*split[^)\n]*\)\s*-\s*1|range\(\s*num_classes\s*\)"),
        "risk_level": "medium",
        "why": "Global labels are cross-dataset-safe and may not match old 1-based filename assumptions.",
        "fix_hint": "Use global_label_int or build an explicit split-local remap.",
    },
]


def _iter_text_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            if path.stat().st_size > 2_000_000:
                continue
        except OSError:
            continue
        yield path


def scan_existing_experiments() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matches: list[dict[str, Any]] = []
    for component, root in SCAN_DIRS.items():
        if not root.exists():
            matches.append(
                {
                    "component": component,
                    "file_path": str(root),
                    "line_no": "",
                    "pattern_name": "missing_experiment_dir",
                    "matched_text": "",
                    "risk_level": "medium" if component == "OFG-HashNet-v1" else "low",
                    "why": "Directory was not present during readiness scan.",
                    "fix_hint": "Create or point the audit to the intended experiment directory before integration.",
                }
            )
            continue
        for path in _iter_text_files(root):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                for pattern in PATTERNS:
                    match = pattern["regex"].search(line)
                    if match:
                        matches.append(
                            {
                                "component": component,
                                "file_path": str(path),
                                "line_no": line_no,
                                "pattern_name": pattern["name"],
                                "matched_text": line.strip()[:240],
                                "risk_level": pattern["risk_level"],
                                "why": pattern["why"],
                                "fix_hint": pattern["fix_hint"],
                            }
                        )
    risk_rows = _aggregate(matches)
    write_csv(
        RESULTS_DIR / "existing_experiment_code_scan.csv",
        matches,
        ["component", "file_path", "line_no", "pattern_name", "matched_text", "risk_level", "why", "fix_hint"],
    )
    write_csv(
        RESULTS_DIR / "compatibility_risk_report.csv",
        risk_rows,
        ["component", "pattern_name", "risk_level", "count", "example_file", "example_line", "why", "fix_hint"],
    )
    return matches, risk_rows


def _aggregate(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in matches:
        grouped[(row["component"], row["pattern_name"], row["risk_level"])].append(row)
    order = {"high": 0, "medium": 1, "low": 2}
    rows: list[dict[str, Any]] = []
    for (component, pattern_name, risk_level), items in grouped.items():
        example = items[0]
        rows.append(
            {
                "component": component,
                "pattern_name": pattern_name,
                "risk_level": risk_level,
                "count": len(items),
                "example_file": example.get("file_path"),
                "example_line": example.get("line_no"),
                "why": example.get("why"),
                "fix_hint": example.get("fix_hint"),
            }
        )
    return sorted(rows, key=lambda row: (order.get(row["risk_level"], 99), row["component"], row["pattern_name"]))

