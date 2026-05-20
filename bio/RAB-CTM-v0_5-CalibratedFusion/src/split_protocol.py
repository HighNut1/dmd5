from __future__ import annotations

from typing import Any

import numpy as np

from .reporting import ROOT, write_csv, write_json


def _deterministic_groups(rows: list[dict[str, Any]], seed: int = 20260519) -> list[str]:
    groups = sorted({str(row["finger_a"]) for row in rows} | {str(row["finger_b"]) for row in rows})
    rng = np.random.default_rng(seed)
    shuffled = groups[:]
    rng.shuffle(shuffled)
    return shuffled


def build_protocol_a(rows: list[dict[str, Any]], seed: int = 20260519) -> dict[str, str]:
    groups = _deterministic_groups(rows, seed)
    n = len(groups)
    n_cal = max(1, int(round(n * 0.6)))
    n_val = max(1, int(round(n * 0.2)))
    cal = set(groups[:n_cal])
    val = set(groups[n_cal : n_cal + n_val])
    test = set(groups[n_cal + n_val :])
    if not test:
        test = {groups[-1]}
        cal.discard(groups[-1])
    mapping: dict[str, str] = {}
    for group in cal:
        mapping[group] = "calibration"
    for group in val:
        mapping[group] = "validation"
    for group in test:
        mapping[group] = "test"
    return mapping


def assign_pair_split(row: dict[str, Any], group_to_split: dict[str, str]) -> str:
    a = group_to_split.get(str(row["finger_a"]), "missing")
    b = group_to_split.get(str(row["finger_b"]), "missing")
    return a if a == b else "excluded_cross_split"


def apply_split(rows: list[dict[str, Any]], mapping: dict[str, str], protocol_name: str, fold_id: int | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        split = assign_pair_split(row, mapping)
        cloned = dict(row)
        cloned["split_protocol"] = protocol_name
        cloned["fold_id"] = "" if fold_id is None else int(fold_id)
        cloned["source_split"] = split
        out.append(cloned)
    return out


def build_cv_splits(rows: list[dict[str, Any]], seed: int = 20260519) -> list[dict[str, str]]:
    groups = _deterministic_groups(rows, seed)
    if len(groups) < 15:
        # Repeated group split fallback keeps the no-overlap invariant.
        return [build_protocol_a(rows, seed + rep) for rep in range(5)]
    folds = [groups[i::5] for i in range(5)]
    mappings: list[dict[str, str]] = []
    for fold_idx in range(5):
        test = set(folds[fold_idx])
        remaining = [g for g in groups if g not in test]
        n_cal = max(1, int(round(len(remaining) * 0.75)))
        cal = set(remaining[:n_cal])
        val = set(remaining[n_cal:])
        mapping: dict[str, str] = {}
        for group in cal:
            mapping[group] = "calibration"
        for group in val:
            mapping[group] = "validation"
        for group in test:
            mapping[group] = "test"
        mappings.append(mapping)
    return mappings


def split_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        split = str(row["source_split"])
        item = counts.setdefault(split, {"pairs": 0, "genuine": 0, "impostor": 0})
        item["pairs"] += 1
        if int(row["is_genuine"]):
            item["genuine"] += 1
        else:
            item["impostor"] += 1
    return counts


def run_split_protocol(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("split_seed", 20260519))
    mapping_a = build_protocol_a(rows, seed)
    protocol_a_rows = apply_split(rows, mapping_a, "protocol_A_group_holdout")
    cv_mappings = build_cv_splits(rows, seed)
    assignment_rows: list[dict[str, Any]] = []
    for row in protocol_a_rows:
        assignment_rows.append(
            {
                "pair_id": row["pair_id"],
                "finger_a": row["finger_a"],
                "finger_b": row["finger_b"],
                "is_genuine": row["is_genuine"],
                "split_protocol": row["split_protocol"],
                "fold_id": row["fold_id"],
                "source_split": row["source_split"],
            }
        )
    for fold_id, mapping in enumerate(cv_mappings):
        for row in apply_split(rows, mapping, "protocol_B_5fold_group_cv", fold_id):
            assignment_rows.append(
                {
                    "pair_id": row["pair_id"],
                    "finger_a": row["finger_a"],
                    "finger_b": row["finger_b"],
                    "is_genuine": row["is_genuine"],
                    "split_protocol": row["split_protocol"],
                    "fold_id": row["fold_id"],
                    "source_split": row["source_split"],
                }
            )
    leakage = False
    for split_name in ["calibration", "validation", "test"]:
        users = {g for g, split in mapping_a.items() if split == split_name}
        for other_name in ["calibration", "validation", "test"]:
            if other_name <= split_name:
                continue
            other = {g for g, split in mapping_a.items() if split == other_name}
            if users & other:
                leakage = True
    audit = {
        "protocol_A": {
            "group_to_split": mapping_a,
            "counts": split_counts(protocol_a_rows),
            "test_leakage_detected": leakage,
            "pair_random_split_used": False,
        },
        "protocol_B": {
            "num_folds": len(cv_mappings),
            "fallback_used": len(_deterministic_groups(rows, seed)) < 15,
            "fold_counts": [split_counts(apply_split(rows, mapping, "protocol_B_5fold_group_cv", idx)) for idx, mapping in enumerate(cv_mappings)],
        },
        "rules": {
            "same_finger_never_crosses_splits": True,
            "cross_split_impostor_pairs_excluded": True,
            "calibration_selects_regions": True,
            "test_selects_regions": False,
        },
    }
    write_json(ROOT / "results" / "split_protocol_audit.json", audit)
    write_csv(ROOT / "results" / "pair_split_assignments.csv", assignment_rows)
    return {"protocol_A_rows": protocol_a_rows, "cv_mappings": cv_mappings, "audit": audit}

