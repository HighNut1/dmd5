from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import RESULTS_DIR, write_json


PHASE0B_DIR = RESULTS_DIR / "phase0b"
DEV_PAIR_CSV = PHASE0B_DIR / "student_teacher_dev_pairs.csv"
K_VALUES = (64, 128, 256)


def read_dev_pairs(path: Path = DEV_PAIR_CSV) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["label"] = int(row["label"])
        row["left_index"] = int(row["left_index"])
        row["right_index"] = int(row["right_index"])
        for key in ("teacher_fusion_score", "student_soft_selected_score", "student_hard_selected_score"):
            row[key] = float(row[key])
    return rows


def add_percentiles(rows: list[dict[str, Any]]) -> None:
    teacher = np.asarray([float(row["teacher_fusion_score"]) for row in rows], dtype=np.float64)
    student = np.asarray([float(row["student_soft_selected_score"]) for row in rows], dtype=np.float64)
    for key, values, out_key in (
        ("teacher", teacher, "teacher_tail_percentile"),
        ("student", student, "student_tail_percentile"),
    ):
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(values.size, dtype=np.float64)
        ranks[order] = np.arange(values.size, dtype=np.float64)
        denom = max(1.0, float(values.size - 1))
        for idx, row in enumerate(rows):
            row[out_key] = float(ranks[idx] / denom)


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return (values - float(np.mean(values))) / max(float(np.std(values)), 1e-8)


def take_ranked(
    rows: list[dict[str, Any]],
    *,
    source: str,
    sort_key: str,
    reverse: bool,
    k: int,
    label: int | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    pool = [row for row in rows if label is None or int(row["label"]) == int(label)]
    pool = sorted(pool, key=lambda row: float(row[sort_key]), reverse=bool(reverse))
    return [(rank + 1, row) for rank, row in enumerate(pool[: int(k)])]


def build_manifest(rows: list[dict[str, Any]], k: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    teacher = np.asarray([float(row["teacher_fusion_score"]) for row in rows], dtype=np.float64)
    student = np.asarray([float(row["student_soft_selected_score"]) for row in rows], dtype=np.float64)
    residual = np.abs(zscore(student) - zscore(teacher))
    for idx, row in enumerate(rows):
        row["teacher_student_residual"] = float(residual[idx])
    genuine_teacher_p95 = float(np.percentile(teacher[labels == 1], 95))
    genuine_teacher_p99 = float(np.percentile(teacher[labels == 1], 99))
    impostor_teacher_p1 = float(np.percentile(teacher[labels == 0], 1))
    impostor_teacher_p5 = float(np.percentile(teacher[labels == 0], 5))
    selected: dict[str, dict[str, Any]] = {}
    source_counts: dict[str, int] = defaultdict(int)
    source_pair_ids: dict[str, set[str]] = defaultdict(set)

    def add(source: str, ranked: list[tuple[int, dict[str, Any]]]) -> None:
        for rank, row in ranked:
            pair_id = str(row["pair_id"])
            if pair_id not in selected:
                selected[pair_id] = dict(row)
                selected[pair_id]["hard_sources"] = []
                selected[pair_id]["hard_ranks"] = []
            selected[pair_id]["hard_sources"].append(source)
            selected[pair_id]["hard_ranks"].append(int(rank))
            source_counts[source] += 1
            source_pair_ids[source].add(pair_id)

    add("teacher_tail_hard_genuine", take_ranked(rows, source="teacher_tail_hard_genuine", sort_key="teacher_fusion_score", reverse=True, k=k, label=1))
    add("teacher_tail_hard_impostor", take_ranked(rows, source="teacher_tail_hard_impostor", sort_key="teacher_fusion_score", reverse=False, k=k, label=0))
    add("student_tail_hard_genuine", take_ranked(rows, source="student_tail_hard_genuine", sort_key="student_soft_selected_score", reverse=True, k=k, label=1))
    add("student_tail_hard_impostor", take_ranked(rows, source="student_tail_hard_impostor", sort_key="student_soft_selected_score", reverse=False, k=k, label=0))
    add("teacher_student_residual_hard", take_ranked(rows, source="teacher_student_residual_hard", sort_key="teacher_student_residual", reverse=True, k=k, label=None))
    near_rows = [
        row
        for row in rows
        if (int(row["label"]) == 1 and float(row["teacher_fusion_score"]) >= genuine_teacher_p95)
        or (int(row["label"]) == 0 and float(row["teacher_fusion_score"]) <= impostor_teacher_p5)
    ]
    near_rows = sorted(
        near_rows,
        key=lambda row: (
            abs(float(row["teacher_fusion_score"]) - (genuine_teacher_p99 if int(row["label"]) == 1 else impostor_teacher_p1))
        ),
    )
    add("near_dev_boundary_pairs", [(rank + 1, row) for rank, row in enumerate(near_rows[: 2 * int(k)])])

    manifest: list[dict[str, Any]] = []
    for pair_id in sorted(selected.keys()):
        row = selected[pair_id]
        manifest.append(
            {
                "pair_id": row["pair_id"],
                "split": row["split"],
                "left_index": int(row["left_index"]),
                "right_index": int(row["right_index"]),
                "label": int(row["label"]),
                "enroll_id": row["enroll_id"],
                "probe_id": row["probe_id"],
                "finger_id_enroll": row["finger_id_enroll"],
                "finger_id_probe": row["finger_id_probe"],
                "hard_source": "|".join(row["hard_sources"]),
                "hard_rank": min(int(item) for item in row["hard_ranks"]),
                "teacher_fusion_score": float(row["teacher_fusion_score"]),
                "student_soft_selected_score": float(row["student_soft_selected_score"]),
                "student_hard_selected_score": float(row["student_hard_selected_score"]),
                "teacher_tail_percentile": float(row["teacher_tail_percentile"]),
                "student_tail_percentile": float(row["student_tail_percentile"]),
                "teacher_student_residual": float(row["teacher_student_residual"]),
            }
        )
    overlaps: dict[str, int] = {}
    names = sorted(source_pair_ids.keys())
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlaps[f"{left}__x__{right}"] = int(len(source_pair_ids[left] & source_pair_ids[right]))
    report = {
        "k": int(k),
        "num_rows": int(len(manifest)),
        "num_hard_genuine": int(sum(1 for row in manifest if int(row["label"]) == 1)),
        "num_hard_impostor": int(sum(1 for row in manifest if int(row["label"]) == 0)),
        "num_teacher_tail_hard_genuine": int(source_counts["teacher_tail_hard_genuine"]),
        "num_teacher_tail_hard_impostor": int(source_counts["teacher_tail_hard_impostor"]),
        "num_student_tail_hard_genuine": int(source_counts["student_tail_hard_genuine"]),
        "num_student_tail_hard_impostor": int(source_counts["student_tail_hard_impostor"]),
        "num_residual_hard": int(source_counts["teacher_student_residual_hard"]),
        "num_near_dev_boundary_pairs": int(source_counts["near_dev_boundary_pairs"]),
        "source_counts": dict(source_counts),
        "overlap_between_hard_sources": overlaps,
        "development_boundaries": {
            "genuine_teacher_p95": genuine_teacher_p95,
            "genuine_teacher_p99": genuine_teacher_p99,
            "impostor_teacher_p1": impostor_teacher_p1,
            "impostor_teacher_p5": impostor_teacher_p5,
        },
        "contains_teacher_tail": bool(
            source_counts["teacher_tail_hard_genuine"] > 0 and source_counts["teacher_tail_hard_impostor"] > 0
        ),
        "contains_student_tail": bool(
            source_counts["student_tail_hard_genuine"] > 0 and source_counts["student_tail_hard_impostor"] > 0
        ),
        "final_test_used": False,
    }
    return manifest, report


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(str(key))
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def run_hard_pair_mining(*, k_values: tuple[int, ...] = K_VALUES, force: bool = False) -> dict[str, Any]:
    PHASE0B_DIR.mkdir(parents=True, exist_ok=True)
    report_path = PHASE0B_DIR / "hard_pair_mining_report.json"
    if report_path.exists() and not force:
        return json.loads(report_path.read_text(encoding="utf-8"))
    rows = read_dev_pairs()
    add_percentiles(rows)
    by_k: dict[str, Any] = {}
    for k in k_values:
        manifest, k_report = build_manifest(rows, int(k))
        write_manifest(PHASE0B_DIR / f"hard_pairs_k{int(k)}.csv", manifest)
        by_k[f"k{int(k)}"] = k_report
    k128 = by_k.get("k128", {})
    hard_pair_mining_pass = bool(
        int(k128.get("num_hard_genuine", 0)) >= 64
        and int(k128.get("num_hard_impostor", 0)) >= 64
        and bool(k128.get("contains_teacher_tail"))
        and bool(k128.get("contains_student_tail"))
        and not bool(k128.get("final_test_used"))
    )
    report = {
        "by_k": by_k,
        "hard_pair_mining_pass": hard_pair_mining_pass,
        "final_test_used": False,
    }
    write_json(report_path, report)
    return report

