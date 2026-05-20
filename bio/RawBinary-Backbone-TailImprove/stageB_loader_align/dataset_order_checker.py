from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from embedding_loader import LoadedEmbeddingSplit


@dataclass
class AlignmentResult:
    split: str
    aligned_embeddings: np.ndarray | None
    aligned_user_ids: np.ndarray | None
    aligned_paths: np.ndarray | None
    aligned_order_ids: np.ndarray | None
    baseline_indices: np.ndarray
    new_indices: np.ndarray
    same_order_match: bool
    path_set_match: bool
    path_reordered: bool
    user_id_alignment: bool
    order_alignment: bool
    missing_paths: list[str]
    extra_paths: list[str]
    duplicate_paths: list[str]
    path_missing_warning: bool
    rows: list[dict[str, Any]]
    matched_count: int


def _canonical(path_value: str) -> str:
    text = str(path_value or "")
    if not text:
        return ""
    try:
        return str(Path(text).resolve())
    except Exception:
        return text


def _duplicate_paths(values: np.ndarray | None) -> list[str]:
    if values is None:
        return []
    seen: set[str] = set()
    duplicates: set[str] = set()
    for item in np.asarray(values).tolist():
        text = _canonical(str(item))
        if text in seen:
            duplicates.add(text)
        else:
            seen.add(text)
    return sorted(duplicates)


def align_by_path_or_index(baseline_split: LoadedEmbeddingSplit, new_split: LoadedEmbeddingSplit) -> AlignmentResult:
    baseline_paths = None if baseline_split.paths is None else np.asarray([_canonical(str(item)) for item in baseline_split.paths.tolist()], dtype=object)
    new_paths = None if new_split.paths is None else np.asarray([_canonical(str(item)) for item in new_split.paths.tolist()], dtype=object)

    same_order_match = False
    path_set_match = False
    path_reordered = False
    user_id_alignment = False
    order_alignment = False
    missing_paths: list[str] = []
    extra_paths: list[str] = []
    duplicate_paths = sorted(set(_duplicate_paths(baseline_split.paths) + _duplicate_paths(new_split.paths)))
    path_missing_warning = False

    aligned_embeddings: np.ndarray | None = None
    aligned_user_ids: np.ndarray | None = None
    aligned_paths: np.ndarray | None = None
    aligned_order_ids: np.ndarray | None = None
    rows: list[dict[str, Any]] = []

    if baseline_split.embeddings is None or new_split.embeddings is None:
        return AlignmentResult(
            split=new_split.split,
            aligned_embeddings=None,
            aligned_user_ids=None,
            aligned_paths=None,
            aligned_order_ids=None,
            baseline_indices=np.asarray([], dtype=np.int64),
            new_indices=np.asarray([], dtype=np.int64),
            same_order_match=False,
            path_set_match=False,
            path_reordered=False,
            user_id_alignment=False,
            order_alignment=False,
            missing_paths=[],
            extra_paths=[],
            duplicate_paths=duplicate_paths,
            path_missing_warning=True,
            rows=[],
            matched_count=0,
        )

    if baseline_paths is not None and new_paths is not None and baseline_paths.size == new_paths.size:
        same_order_match = bool(np.array_equal(baseline_paths, new_paths))

    if baseline_paths is not None and new_paths is not None and not duplicate_paths:
        baseline_set = set(baseline_paths.tolist())
        new_set = set(new_paths.tolist())
        path_set_match = baseline_set == new_set
        missing_paths = sorted(baseline_set - new_set)
        extra_paths = sorted(new_set - baseline_set)
        new_map = {str(path_value): idx for idx, path_value in enumerate(new_paths.tolist())}

        matched_indices: list[int] = []
        matched_new_indices: list[int] = []
        for baseline_idx, path_value in enumerate(baseline_paths.tolist()):
            new_idx = new_map.get(str(path_value))
            if new_idx is None:
                rows.append(
                    {
                        "split": new_split.split,
                        "baseline_index": int(baseline_idx),
                        "new_index": -1,
                        "baseline_path": str(path_value),
                        "new_path": "",
                        "path_match": False,
                        "baseline_user_id": str(baseline_split.user_ids[baseline_idx]) if baseline_split.user_ids is not None else "",
                        "new_user_id": "",
                        "baseline_order": int(baseline_split.order_ids[baseline_idx]) if baseline_split.order_ids is not None else -1,
                        "new_order": -1,
                        "alignment_status": "missing_in_new",
                    }
                )
                continue
            matched_indices.append(int(baseline_idx))
            matched_new_indices.append(int(new_idx))
            new_user = "" if new_split.user_ids is None else str(new_split.user_ids[new_idx])
            base_user = "" if baseline_split.user_ids is None else str(baseline_split.user_ids[baseline_idx])
            new_order = -1 if new_split.order_ids is None else int(new_split.order_ids[new_idx])
            base_order = -1 if baseline_split.order_ids is None else int(baseline_split.order_ids[baseline_idx])
            rows.append(
                {
                    "split": new_split.split,
                    "baseline_index": int(baseline_idx),
                    "new_index": int(new_idx),
                    "baseline_path": str(path_value),
                    "new_path": str(new_paths[new_idx]),
                    "path_match": bool(str(path_value) == str(new_paths[new_idx])),
                    "baseline_user_id": base_user,
                    "new_user_id": new_user,
                    "baseline_order": base_order,
                    "new_order": new_order,
                    "alignment_status": "matched" if str(path_value) == str(new_paths[new_idx]) else "reordered_match",
                }
            )

        if extra_paths:
            inverse_matched = set(matched_new_indices)
            for new_idx, new_path in enumerate(new_paths.tolist()):
                if new_idx not in inverse_matched:
                    rows.append(
                        {
                            "split": new_split.split,
                            "baseline_index": -1,
                            "new_index": int(new_idx),
                            "baseline_path": "",
                            "new_path": str(new_path),
                            "path_match": False,
                            "baseline_user_id": "",
                            "new_user_id": str(new_split.user_ids[new_idx]) if new_split.user_ids is not None else "",
                            "baseline_order": -1,
                            "new_order": int(new_split.order_ids[new_idx]) if new_split.order_ids is not None else -1,
                            "alignment_status": "extra_in_new",
                        }
                    )

        if matched_indices:
            aligned_embeddings = np.asarray(new_split.embeddings, dtype=np.float32)[matched_new_indices]
            aligned_user_ids = None if new_split.user_ids is None else np.asarray(new_split.user_ids, dtype=object)[matched_new_indices]
            aligned_paths = np.asarray([baseline_paths[idx] for idx in matched_indices], dtype=object)
            aligned_order_ids = None if new_split.order_ids is None else np.asarray(new_split.order_ids, dtype=np.int64)[matched_new_indices]
            path_reordered = bool(path_set_match and not same_order_match)
            if baseline_split.user_ids is not None and aligned_user_ids is not None:
                user_id_alignment = bool(np.array_equal(np.asarray(baseline_split.user_ids, dtype=object)[matched_indices], aligned_user_ids))
            if baseline_split.order_ids is not None and aligned_order_ids is not None:
                order_alignment = bool(np.array_equal(np.asarray(baseline_split.order_ids, dtype=np.int64)[matched_indices], aligned_order_ids))
        return AlignmentResult(
            split=new_split.split,
            aligned_embeddings=aligned_embeddings,
            aligned_user_ids=aligned_user_ids,
            aligned_paths=aligned_paths,
            aligned_order_ids=aligned_order_ids,
            baseline_indices=np.asarray(matched_indices, dtype=np.int64),
            new_indices=np.asarray(matched_new_indices, dtype=np.int64),
            same_order_match=same_order_match,
            path_set_match=path_set_match,
            path_reordered=path_reordered,
            user_id_alignment=user_id_alignment,
            order_alignment=order_alignment,
            missing_paths=missing_paths,
            extra_paths=extra_paths,
            duplicate_paths=duplicate_paths,
            path_missing_warning=False,
            rows=rows,
            matched_count=0 if aligned_embeddings is None else int(aligned_embeddings.shape[0]),
        )

    path_missing_warning = True
    matched_count = min(int(baseline_split.embeddings.shape[0]), int(new_split.embeddings.shape[0]))
    aligned_embeddings = np.asarray(new_split.embeddings, dtype=np.float32)[:matched_count]
    aligned_user_ids = None if new_split.user_ids is None else np.asarray(new_split.user_ids, dtype=object)[:matched_count]
    aligned_paths = None if new_paths is None else np.asarray(new_paths, dtype=object)[:matched_count]
    aligned_order_ids = None if new_split.order_ids is None else np.asarray(new_split.order_ids, dtype=np.int64)[:matched_count]
    for idx in range(matched_count):
        base_path = "" if baseline_paths is None else str(baseline_paths[idx])
        new_path = "" if new_paths is None else str(new_paths[idx])
        rows.append(
            {
                "split": new_split.split,
                "baseline_index": int(idx),
                "new_index": int(idx),
                "baseline_path": base_path,
                "new_path": new_path,
                "path_match": bool(base_path == new_path) if base_path and new_path else False,
                "baseline_user_id": str(baseline_split.user_ids[idx]) if baseline_split.user_ids is not None else "",
                "new_user_id": str(new_split.user_ids[idx]) if new_split.user_ids is not None else "",
                "baseline_order": int(baseline_split.order_ids[idx]) if baseline_split.order_ids is not None else -1,
                "new_order": int(new_split.order_ids[idx]) if new_split.order_ids is not None else -1,
                "alignment_status": "sequential_fallback",
            }
        )
    if baseline_split.user_ids is not None and aligned_user_ids is not None:
        user_id_alignment = bool(np.array_equal(np.asarray(baseline_split.user_ids, dtype=object)[:matched_count], aligned_user_ids))
    if baseline_split.order_ids is not None and aligned_order_ids is not None:
        order_alignment = bool(np.array_equal(np.asarray(baseline_split.order_ids, dtype=np.int64)[:matched_count], aligned_order_ids))
    return AlignmentResult(
        split=new_split.split,
        aligned_embeddings=aligned_embeddings,
        aligned_user_ids=aligned_user_ids,
        aligned_paths=aligned_paths,
        aligned_order_ids=aligned_order_ids,
        baseline_indices=np.arange(matched_count, dtype=np.int64),
        new_indices=np.arange(matched_count, dtype=np.int64),
        same_order_match=False,
        path_set_match=False,
        path_reordered=False,
        user_id_alignment=user_id_alignment,
        order_alignment=order_alignment,
        missing_paths=[],
        extra_paths=[],
        duplicate_paths=duplicate_paths,
        path_missing_warning=path_missing_warning,
        rows=rows,
        matched_count=matched_count,
    )
