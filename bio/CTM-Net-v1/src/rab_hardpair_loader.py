"""Optional RAB hard-pair source discovery and parsing.

RAB is treated only as an optional source of hard pair metadata. This module
does not make RAB part of the CTM-Net-v1 deployment structure.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .model_loader import resolve_path


BLOCK_SCORE_RE = re.compile(r"^block_(\d+)_score$")


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _as_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return None


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def _extract_rab_threshold(bootstrap_summary: Optional[Dict[str, Any]]) -> Optional[float]:
    if not bootstrap_summary:
        return None
    best = bootstrap_summary.get("best", {})
    consensus = best.get("consensus_config", {}) if isinstance(best, dict) else {}
    return _as_float(consensus.get("threshold"))


def _minimal_pair(row: Dict[str, str], source: str, extra: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "source": source,
        "pair_id": row.get("pair_id"),
        "sample_a": row.get("sample_a"),
        "sample_b": row.get("sample_b"),
        "finger_a": row.get("finger_a"),
        "finger_b": row.get("finger_b"),
        "is_genuine": _as_bool(row.get("is_genuine")),
        "final_d4_score": _as_float(row.get("final_d4_score")),
        "rab_v0_best_multi_region_score": _as_float(row.get("rab_v0_best_multi_region_score")),
    }
    payload.update(extra)
    return payload


def _append_example(bucket: List[Dict[str, Any]], row: Dict[str, str], source: str, limit: int, extra: Dict[str, Any]) -> None:
    if len(bucket) < limit:
        bucket.append(_minimal_pair(row, source, extra))


def discover_and_load_hardpair_bank(config: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Load optional pair-level scores and derive hard-pair metadata."""

    project_root = Path(config["project_root"]).resolve()
    rab_cfg = config.get("rab", {})
    fallback_log: List[str] = []

    pair_scores_path = resolve_path(rab_cfg.get("optional_pair_scores_csv"), project_root)
    audit_path = resolve_path(rab_cfg.get("pair_level_score_audit_json"), project_root)
    nested_path = resolve_path(rab_cfg.get("nested_cv_alignment_summary_json"), project_root)
    bootstrap_path = resolve_path(rab_cfg.get("bootstrap_alignment_summary_json"), project_root)

    input_files = []
    for label, path in [
        ("pair_level_scores", pair_scores_path),
        ("pair_level_score_audit", audit_path),
        ("nested_cv_alignment_summary", nested_path),
        ("bootstrap_alignment_summary", bootstrap_path),
    ]:
        input_files.append(
            {
                "source": str(path) if path else None,
                "label": label,
                "path": str(path) if path else None,
                "exists": bool(path and path.exists()),
            }
        )

    pair_audit = _read_json(audit_path) if audit_path and audit_path.exists() else None
    nested_summary = _read_json(nested_path) if nested_path and nested_path.exists() else None
    bootstrap_summary = _read_json(bootstrap_path) if bootstrap_path and bootstrap_path.exists() else None

    final_d4_threshold = _as_float(pair_audit.get("final_d4_recomputed_threshold")) if pair_audit else None
    rab_threshold = _extract_rab_threshold(bootstrap_summary)

    if pair_scores_path is None or not pair_scores_path.exists():
        fallback_log.append(f"RAB pair score CSV unavailable: {pair_scores_path}")
        return (
            {
                "source": str(pair_scores_path) if pair_scores_path else None,
                "available": False,
                "input_files": input_files,
                "metadata": {
                    "final_d4_threshold": final_d4_threshold,
                    "rab_threshold": rab_threshold,
                    "nested_cv_loaded": nested_summary is not None,
                    "bootstrap_loaded": bootstrap_summary is not None,
                },
                "buckets": _empty_buckets(),
            },
            fallback_log,
        )

    max_examples = int(rab_cfg.get("max_example_pairs_per_bucket", 25))
    region_range_min = float(rab_cfg.get("region_disagreement_min_range", 0.28))
    global_block_min = float(rab_cfg.get("global_block_disagreement_min_abs", 0.24))

    buckets = _empty_buckets()
    counts = {key: 0 for key in buckets}
    total_pairs = 0
    num_genuine = 0
    num_impostor = 0
    missing_rab_threshold = rab_threshold is None

    with pair_scores_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        block_fields = sorted(
            [name for name in fieldnames if BLOCK_SCORE_RE.match(name)],
            key=lambda name: int(BLOCK_SCORE_RE.match(name).group(1)),  # type: ignore[union-attr]
        )
        for row in reader:
            total_pairs += 1
            is_genuine = _as_bool(row.get("is_genuine"))
            if is_genuine:
                num_genuine += 1
            else:
                num_impostor += 1

            final_accept = _as_bool(row.get("final_d4_pred_at_baseline_threshold"))
            final_score = _as_float(row.get("final_d4_score"))
            rab_score = _as_float(row.get("rab_v0_best_multi_region_score"))
            rab_accept = None if rab_score is None or rab_threshold is None else rab_score <= rab_threshold
            block_scores = [_as_float(row.get(name)) for name in block_fields]
            block_scores = [score for score in block_scores if score is not None]
            block_range = max(block_scores) - min(block_scores) if block_scores else None
            global_block_max_abs = (
                max(abs(score - final_score) for score in block_scores)
                if block_scores and final_score is not None
                else None
            )

            extra = {
                "final_d4_accept": final_accept,
                "rab_accept_at_consensus_threshold": rab_accept,
                "block_score_range": block_range,
                "global_block_max_abs_delta": global_block_max_abs,
            }

            if is_genuine is False and final_accept is True:
                counts["final_d4_false_accept_pairs"] += 1
                _append_example(
                    buckets["final_d4_false_accept_pairs"],
                    row,
                    str(pair_scores_path),
                    max_examples,
                    extra,
                )
                if rab_accept is False:
                    counts["rab_corrected_fa_pairs"] += 1
                    _append_example(
                        buckets["rab_corrected_fa_pairs"],
                        row,
                        str(pair_scores_path),
                        max_examples,
                        extra,
                    )

            if is_genuine is True and final_accept is False:
                counts["final_d4_false_reject_pairs"] += 1
                _append_example(
                    buckets["final_d4_false_reject_pairs"],
                    row,
                    str(pair_scores_path),
                    max_examples,
                    extra,
                )

            if is_genuine is False and final_accept is False and rab_accept is True:
                counts["rab_new_fa_pairs"] += 1
                _append_example(
                    buckets["rab_new_fa_pairs"],
                    row,
                    str(pair_scores_path),
                    max_examples,
                    extra,
                )

            if block_range is not None and block_range >= region_range_min:
                counts["region_disagreement_pairs"] += 1
                _append_example(
                    buckets["region_disagreement_pairs"],
                    row,
                    str(pair_scores_path),
                    max_examples,
                    extra,
                )

            if global_block_max_abs is not None and global_block_max_abs >= global_block_min:
                counts["global_block_disagreement_pairs"] += 1
                _append_example(
                    buckets["global_block_disagreement_pairs"],
                    row,
                    str(pair_scores_path),
                    max_examples,
                    extra,
                )

    if missing_rab_threshold:
        fallback_log.append("RAB consensus threshold unavailable; corrected_FA/new_FA buckets cannot be fully derived.")

    return (
        {
            "source": str(pair_scores_path),
            "available": True,
            "input_files": input_files,
            "metadata": {
                "total_pairs": total_pairs,
                "num_genuine": num_genuine,
                "num_impostor": num_impostor,
                "final_d4_threshold": final_d4_threshold,
                "final_d4_threshold_source": str(audit_path) if final_d4_threshold is not None else None,
                "rab_threshold": rab_threshold,
                "rab_threshold_source": str(bootstrap_path) if rab_threshold is not None else None,
                "nested_cv_loaded": nested_summary is not None,
                "bootstrap_loaded": bootstrap_summary is not None,
                "region_disagreement_min_range": region_range_min,
                "global_block_disagreement_min_abs": global_block_min,
            },
            "counts": counts,
            "buckets": buckets,
        },
        fallback_log,
    )


def _empty_buckets() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "final_d4_false_accept_pairs": [],
        "final_d4_false_reject_pairs": [],
        "rab_corrected_fa_pairs": [],
        "rab_new_fa_pairs": [],
        "region_disagreement_pairs": [],
        "global_block_disagreement_pairs": [],
    }
