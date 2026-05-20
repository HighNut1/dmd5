from __future__ import annotations

from typing import Any


def build_hard_negative_pool(*args, **kwargs) -> dict[str, Any]:
    _ = args, kwargs
    return {
        "pool": {},
        "num_users_with_hard_pool": 0,
        "topk": 10,
        "hard_negative_distance_mean": None,
        "hard_negative_distance_p5": None,
        "random_negative_distance_mean": None,
        "random_negative_distance_p5": None,
        "notes": "hard negative is disabled in stageB_refine_tail default configuration",
    }


def hard_negative_report_row(group_name: str, hard_negative_enabled: bool, hard_negative_prob: float, pool_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "group_name": str(group_name),
        "hard_negative_enabled": bool(hard_negative_enabled),
        "topk": int(pool_summary.get("topk", 10)),
        "hard_negative_prob": float(hard_negative_prob),
        "num_users_with_hard_pool": int(pool_summary.get("num_users_with_hard_pool", 0)),
        "hard_negative_distance_mean": pool_summary.get("hard_negative_distance_mean"),
        "hard_negative_distance_p5": pool_summary.get("hard_negative_distance_p5"),
        "random_negative_distance_mean": pool_summary.get("random_negative_distance_mean"),
        "random_negative_distance_p5": pool_summary.get("random_negative_distance_p5"),
        "notes": str(pool_summary.get("notes", "")),
    }
