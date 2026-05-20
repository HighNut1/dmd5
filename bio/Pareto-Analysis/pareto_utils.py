from __future__ import annotations

import math
from typing import Any

from metric_schema import METRIC_DIRECTIONS
from safety_utils import is_nan


EPS = 1e-15


def dominates(
    point_a: dict[str, Any],
    point_b: dict[str, Any],
    metrics: list[str],
    directions: dict[str, str],
) -> bool:
    strictly_better = False
    for metric in metrics:
        value_a = point_a.get(metric, math.nan)
        value_b = point_b.get(metric, math.nan)
        if is_nan(value_a) or is_nan(value_b):
            return False
        direction = directions[metric]
        if direction == "min":
            if value_a > value_b + EPS:
                return False
            if value_a < value_b - EPS:
                strictly_better = True
        elif direction == "max":
            if value_a < value_b - EPS:
                return False
            if value_a > value_b + EPS:
                strictly_better = True
        else:
            raise ValueError(f"Unsupported direction for {metric}: {direction}")
    return strictly_better


def _metric_reason(
    dominator: dict[str, Any],
    dominated: dict[str, Any],
    metrics: list[str],
    directions: dict[str, str],
) -> str:
    details: list[str] = []
    for metric in metrics:
        value_a = dominator[metric]
        value_b = dominated[metric]
        if abs(value_a - value_b) <= EPS:
            details.append(f"{metric} ties at {value_a:.6f}")
            continue
        if directions[metric] == "min":
            details.append(f"{metric} {value_a:.6f} < {value_b:.6f}")
        else:
            details.append(f"{metric} {value_a:.6f} > {value_b:.6f}")
    return "; ".join(details)


def is_dominated(
    point: dict[str, Any],
    others: list[dict[str, Any]],
    metrics: list[str],
    directions: dict[str, str],
) -> tuple[bool, list[str], str]:
    dominators: list[str] = []
    reasons: list[str] = []
    for other in others:
        if other["method_id"] == point["method_id"]:
            continue
        if dominates(other, point, metrics, directions):
            dominators.append(other["method_id"])
            reasons.append(_metric_reason(other, point, metrics, directions))
    return bool(dominators), dominators, reasons[0] if reasons else ""


def build_pareto_table(
    rows: list[dict[str, Any]],
    plot_name: str,
    metrics: list[str],
    directions: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    directions = directions or METRIC_DIRECTIONS
    valid_rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for row in rows:
        missing_metrics = [metric for metric in metrics if is_nan(row.get(metric, math.nan))]
        if missing_metrics:
            skipped = dict(row)
            skipped.update(
                {
                    "plot_name": plot_name,
                    "x_metric": metrics[0],
                    "y_metric": metrics[1],
                    "is_pareto_frontier": False,
                    "dominated_by": "",
                    "dominance_reason": "",
                    "skipped_due_to_missing_metric": "|".join(missing_metrics),
                }
            )
            results.append(skipped)
        else:
            valid_rows.append(row)

    for row in valid_rows:
        dominated, dominators, reason = is_dominated(row, valid_rows, metrics, directions)
        annotated = dict(row)
        annotated.update(
            {
                "plot_name": plot_name,
                "x_metric": metrics[0],
                "y_metric": metrics[1],
                "is_pareto_frontier": not dominated,
                "dominated_by": "|".join(dominators),
                "dominance_reason": reason,
                "skipped_due_to_missing_metric": "",
            }
        )
        results.append(annotated)

    results.sort(key=lambda item: item["method_id"])
    return results


def frontier_ids(table: list[dict[str, Any]]) -> list[str]:
    return [
        row["method_id"]
        for row in table
        if row.get("is_pareto_frontier") and not row.get("skipped_due_to_missing_metric")
    ]


def frontier_rows(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in table
        if row.get("is_pareto_frontier") and not row.get("skipped_due_to_missing_metric")
    ]

