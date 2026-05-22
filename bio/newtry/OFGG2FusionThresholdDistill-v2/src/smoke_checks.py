from __future__ import annotations

from typing import Any


def bool_get(payload: dict[str, Any], key: str) -> bool:
    return bool(payload.get(key, False))


def compute_ready_for_training(summary: dict[str, Any]) -> bool:
    required_true = [
        "teacher_reconstruction_pass",
        "threshold_failure_reproduced",
        "loss_smoke_pass",
        "trainer_scaffold_pass",
        "evaluator_scaffold_pass",
    ]
    required_false = [
        "final_test_used_for_training",
        "training_started",
        "checkpoint_saved",
    ]
    return all(bool_get(summary, key) for key in required_true) and all(not bool_get(summary, key) for key in required_false)


def blocking_issues(summary: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    for key in (
        "teacher_reconstruction_pass",
        "threshold_failure_reproduced",
        "loss_smoke_pass",
        "trainer_scaffold_pass",
        "evaluator_scaffold_pass",
    ):
        if not bool_get(summary, key):
            issues.append(key)
    for key in ("final_test_used_for_training", "training_started", "checkpoint_saved"):
        if bool_get(summary, key):
            issues.append(key)
    return issues

