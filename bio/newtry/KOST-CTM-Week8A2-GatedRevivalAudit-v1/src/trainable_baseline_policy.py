"""Build trainable baseline policy."""

from __future__ import annotations

from typing import Any

from . import AUX, ROOT, file_record, write_json, write_text


def run(resources: dict[str, Any], p1_policy: dict[str, Any]) -> dict[str, Any]:
    a2_path = AUX / "checkpoints/A2_local_guided_global_epoch1.5.pth"
    payload = {
        "accepted_trainable_baseline": "A2_local_guided_global_epoch1.5.pth",
        "accepted_trainable_baseline_path": str(a2_path),
        "accepted_trainable_baseline_record": file_record(a2_path, "closest recoverable trainable baseline", True),
        "A2_is_P1_equivalent": False,
        "A2_not_P1_equivalent": True,
        "alternative_baseline": "rebuild strong global baseline",
        "baseline_must_support": ["load checkpoint", "train/resume", "export 1024-d prebinary", "connect to KOST-KG", "evaluate DB1 dev/diagnostic"],
        "future_improvements_must_report": ["vs trainable baseline", "vs P1 frozen anchor"],
        "P1_usage": "comparison only; not initialization",
        "training_run": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "policies/trainable_baseline_policy.json", payload)
    lines = [
        "# Trainable Baseline Policy",
        "",
        "- accepted trainable baseline: A2_local_guided_global_epoch1.5.pth",
        "- A2 equals P1: false",
        "- A2 is not P1-equivalent and must be reported with gaps.",
        "- alternative baseline: rebuild strong global baseline",
        "- required capabilities: load checkpoint; train/resume; export 1024-d prebinary; connect to KOST-KG; evaluate DB1 dev/diagnostic",
        "- future reporting: compare vs trainable baseline and vs P1 frozen anchor",
        "- DB2 access: false",
    ]
    write_text(ROOT / "reports/trainable_baseline_policy.md", "\n".join(lines) + "\n")
    return payload
