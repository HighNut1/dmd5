"""Build the no-tuning policy for future fresh validation."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, now_iso, write_json, write_text


FORBIDDEN = [
    "changing candidate",
    "changing H2/H3/B2",
    "changing q_bits",
    "changing z_norm",
    "changing T11",
    "changing target FAR",
    "changing cohort",
    "changing split after seeing results",
    "excluding bad samples post-hoc",
    "adding new metrics only after failure",
    "claiming deploy-ready without fresh validation",
]


ALLOWED = [
    "running the frozen harness",
    "reporting failures",
    "adding citations",
    "drawing figures",
    "improving prose",
    "collecting new external data before evaluation",
    "creating a new pre-registered protocol before seeing results",
]


def run() -> dict[str, Any]:
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "policy_written": True,
        "forbidden": FORBIDDEN,
        "allowed": ALLOWED,
        "lock_booleans": {
            "no_new_candidate": True,
            "no_new_threshold": True,
            "no_z_norm_change": True,
            "no_final_or_fresh_tuning": True,
        },
    }
    write_json(ROOT / "results/no_tuning_policy.json", payload)
    md = f"""# No-Tuning Policy

This policy is frozen before any future fresh validation.

## Forbidden

{markdown_table(["Forbidden action"], [(x,) for x in FORBIDDEN])}

## Allowed

{markdown_table(["Allowed action"], [(x,) for x in ALLOWED])}
"""
    write_text(ROOT / "reports/no_tuning_policy.md", md)
    return payload
