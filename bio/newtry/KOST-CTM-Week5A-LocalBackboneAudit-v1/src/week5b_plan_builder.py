"""Build Week5B plan and Codex prompt draft."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json, write_text


def run() -> dict[str, Any]:
    ranking = read_json(ROOT / "results/architecture_option_ranking.json")
    selected = ranking.get("top_recommendation", "Backbone-DG-KOST")
    if selected == "Backbone-DG-KOST":
        summary = (
            "Week5B should pre-register a domain-robust upstream training/smoke protocol: "
            "use current-protocol data plus DB1 diagnostic data only, keep DB2 untouched, export continuous vectors, "
            "then verify whether KOST-KG can wrap the new representation."
        )
        prompt = """You are on /root/autodl-tmp/cui/bio. Implement Week5B Backbone-DG-KOST pre-registration and smoke prototype only. Do not train full models yet, do not read/evaluate DB2, do not modify old results. Audit RawBinary/BQCT/CTM-Net training scripts, define a DB1-development-only protocol, implement smoke data loader/export shape checks, and produce a frozen Week5C training plan with DB2 untouched."""
    elif selected == "AuxLocal-KOST":
        summary = "Week5B should smoke-test Auxiliary local branch export and KOST token wrapping, no full training."
        prompt = "Implement Week5B AuxLocal-KOST smoke prototype only; no DB2, no training, no old edits."
    elif selected == "RAB-KOST-v2":
        summary = "Week5B should redesign RAB stability first, not freeze a candidate."
        prompt = "Implement Week5B RAB-KOST-v2 stability audit and smoke prototype only; no DB2."
    else:
        summary = "Week5B should pivot to failure-aware paper plan."
        prompt = "Implement Week5B failure-aware manuscript pivot plan."
    plan = f"""# Week5B Selected Architecture Plan

Selected direction: `{selected}`

Why:

- Week4A/Week4B ruled out lightweight score/dim/block-token rescue.
- DB1 failure is clean and cannot be hidden.
- DB2 remains untouched and must stay a future confirm set.

Next implementation summary:

{summary}

Guardrails:

- No DB2 access.
- No deploy-ready claim.
- No old-result modification.
- Any training must be separately pre-registered before execution.
"""
    write_text(ROOT / "plans/week5b_selected_architecture_plan.md", plan)
    write_text(ROOT / "plans/week5b_codex_prompt_draft.txt", prompt + "\n")
    payload = {"selected_direction": selected, "plan_path": "plans/week5b_selected_architecture_plan.md", "codex_prompt_draft_path": "plans/week5b_codex_prompt_draft.txt", "DB2_accessed": False}
    write_json(ROOT / "results/week5b_plan.json", payload)
    return payload
