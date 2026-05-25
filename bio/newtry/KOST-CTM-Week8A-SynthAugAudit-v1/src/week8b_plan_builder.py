"""Build Week8B synth-augmentation micro-pilot plan when feasible."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_text


def run(decision_hint: dict[str, Any] | None = None) -> dict[str, Any]:
    feasible = bool(decision_hint and decision_hint.get("synth_aug_feasible"))
    if feasible:
        text = """# Week8B Synth-Aug Micro-Pilot Plan

Status: feasible local synthetic/enhancement asset found.

Pre-registered plan:
- Rebuild or use the recoverable global baseline; do not continue RMDG current family.
- Use current train + DB1 calibration/validation only.
- Add a capped synthetic augmentation arm with fixed synthetic:real ratio.
- Export one 1024-d prebinary vector only.
- Keep KOST-KG wrapper unchanged.
- Fit thresholds on dev only.
- DB1 final diagnostic only.
- DB2 untouched until a separate manual frozen confirm gate.
"""
    else:
        text = """# Week8B Synth-Aug Micro-Pilot Plan

Status: not opened by Week8A.

Reason: no local synthetic augmentation asset passed license, modality, compute, gate, and sample-smoke feasibility.
"""
    path = ROOT / "week8b_plan/week8b_synth_aug_plan.md"
    write_text(path, text)
    prompt = """You are on AutoDL at /root/autodl-tmp/cui/bio. Continue only if Week8A synth_aug_feasible=true. Keep DB2 untouched, rebuild/use recoverable global baseline, run a capped dev-only synth augmentation micro-pilot, export single 1024-d prebinary vectors, and keep KOST-KG unchanged.
"""
    write_text(ROOT / "week8b_plan/week8b_codex_prompt_draft.txt", prompt)
    return {"week8b_plan": str(path.relative_to(ROOT)), "written": True}
