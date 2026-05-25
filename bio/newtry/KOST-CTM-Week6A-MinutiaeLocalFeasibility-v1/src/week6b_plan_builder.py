"""Build a Week6B plan from the Week6A decision."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_text


def run(config: dict[str, Any], decision: dict[str, Any]) -> dict[str, str]:
    if decision.get("local_descriptor_potential"):
        title = "Week6B ProtectedLocal-KOST Prototype Plan"
        body = f"""# {title}

Objective: prototype a protected local descriptor route using DB1 calibration/validation only.

Frozen development inputs:
- selected local score: {decision.get("best_local_score_by_dev")}
- candidate families: bag-of-local-descriptor vector to KOST, graph histogram vector to KOST-KG
- DB2 status: untouched

Steps:
1. Freeze DB1 dev-only preprocessing and local descriptor parameters from Week6A.
2. Build protected pooled local vectors with keyed orthogonal transforms.
3. Run DB1 dev-only calibration/validation threshold transfer checks.
4. Keep DB1 final diagnostic as audit-only.
5. Prepare a separate DB2 guardrail review before any confirm run.

No DB2 evaluation or candidate submission is part of this plan.
"""
        prompt = """Implement Week6B ProtectedLocal-KOST prototype using only Week6A frozen DB1 dev settings. Do not touch DB2, do not train, and keep DB1 final diagnostic-only."""
    elif decision.get("minutiae_tooling_blocked"):
        title = "Week6B Local Tool Setup Plan"
        body = f"""# {title}

Objective: repair local minutiae/descriptor tooling before any protected prototype.

Steps:
1. Ask the user to confirm local license/usage status for any NBIS or SourceAFIS installation.
2. Create configs/manual_local_tool_confirmation.json only after confirmation.
3. Re-run Week6A with external tools enabled only for confirmed local tools.
4. Compare MINDTCT/SourceAFIS-derived local signal against the OpenCV fallback.

No downloads, DB2 access, training, or candidate generation are included.
"""
        prompt = """Prepare a manual-gated Week6B local minutiae tool integration run. Use only locally available and user-confirmed tools; do not download or evaluate DB2."""
    else:
        title = "Week6B Pivot / Failure-Aware Plan"
        body = f"""# {title}

Objective: stop small global/local descriptor repairs and pivot to a more substantive line.

Rationale:
- best local score by dev: {decision.get("best_local_score_by_dev")}
- local_descriptor_potential: {decision.get("local_descriptor_potential")}

Recommended branch:
1. Treat Week6A as evidence that handcrafted local descriptors are not sufficient under DB1 diagnostic shift.
2. Move toward a new backbone/local-supervised training plan, or write a failure-aware paper section.
3. Keep KOST-KG as the protection layer and avoid threshold-only repairs.

DB2 remains untouched.
"""
        prompt = """Draft the next branch after Week6A: either a new local-supervised backbone plan or a failure-aware write-up. Do not use DB2 and do not claim deployment readiness."""

    write_text(ROOT / "week6b_plan/week6b_plan.md", body)
    write_text(ROOT / "week6b_plan/week6b_codex_prompt_draft.txt", prompt + "\n")
    return {
        "plan_path": "week6b_plan/week6b_plan.md",
        "prompt_path": "week6b_plan/week6b_codex_prompt_draft.txt",
        "title": title,
    }

