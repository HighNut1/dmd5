"""Feature-map hook feasibility smoke audit."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, find_files, write_json, write_text


def run(smoke_hooks: bool = False) -> dict[str, Any]:
    # Deliberately conservative: this is a hook feasibility audit, not model execution.
    model_files = find_files(BIO_ROOT, ["*model*.py", "*resnet*.py", "*hashnet*.py", "*export*.py"], 80)
    aux = BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1/local_auxiliary_branch.py"
    rab = BIO_ROOT / "RAB-CTM/src/rab_model.py"
    payload: dict[str, Any] = {
        "smoke_hooks_requested": smoke_hooks,
        "model_files_sample": model_files,
        "H1_hook_feasible": False,
        "G2_hook_feasible": False,
        "auxiliary_hook_feasible": aux.exists(),
        "rab_hook_feasible": rab.exists(),
        "recommended_layer": "auxiliary local branch output or explicitly exported RAB/aux token, not ad hoc H1/G2 layer hook",
        "token_shape": "unknown until Week5B smoke export",
        "integration_risk": "medium-high: preprocessing/projection mismatch risk if hooks are guessed",
        "smoke_executed": False,
        "reason": "No training/evaluation; avoid loading arbitrary checkpoints until Week5B smoke protocol is pre-registered.",
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/featuremap_hook_feasibility.json", payload)
    text = "# Feature-map Hook Feasibility\n\n"
    for k in ["H1_hook_feasible", "G2_hook_feasible", "auxiliary_hook_feasible", "recommended_layer", "token_shape", "integration_risk"]:
        text += f"- {k}: `{payload.get(k)}`\n"
    write_text(ROOT / "reports/featuremap_hook_feasibility.md", text)
    return payload
