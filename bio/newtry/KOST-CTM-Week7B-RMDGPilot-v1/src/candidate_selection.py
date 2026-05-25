"""Dev-only candidate selection for Week7B."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, finite_float, read_csv_dicts, write_json


def _by_group(path: str) -> dict[str, dict[str, str]]:
    return {r.get("group", ""): r for r in read_csv_dicts(ROOT / path)}


def _boolish(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def run(config: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    dev = _by_group("results/week7b_dev_eval_summary.csv")
    sec = _by_group("results/week7b_security_smoke_summary.csv")
    p0 = dev.get("P0_week7a_g1_replay", {})
    p0_comp = finite_float(p0.get("composite_inner_dev_balanced"))
    p0_current = finite_float(p0.get("current_inner_balanced"))
    min_improve = float(config["selection"].get("pilot_min_abs_improvement_vs_p0", 0.02))
    max_current_degrade = float(config["selection"].get("max_current_degradation_vs_p0", 0.01))
    candidates: list[dict[str, Any]] = []
    for name in ["P2_g1_base_resume", "P3_g1_multiview_resume", "P4_g1_mixstyle_only_resume", "P5_g1_enh_warmstart"]:
        row = dev.get(name, {})
        comp = finite_float(row.get("composite_inner_dev_balanced"))
        current = finite_float(row.get("current_inner_balanced"))
        improvement = p0_comp - comp if math.isfinite(p0_comp) and math.isfinite(comp) else math.nan
        current_degrade = current - p0_current if math.isfinite(p0_current) and math.isfinite(current) else math.nan
        security = _boolish(sec.get(name, {}).get("security_smoke_pass"))
        pilot_positive = bool(math.isfinite(improvement) and improvement >= min_improve and math.isfinite(current_degrade) and current_degrade <= max_current_degrade and security)
        candidates.append({"group": name, "composite": comp, "current": current, "improvement_vs_P0": improvement, "current_degradation_vs_P0": current_degrade, "security_smoke_pass": security, "pilot_positive": pilot_positive})
    viable = [x for x in candidates if x["pilot_positive"]]
    selected = min(viable, key=lambda x: x["composite"]) if viable else None
    anchor_metric = finite_float(anchor.get("anchor_dev_metric"))
    if selected is None:
        absolute_progress: bool | str = False
    elif not anchor.get("replay_success") or not math.isfinite(anchor_metric):
        absolute_progress = "unknown"
    else:
        absolute_progress = bool(selected["composite"] < anchor_metric)
    selected_security = bool(selected and selected.get("security_smoke_pass"))
    ready = bool(selected and absolute_progress is not False and selected_security)
    if selected is None:
        reason = "No P2-P5 group met dev-only positive pilot criteria vs P0."
    elif absolute_progress is False:
        reason = f"{selected['group']} improved vs P0 but did not beat historical absolute anchor dev metric."
    elif absolute_progress == "unknown":
        reason = f"{selected['group']} improved vs P0, but historical anchor comparison is unavailable."
    else:
        reason = f"{selected['group']} improved vs P0 and beat historical absolute anchor on dev metric."
    payload = {
        "dev_selected_group": selected["group"] if selected else "",
        "pilot_positive": bool(selected),
        "absolute_progress": absolute_progress,
        "P0_composite_inner_dev_balanced": p0_comp,
        "anchor_dev_metric": anchor_metric if math.isfinite(anchor_metric) else "",
        "candidate_rows": candidates,
        "DB1_final_used_for_selection": False,
        "candidate_ready_for_freeze_package": ready,
        "reason": reason,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/week7b_candidate_selection.json", payload)
    return payload
