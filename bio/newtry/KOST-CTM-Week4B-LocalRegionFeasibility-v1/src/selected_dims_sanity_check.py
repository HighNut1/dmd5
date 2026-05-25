"""Check true Final-D4 selected dimensions vs Week4A fallback."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import FINAL_D4_MASK, ROOT, read_json, true_selected_dims, write_json, write_text


def run() -> dict[str, Any]:
    dims = true_selected_dims()
    contiguous = np.arange(768)
    true_found = FINAL_D4_MASK.exists() and dims.size == 768 and len(set(dims.tolist())) == 768
    same_as_contiguous = bool(np.array_equal(dims, contiguous))
    payload: dict[str, Any] = {
        "true_Final_D4_dims_found": true_found,
        "source": str(FINAL_D4_MASK),
        "count": int(dims.size),
        "min": int(dims.min()) if dims.size else None,
        "max": int(dims.max()) if dims.size else None,
        "unique_count": int(len(set(dims.tolist()))),
        "same_as_contiguous_0_767": same_as_contiguous,
        "week4a_used_fallback_contiguous_dims": not same_as_contiguous,
        "Week4A_selected_dim_audits_caveated": not same_as_contiguous,
        "action_needed": "Use true Final-D4 mask for future selected-dim audits; do not rerun Week4A automatically.",
    }
    write_json(ROOT / "results/selected_dims_sanity_check.json", payload)
    report = "# Selected Dims Sanity Check\n\n"
    report += f"- True Final-D4 dims found: `{true_found}`\n"
    report += f"- Count/min/max/unique: `{payload['count']}` / `{payload['min']}` / `{payload['max']}` / `{payload['unique_count']}`\n"
    report += f"- Same as contiguous 0..767: `{same_as_contiguous}`\n"
    report += f"- Week4A selected-dim caveat: `{payload['Week4A_selected_dim_audits_caveated']}`\n"
    report += f"- Action: {payload['action_needed']}\n"
    write_text(ROOT / "reports/selected_dims_sanity_check.md", report)
    return payload
