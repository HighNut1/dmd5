"""Alternative baseline plan when trusted H1 remains unavailable."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run(replay: dict[str, Any]) -> dict[str, Any]:
    needed = replay.get("h1_replay_repaired_pass") is not True
    alternatives = [
        "Final-D4 from precomputed embeddings if exact historical evaluator can be verified",
        "G2 oracle diagnostic with raw-exporter caveat",
        "BioHashing-like random orthogonal sign baseline",
        "RandomProjection_q8 baseline",
        "RandomPermutation_CTM baseline",
        "KOST_v1_H2 as method baseline",
    ]
    payload = {
        "needed": needed,
        "recommended_alternatives": alternatives,
        "limitations": [
            "None substitutes H1 deploy-like baseline exactly.",
            "CCF-B still prefers a trusted H1 baseline or equivalent reproducible baseline.",
            "G2 oracle remains diagnostic because raw exact replay is caveated.",
            "KOST_v1_H2 is useful as a method baseline but not a deploy-like H1 baseline.",
        ],
    }
    write_json(ROOT / "results/alternative_baseline_plan.json", payload)
    md = "# Alternative Baseline Plan\n\n"
    md += f"- needed: {needed}\n\n## Alternatives\n\n" + "\n".join(f"- {x}" for x in alternatives)
    md += "\n\n## Limitations\n\n" + "\n".join(f"- {x}" for x in payload["limitations"]) + "\n"
    write_text(ROOT / "reports/alternative_baseline_plan.md", md)
    return payload

