"""Resume the original Week2 frozen validation after bridge export succeeds."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json
from . import baseline_h1_eval, bootstrap_fresh_eval, fresh_decision, g2_oracle_eval
from . import kost_kg_final_eval, kost_v1_h2_eval, leakage_fresh_eval, pair_table_builder
from . import reporting, security_fresh_eval, subgroup_fresh_eval


def _write_eval_summary(evals: list[dict[str, Any]]) -> None:
    rows = []
    for ev in evals:
        rows.append(
            {
                "method": ev.get("method"),
                "fresh_EER": ev.get("fresh_reference_EER"),
                "allpairs": ev.get("fresh_allpairs"),
                "FAR_at_threshold": ev.get("fresh_final_FAR", ev.get("FAR_at_threshold", ev.get("FAR_at_reference_threshold"))),
                "FRR_at_threshold": ev.get("fresh_final_FRR", ev.get("FRR_at_threshold", ev.get("FRR_at_reference_threshold"))),
                "balanced": ev.get("fresh_balanced_error", ev.get("balanced")),
                "notes": ev.get("notes", ""),
            }
        )
    write_csv(
        ROOT / "results/fresh_eval_summary.csv",
        rows,
        ["method", "fresh_EER", "allpairs", "FAR_at_threshold", "FRR_at_threshold", "balanced", "notes"],
    )


def run(
    *,
    manual_gate: dict[str, Any],
    resource_audit: dict[str, Any],
    dataset_audit: dict[str, Any],
    split: dict[str, Any],
    embedding: dict[str, Any],
    bootstrap_n: int = 1000,
    max_pairs: int | None = None,
    method_specific_gate: bool = False,
) -> dict[str, Any]:
    pairs = pair_table_builder.run(max_pairs=max_pairs)
    h1_gate = {}
    if method_specific_gate:
        from . import read_json

        h1_gate = read_json(ROOT / "results/h1_old_protocol_replay_gate.json", {})
    if method_specific_gate and h1_gate.get("h1_replay_pass") is not True:
        h1 = {
            "status": "blocked",
            "method": "H1_FinalD4_baseline",
            "fresh_reference_EER": None,
            "fresh_allpairs": None,
            "notes": "blocked_by_h1_old_protocol_replay_gate; H1 baseline unavailable, final KOST lane still evaluated",
        }
        write_json(ROOT / "results/H1_FinalD4_baseline/fresh_eval.json", h1)
        for split_name in ("calibration", "validation", "final_test", "final_allpairs"):
            write_csv(
                ROOT / "results/H1_FinalD4_baseline" / f"fresh_scores_{split_name}.csv",
                [],
                ["pair_id", "left_index", "right_index", "label", "score", "split"],
            )
    else:
        h1 = baseline_h1_eval.run()
    g2 = g2_oracle_eval.run()
    if method_specific_gate:
        g2["raw_g2_oracle_exact_replay_pass"] = False
        g2["notes"] = (g2.get("notes", "") + " raw G2 oracle old-protocol exact replay remains caveated; not the final method acceptance lane.").strip()
        write_json(ROOT / "results/G2_score_oracle/fresh_eval.json", g2)
    kost_v1 = kost_v1_h2_eval.run()
    final = kost_kg_final_eval.run()
    _write_eval_summary([h1, g2, kost_v1, final])
    security = security_fresh_eval.run(final, kost_v1)
    bootstrap = bootstrap_fresh_eval.run(final, bootstrap_n=bootstrap_n)
    subgroup = subgroup_fresh_eval.run()
    decision = fresh_decision.run(h1, final, security)
    reporting.run(manual_gate, resource_audit, dataset_audit, split, embedding, pairs, security, bootstrap, subgroup, decision)
    return {
        "pairs": pairs,
        "h1": h1,
        "g2": g2,
        "kost_v1": kost_v1,
        "final": final,
        "security": security,
        "bootstrap": bootstrap,
        "subgroup": subgroup,
        "decision": decision,
    }
