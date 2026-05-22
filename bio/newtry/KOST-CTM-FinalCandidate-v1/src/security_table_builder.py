from __future__ import annotations

from typing import Any

from . import (
    KOST_V1_RESULTS,
    PAPER_DIR,
    PHASE2B_RESULTS,
    PHASE2D_RESULTS,
    RESULTS_DIR,
    find_row,
    fmt,
    load_json,
    markdown_table,
    write_csv,
    write_text,
)


def run() -> list[dict[str, Any]]:
    p2b_unknown = find_row(PHASE2B_RESULTS / "unknown_key_summary.csv", candidate="H2_KG_shuffle_q8")
    p2b_leak = find_row(PHASE2B_RESULTS / "leakage_summary.csv", candidate="H2_KG_shuffle_q8")
    p2b_stolen = find_row(PHASE2B_RESULTS / "stolen_key_summary.csv", candidate="H2_KG_shuffle_q8")
    p2b_revoke = find_row(PHASE2B_RESULTS / "revocation_summary.csv", candidate="H2_KG_shuffle_q8")
    v1_unknown = find_row(KOST_V1_RESULTS / "security_unknown_key_summary.csv", candidate="H2_hadamard_q8_m768")
    v1_leak = find_row(KOST_V1_RESULTS / "leakage_summary.csv", candidate="H2_hadamard_q8_m768")
    v1_stolen = find_row(KOST_V1_RESULTS / "security_stolen_key_summary.csv", candidate="H2_hadamard_q8_m768")
    v1_revoke = find_row(KOST_V1_RESULTS / "security_revocation_summary.csv", candidate="H2_hadamard_q8_m768")
    final_security = load_json(PHASE2D_RESULTS / "security_confirm_summary.json")

    rows = [
        {
            "metric": "unknown-key",
            "H1 baseline": "0.000008",
            "KOST v1 H2": fmt(v1_unknown.get("unknown_key_EER")),
            "KOST-KG Phase2B": f"pass={p2b_unknown.get('unknown_key_pass')}, FAR={fmt(p2b_unknown.get('strict_reject_FAR'))}",
            "Final candidate": f"pass={final_security.get('unknown_pass')}, FAR={fmt(final_security.get('unknown_strict_reject_FAR'))}",
            "pass": final_security.get("unknown_pass"),
        },
        {
            "metric": "stolen-key EER",
            "H1 baseline": "0.072424 reference baseline",
            "KOST v1 H2": fmt(v1_stolen.get("stolen_key_EER")),
            "KOST-KG Phase2B": fmt(p2b_stolen.get("stolen_key_EER")),
            "Final candidate": fmt(final_security.get("stolen_key_EER")),
            "pass": final_security.get("stolen_sub7"),
        },
        {
            "metric": "revocation",
            "H1 baseline": "0.409233",
            "KOST v1 H2": fmt(v1_revoke.get("revocation")),
            "KOST-KG Phase2B": fmt(p2b_revoke.get("revocation")),
            "Final candidate": fmt(final_security.get("revocation")),
            "pass": final_security.get("revocation_pass"),
        },
        {
            "metric": "no-key NN top1",
            "H1 baseline": "not comparable",
            "KOST v1 H2": fmt(v1_leak.get("nearest_neighbor_identification_rate")),
            "KOST-KG Phase2B": fmt(p2b_leak.get("KG_no_key_NN_top1")),
            "Final candidate": fmt(final_security.get("no_key_NN_top1")),
            "pass": final_security.get("leakage_improved"),
        },
        {
            "metric": "allpairs",
            "H1 baseline": "0.091703",
            "KOST v1 H2": "0.090158",
            "KOST-KG Phase2B": fmt(p2b_stolen.get("allpairs")),
            "Final candidate": fmt(final_security.get("allpairs_eer")),
            "pass": final_security.get("allpairs_guardrail"),
        },
        {
            "metric": "leakage flag",
            "H1 baseline": "baseline protected-template guardrail",
            "KOST v1 H2": v1_leak.get("leakage_flag", "severe_leakage_warning"),
            "KOST-KG Phase2B": p2b_leak.get("leakage_flag", "no_key_leakage_improved_with_key_invertibility_risk"),
            "Final candidate": "no-key leakage improved; with-key invertibility caveat remains",
            "pass": final_security.get("leakage_improved"),
        },
    ]
    write_csv(RESULTS_DIR / "security_summary_table.csv", rows)
    write_text(PAPER_DIR / "table_security.md", "# Security Summary\n\n" + markdown_table(rows))
    return rows
