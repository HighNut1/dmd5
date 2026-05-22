from __future__ import annotations

from typing import Any

import pandas as pd

from . import CANDIDATES, EXPECTED, KOST_V1_RESULTS, RESULTS_DIR, write_csv, write_json


def _row(df: pd.DataFrame, candidate: str) -> dict[str, Any]:
    return df[df["candidate"] == candidate].iloc[0].to_dict()


def run_reproduce_v1() -> dict[str, Any]:
    eval_df = pd.read_csv(KOST_V1_RESULTS / "kost_eval_summary.csv")
    unk_df = pd.read_csv(KOST_V1_RESULTS / "security_unknown_key_summary.csv")
    stolen_df = pd.read_csv(KOST_V1_RESULTS / "security_stolen_key_summary.csv")
    rev_df = pd.read_csv(KOST_V1_RESULTS / "security_revocation_summary.csv")
    leak_df = pd.read_csv(KOST_V1_RESULTS / "leakage_summary.csv")
    rows = []
    for cand in CANDIDATES:
        e = _row(eval_df, cand)
        u = _row(unk_df, cand)
        s = _row(stolen_df, cand)
        r = _row(rev_df, cand)
        l = _row(leak_df, cand)
        exp = EXPECTED[cand]
        eer_diff = abs(float(e["final_EER"]) - float(exp["final_EER"]))
        all_diff = abs(float(e["allpairs"]) - float(exp["allpairs"]))
        row = {
            "candidate": cand,
            "expected_EER": exp["final_EER"],
            "actual_EER": float(e["final_EER"]),
            "EER_diff": eer_diff,
            "allpairs": float(e["allpairs"]),
            "allpairs_diff": all_diff,
            "unknown": float(u["unknown_key_EER"]),
            "stolen": float(s["stolen_key_EER"]),
            "revocation": float(r["revocation"]),
            "leakage_flag": str(l["leakage_flag"]),
            "reproduce_pass": bool(eer_diff <= 1e-6 and all_diff <= 1e-6),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
    payload = {
        "rows": rows,
        "reproduce_pass": bool(all(row["reproduce_pass"] for row in rows)),
        "sub7_reference_confirmed": bool(all(row["actual_EER"] < 0.070 for row in rows)),
        "final_test_used_for_selection": False,
    }
    write_csv(RESULTS_DIR / "reproduce_v1_summary.csv", rows)
    write_json(RESULTS_DIR / "reproduce_v1_report.json", payload)
    return payload

