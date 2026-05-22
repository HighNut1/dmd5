from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, SELECTED_G, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, load_npz, roc_metrics
from .keyed_countsketch import quantize_dequantize, sketch_one
from .ksp_matcher import load_quant, versioned_selected
from .sketch_spec import candidate_by_name


def _pair_score(sk1: dict[str, np.ndarray], sk2: dict[str, np.ndarray]) -> float:
    sdot = float(np.sum(sk1["soft"] * sk2["soft"]))
    tdot = float(np.sum(sk1["ternary"] * sk2["ternary"]))
    adot = max(float(np.sum(sk1["active"] * sk2["active"])), 1.0)
    soft = float(np.clip((1.0 - sdot / SELECTED_G) * 0.5, 0.0, 1.0))
    tern = float(np.clip((1.0 - tdot / adot) * 0.5, 0.0, 1.0))
    return 0.05 * soft + 0.95 * tern


def run_unlinkability_audit(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    data = load_npz(G2_TEST_NPZ)
    users = data["user_ids"].astype(str)
    for name in candidate_names:
        if name == "O0_G2_oracle_reference" or not name.startswith("Q"):
            payload = {
                "candidate": name,
                "linkability_EER": 0.0,
                "unlinkability_pass": False,
                "template_sketch_correlation": 1.0,
                "selected_sketch_overlap": 1.0,
                "unlinkability_status": "not_protected_oracle_or_float",
                "final_test_used_for_selection": False,
            }
            write_json(RESULTS_DIR / name / "unlinkability_audit.json", payload)
            rows.append(payload)
            continue
        spec = candidate_by_name(name)
        quant = load_quant(name)
        sel1, _ = versioned_selected(users, "v1")
        sel2, _ = versioned_selected(users, "v2")
        v1: list[dict[str, np.ndarray]] = []
        v2: list[dict[str, np.ndarray]] = []
        overlaps: list[float] = []
        corrs: list[float] = []
        for idx, user in enumerate(users):
            a = sel1[user]
            b = sel2[user]
            overlaps.append(float(len(set(a.tolist()) & set(b.tolist())) / len(a)))
            sk1 = sketch_one(data["z"][idx, a], user, "v1", int(spec["M"]))
            sk2 = sketch_one(data["z"][idx, b], user, "v2", int(spec["M"]))
            for comp in ("soft", "ternary", "active"):
                sk1[comp] = quantize_dequantize(sk1[comp], comp, quant)
                sk2[comp] = quantize_dequantize(sk2[comp], comp, quant)
            v1.append(sk1)
            v2.append(sk2)
            corrs.append(float(np.corrcoef(sk1["soft"], sk2["soft"])[0, 1]) if np.std(sk1["soft"]) > 0 and np.std(sk2["soft"]) > 0 else 0.0)
        same = np.asarray([_pair_score(v1[i], v2[i]) for i in range(len(users))], dtype=np.float32)
        diff = np.asarray([_pair_score(v1[i], v2[(i + 17) % len(users)]) for i in range(len(users))], dtype=np.float32)
        labels = np.asarray([1] * len(same) + [0] * len(diff), dtype=np.int8)
        scores = np.concatenate([same, diff])
        metrics = roc_metrics(scores, labels)
        payload = {
            "candidate": name,
            "linkability_EER": float(metrics["EER"]),
            "unlinkability_pass": bool(float(metrics["EER"]) >= 0.35),
            "template_sketch_correlation": float(np.mean(corrs)),
            "selected_sketch_overlap": float(np.mean(overlaps)),
            "unlinkability_status": "pass_or_inconclusive" if float(metrics["EER"]) >= 0.35 else "failed",
            "final_test_used_for_selection": False,
        }
        write_json(RESULTS_DIR / name / "unlinkability_audit.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "unlinkability_summary.csv", rows)
    return {"rows": rows}

