from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, load_npz, roc_metrics, selected_indices
from .kost_matcher import load_quant
from .orthogonal_keygen import transformed_features
from .template_spec import candidate_by_name


def _score(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    soft = float(np.clip((1.0 - np.dot(a["soft"], b["soft"]) / 768.0) * 0.5, 0.0, 1.0))
    active = max(float(np.dot(a["active"], b["active"])), 1.0)
    tern = float(np.clip((1.0 - np.dot(a["ternary"], b["ternary"]) / active) * 0.5, 0.0, 1.0))
    return 0.05 * soft + 0.95 * tern


def run_unlinkability_audit(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    data = load_npz(G2_TEST_NPZ)
    users = data["user_ids"].astype(str)
    selected, _ = selected_indices(users)
    for name in candidate_names:
        if name.startswith(("O0_", "I0_", "I1_")):
            payload = {
                "candidate": name,
                "linkability_EER": 0.0,
                "unlinkability_pass": False,
                "transform_space_correlation": 1.0,
                "unlinkability_status": "not_protected_or_identity",
                "final_test_used_for_selection": False,
            }
        else:
            candidate = candidate_by_name(name)
            quant = load_quant(name)
            v1 = []
            v2 = []
            corrs = []
            for idx, user in enumerate(users):
                z = data["z"][idx, selected[user]]
                a = transformed_features(z, candidate, user, "v1", quant=quant)
                b = transformed_features(z, candidate, user, "v2", quant=quant)
                v1.append(a)
                v2.append(b)
                if np.std(a["soft"]) > 0 and np.std(b["soft"]) > 0:
                    corrs.append(float(np.corrcoef(a["soft"], b["soft"])[0, 1]))
            same = np.asarray([_score(v1[i], v2[i]) for i in range(len(users))], dtype=np.float32)
            diff = np.asarray([_score(v1[i], v2[(i + 17) % len(users)]) for i in range(len(users))], dtype=np.float32)
            labels = np.asarray([1] * len(same) + [0] * len(diff), dtype=np.int8)
            metrics = roc_metrics(np.concatenate([same, diff]), labels)
            payload = {
                "candidate": name,
                "linkability_EER": float(metrics["EER"]),
                "unlinkability_pass": bool(float(metrics["EER"]) >= 0.35),
                "transform_space_correlation": float(np.mean(corrs)) if corrs else None,
                "unlinkability_status": "pass_or_inconclusive" if float(metrics["EER"]) >= 0.35 else "failed",
                "final_test_used_for_selection": False,
            }
        write_json(RESULTS_DIR / name / "unlinkability_audit.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "unlinkability_summary.csv", rows)
    return {"rows": rows}

