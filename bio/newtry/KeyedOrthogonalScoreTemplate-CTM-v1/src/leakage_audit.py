from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import RESULTS_DIR, TEMPLATES_DIR, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, load_npz, selected_indices
from .kost_matcher import load_quant
from .orthogonal_keygen import quantize, transformed_features
from .template_spec import candidate_by_name


def entropy(values: np.ndarray) -> float:
    vals, counts = np.unique(values, return_counts=True)
    p = counts.astype(np.float64) / float(np.sum(counts))
    return float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))


def run_leakage_audit(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    data = load_npz(G2_TEST_NPZ)
    users = data["user_ids"].astype(str)
    selected, _ = selected_indices(users)
    for name in candidate_names:
        manifest_path = TEMPLATES_DIR / name / "template_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if name.startswith(("O0_", "I0_", "I1_")):
            payload = {
                "candidate": name,
                "storage_bits_per_template": int(manifest.get("storage_bits_per_template", 0)),
                "quant_entropy": None,
                "nearest_neighbor_identification_rate": None,
                "template_inversion_risk": "oracle_or_identity_diagnostic_not_protected",
                "leakage_flag": "leakage_fail_or_diagnostic",
                "severe_leakage": True,
                "final_test_used_for_selection": False,
            }
        else:
            candidate = candidate_by_name(name)
            quant = load_quant(name)
            vectors = []
            flat = []
            for idx, user in enumerate(users):
                vecs = transformed_features(data["z"][idx, selected[user]], candidate, user, "v1", quant=None)
                if candidate.get("q_bits") is None:
                    vector = np.concatenate([vecs["soft"], vecs["ternary"], vecs["active"]]).astype(np.float32)
                    flat.append(vector)
                else:
                    qv = [quantize(vecs[comp], comp, quant).astype(np.float32) for comp in ("soft", "ternary", "active")]
                    vector = np.concatenate(qv)
                    flat.extend(qv)
                vectors.append(vector)
            arr = np.vstack(vectors)
            nn_same = 0
            for idx in range(arr.shape[0]):
                dist = np.mean((arr - arr[idx]) ** 2, axis=1)
                dist[idx] = np.inf
                nn = int(np.argmin(dist))
                nn_same += int(users[nn] == users[idx])
            nn_rate = float(nn_same / max(1, arr.shape[0]))
            severe = bool(nn_rate > 0.20)
            payload = {
                "candidate": name,
                "storage_bits_per_template": int(manifest.get("storage_bits_per_template", 0)),
                "quant_entropy": entropy(np.concatenate(flat)) if flat else None,
                "nearest_neighbor_identification_rate": nn_rate,
                "template_inversion_risk": "full-rank orthogonal transform preserves geometry; key secrecy required, leakage warning remains",
                "leakage_flag": "severe_leakage_warning" if severe else candidate["leakage_preflag"],
                "severe_leakage": severe,
                "final_test_used_for_selection": False,
            }
        write_json(RESULTS_DIR / name / "leakage_audit.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "leakage_summary.csv", rows)
    return {"rows": rows}

