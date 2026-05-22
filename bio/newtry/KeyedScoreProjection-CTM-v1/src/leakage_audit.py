from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import RESULTS_DIR, TEMPLATES_DIR, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, load_npz
from .keyed_countsketch import quantize, sketch_one
from .ksp_matcher import load_quant, versioned_selected
from .sketch_spec import candidate_by_name


def entropy(values: np.ndarray) -> float:
    vals, counts = np.unique(values, return_counts=True)
    p = counts.astype(np.float64) / float(np.sum(counts))
    return float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))


def run_leakage_audit(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    data = load_npz(G2_TEST_NPZ)
    users = data["user_ids"].astype(str)
    for name in candidate_names:
        manifest_path = TEMPLATES_DIR / name / "template_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if name == "O0_G2_oracle_reference" or not name.startswith("Q"):
            payload = {
                "candidate": name,
                "storage_bits_per_template": int(manifest.get("storage_bits_per_template", 0)),
                "quant_entropy": None,
                "sketch_correlation": None,
                "nearest_neighbor_identification_rate": None,
                "template_inversion_risk": "oracle_or_float_diagnostic_not_deployable",
                "leakage_flag": "leakage_fail_oracle_or_float",
                "severe_leakage": True,
                "final_test_used_for_selection": False,
            }
            write_json(RESULTS_DIR / name / "leakage_audit.json", payload)
            rows.append(payload)
            continue
        spec = candidate_by_name(name)
        quant = load_quant(name)
        selected, _ = versioned_selected(users, "v1")
        flat: list[np.ndarray] = []
        vectors: list[np.ndarray] = []
        for idx, user in enumerate(users):
            sk = sketch_one(data["z"][idx, selected[user]], user, "v1", int(spec["M"]))
            qsoft = quantize(sk["soft"], "soft", quant)
            qtern = quantize(sk["ternary"], "ternary", quant)
            qact = quantize(sk["active"], "active", quant)
            flat.extend([qsoft.ravel(), qtern.ravel(), qact.ravel()])
            vectors.append(np.concatenate([qsoft.astype(np.float32), qtern.astype(np.float32), qact.astype(np.float32)]))
        arr = np.vstack(vectors)
        nn_same = 0
        for idx in range(arr.shape[0]):
            dist = np.mean((arr - arr[idx]) ** 2, axis=1)
            dist[idx] = np.inf
            nn = int(np.argmin(dist))
            nn_same += int(users[nn] == users[idx])
        q_entropy = entropy(np.concatenate(flat))
        corr = float(np.mean([np.corrcoef(arr[i], arr[(i + 1) % arr.shape[0]])[0, 1] for i in range(arr.shape[0])]))
        severe = bool(nn_same / max(1, arr.shape[0]) > 0.20)
        payload = {
            "candidate": name,
            "storage_bits_per_template": int(manifest.get("storage_bits_per_template", 0)),
            "quant_entropy": q_entropy,
            "sketch_correlation": corr,
            "nearest_neighbor_identification_rate": float(nn_same / max(1, arr.shape[0])),
            "template_inversion_risk": "stores only keyed aggregate sketches, not raw z or per-dim confidence; inversion still qualitative risk",
            "leakage_flag": "severe_leakage_warning" if severe else spec["leakage_preflag"],
            "severe_leakage": severe,
            "final_test_used_for_selection": False,
        }
        write_json(RESULTS_DIR / name / "leakage_audit.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "leakage_summary.csv", rows)
    return {"rows": rows}

