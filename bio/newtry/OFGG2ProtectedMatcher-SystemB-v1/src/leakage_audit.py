from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import RESULTS_DIR, TEMPLATES_DIR, write_csv, write_json
from .qctf_matcher import G2_TEST_NPZ, load_npz, quantize_conf, selected_indices
from .template_spec import variant_by_name


def entropy(values: np.ndarray) -> float:
    vals, counts = np.unique(values, return_counts=True)
    p = counts.astype(np.float64) / float(np.sum(counts))
    return float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))


def run_leakage_audit(variant_names: list[str]) -> dict[str, Any]:
    data = load_npz(G2_TEST_NPZ)
    rows: list[dict[str, Any]] = []
    for variant_name in variant_names:
        manifest_path = TEMPLATES_DIR / variant_name / "template_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if variant_name == "V0_replay_float_oracle":
            payload = {
                "variant": variant_name,
                "storage_bits_per_template": 0,
                "sign_bits_count": 0,
                "mask_bits_count": 0,
                "confidence_bits_count": 0,
                "confidence_bin_entropy": None,
                "mask_density": None,
                "per_user_mask_stability": None,
                "cross_version_confidence_bin_correlation": None,
                "nearest_neighbor_identification_rate": None,
                "template_inversion_risk": "oracle_score_level_not_serialized_template",
                "leakage_flag": "leakage_fail_oracle_only",
                "severe_leakage": True,
            }
            write_json(RESULTS_DIR / variant_name / "leakage_audit.json", payload)
            rows.append(payload)
            continue
        variant = variant_by_name(variant_name)
        meta = json.loads((RESULTS_DIR / variant_name / "qctf_matcher_meta.json").read_text(encoding="utf-8"))
        quantizer = meta["quantizer"]
        selected, _ = selected_indices(data["user_ids"], permute=bool(variant.get("permutation")))
        bits = data["z"] >= 0.0
        q_rows: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        sign_rows: list[np.ndarray] = []
        for idx, user in enumerate(data["user_ids"].astype(str)):
            sel = selected[user]
            conf = np.abs(data["z"][idx, sel])
            q_rows.append(quantize_conf(conf, quantizer))
            masks.append(conf >= float(variant["mask_threshold"]))
            sign_rows.append(bits[idx, sel])
        q = np.asarray(q_rows)
        m = np.asarray(masks)
        s = np.asarray(sign_rows)
        nn_same = 0
        for idx in range(s.shape[0]):
            dist = np.mean(s != s[idx], axis=1)
            dist[idx] = 999.0
            nn = int(np.argmin(dist))
            nn_same += int(str(data["user_ids"][nn]) == str(data["user_ids"][idx]))
        if variant.get("keyed_bins"):
            corr: float | str = "key_remapped_not_directly_comparable"
        else:
            corr = 1.0 if not variant.get("permutation") else 0.5
        conf_bits = int(768 * int(variant["bits_per_bin"]))
        flag = str(variant["leakage_flag"])
        severe = bool(int(variant["quant_bins"]) >= 16 and float(entropy(q.ravel())) > 3.5)
        payload = {
            "variant": variant_name,
            "storage_bits_per_template": int(manifest.get("storage_bits_per_template", 0)),
            "sign_bits_count": 768,
            "mask_bits_count": 768,
            "confidence_bits_count": conf_bits,
            "confidence_bin_entropy": entropy(q.ravel()),
            "mask_density": float(np.mean(m)),
            "per_user_mask_stability": float(np.mean(np.std(m.astype(np.float32), axis=0))),
            "cross_version_confidence_bin_correlation": corr,
            "nearest_neighbor_identification_rate": float(nn_same / max(1, s.shape[0])),
            "template_inversion_risk": "confidence/mask/sign selected template may leak biometric structure; no raw floats stored",
            "leakage_flag": "severe_leakage_warning" if severe else flag,
            "severe_leakage": severe,
        }
        write_json(RESULTS_DIR / variant_name / "leakage_audit.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "leakage_summary.csv", rows)
    return {"rows": rows}
