from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .qctf_matcher import G2_TEST_NPZ, G2_TRAIN_NPZ, load_npz, score_variant, selected_indices
from .template_spec import variant_by_name


def run_unknown_key_eval(variant_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    test = load_npz(G2_TEST_NPZ)
    selected_test, _ = selected_indices(test["user_ids"])
    selected_train, _ = selected_indices(load_npz(G2_TRAIN_NPZ)["user_ids"])
    for variant_name in variant_names:
        out_path = RESULTS_DIR / variant_name / "unknown_key_eval.json"
        if variant_name == "V0_replay_float_oracle":
            payload = {
                "variant": variant_name,
                "unknown_key_EER": 1.0,
                "FAR_at_genuine_threshold": 1.0,
                "unknown_key_pass": False,
                "reason": "oracle score replay has no protected key/template mechanism",
                "final_test_used_for_selection": False,
            }
            write_json(out_path, payload)
            rows.append(payload)
            continue
        meta = json.loads((RESULTS_DIR / variant_name / "qctf_matcher_meta.json").read_text(encoding="utf-8"))
        variant = variant_by_name(variant_name)
        norm_params = {"soft": tuple(meta["norm_params"]["soft"]), "ternary": tuple(meta["norm_params"]["ternary"])}
        scored = score_variant(
            variant,
            "final_test",
            quantizer=meta["quantizer"],
            norm_params=norm_params,
            selected_train=selected_train,
            selected_test=selected_test,
            wrong_key=True,
        )
        metrics = json.loads((RESULTS_DIR / variant_name / "threshold_metrics.json").read_text(encoding="utf-8"))
        threshold = float(metrics["dev_union"]["threshold"])
        labels = scored["labels"]
        scores = scored["fusion"]
        accept = scores <= threshold
        genuine = labels == 1
        impostor = labels == 0
        wrong_genuine_accept = float(np.mean(accept[genuine])) if np.any(genuine) else 1.0
        wrong_impostor_accept = float(np.mean(accept[impostor])) if np.any(impostor) else 1.0
        payload = {
            "variant": variant_name,
            "unknown_key_EER": wrong_genuine_accept,
            "FAR_at_genuine_threshold": wrong_impostor_accept,
            "wrong_key_genuine_score_mean": float(np.mean(scores[genuine])),
            "wrong_key_impostor_score_mean": float(np.mean(scores[impostor])),
            "unknown_key_pass": bool(wrong_genuine_accept <= 0.001),
            "final_test_used_for_selection": False,
        }
        write_json(out_path, payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "security_unknown_key_summary.csv", rows)
    return {"rows": rows}
