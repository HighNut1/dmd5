from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import TEMPLATES_DIR, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, G2_TRAIN_NPZ, load_npz, selected_indices
from .keyed_countsketch import encode_quantized, fit_quant_scales, quantize, sketch_hash, sketch_one
from .sketch_spec import candidate_by_name, ksp_candidates, storage_bits


def fit_candidate_quant(candidate: dict[str, Any]) -> dict[str, Any]:
    if candidate["candidate"] == "O0_G2_oracle_reference":
        return {"q_bits": None, "scales": {}, "source": "oracle"}
    train = load_npz(G2_TRAIN_NPZ)
    selected, _ = selected_indices(train["user_ids"])
    sketches: list[dict[str, np.ndarray]] = []
    # Fit on train/development embeddings only; final test is not touched.
    for idx, user in enumerate(train["user_ids"].astype(str)):
        sel = selected[user]
        sketches.append(sketch_one(train["z"][idx, sel], user, "v1", int(candidate["M"])))
    return fit_quant_scales(sketches, candidate.get("q_bits"))


def write_templates_for_candidate(candidate_name: str, *, max_templates: int | None = None) -> dict[str, Any]:
    candidate = candidate_by_name(candidate_name)
    out_dir = TEMPLATES_DIR / candidate_name
    out_dir.mkdir(parents=True, exist_ok=True)
    quant = fit_candidate_quant(candidate)
    manifests: dict[str, Any] = {}

    def emit(split: str, npz_path: Any) -> list[dict[str, Any]]:
        data = load_npz(npz_path)
        selected, selected_info = selected_indices(data["user_ids"])
        limit = data["z"].shape[0] if max_templates is None else min(int(max_templates), int(data["z"].shape[0]))
        hashes: list[dict[str, Any]] = []
        with (out_dir / f"{split}_templates.jsonl").open("w", encoding="utf-8") as handle:
            for idx in range(limit):
                user = str(data["user_ids"][idx])
                if candidate_name == "O0_G2_oracle_reference":
                    row = {
                        "template_id": f"{split}_{idx:06d}",
                        "finger_id": user,
                        "impression_id": int(data["impression_ids"][idx]),
                        "version_id": "v1",
                        "sketch_hash": "oracle_score_table_only",
                        "raw_z_stored": False,
                        "per_dim_confidence_stored": False,
                    }
                else:
                    sk = sketch_one(data["z"][idx, selected[user]], user, "v1", int(candidate["M"]))
                    row = {
                        "template_id": f"{split}_{idx:06d}",
                        "finger_id": user,
                        "impression_id": int(data["impression_ids"][idx]),
                        "version_id": "v1",
                        "sketch_hash": sketch_hash(sk),
                        "quantization_id": f"q{candidate.get('q_bits') or 'float'}",
                        "key_version_id": "v1",
                        "raw_z_stored": False,
                        "per_dim_confidence_stored": False,
                    }
                    if candidate.get("q_bits") is None:
                        row.update({"float_sketch_storage": "diagnostic_hash_only_not_deploy", "quantized_soft_sketch": "", "quantized_ternary_sketch": "", "quantized_active_sketch": ""})
                    else:
                        row.update(
                            {
                                "quantized_soft_sketch": encode_quantized(quantize(sk["soft"], "soft", quant)),
                                "quantized_ternary_sketch": encode_quantized(quantize(sk["ternary"], "ternary", quant)),
                                "quantized_active_sketch": encode_quantized(quantize(sk["active"], "active", quant)),
                            }
                        )
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
                hashes.append({"split": split, "template_id": row["template_id"], "finger_id": user, "template_sha256": row["sketch_hash"]})
        manifests[f"selected_info_{split}"] = selected_info
        return hashes

    train_hashes = emit("train", G2_TRAIN_NPZ)
    test_hashes = emit("test", G2_TEST_NPZ)
    manifest = {
        "candidate": candidate_name,
        "M": candidate["M"],
        "quant_bits": candidate.get("q_bits"),
        "quant_scale_source": quant["source"],
        "quantization": quant,
        "selected_dims_source": "Final-D4/G768",
        "key_version_policy": "claimed_user_id + version_id + component_name deterministic CountSketch",
        "alpha_soft": candidate["alpha_soft"],
        "alpha_ternary": candidate["alpha_ternary"],
        "tau": candidate["tau"],
        "cohort_norm_enabled": bool(candidate["cohort_norm"]),
        "storage_bits_per_template": storage_bits(candidate),
        "raw_z_stored": False,
        "per_dim_confidence_stored": False,
        "final_test_used_for_template_config": False,
        "leakage_preflag": candidate["leakage_preflag"],
        **manifests,
    }
    write_json(out_dir / "template_manifest.json", manifest)
    write_csv(out_dir / "template_hashes.csv", train_hashes + test_hashes)
    return manifest


def build_templates(candidate_names: list[str] | None = None, *, max_templates: int | None = None) -> dict[str, Any]:
    wanted = candidate_names or [row["candidate"] for row in ksp_candidates()]
    return {name: write_templates_for_candidate(name, max_templates=max_templates) for name in wanted}

