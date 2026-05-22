from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import numpy as np

from . import TEMPLATES_DIR, write_csv, write_json
from .g2_component_replay import G2_TEST_NPZ, G2_TRAIN_NPZ, load_npz, selected_indices
from .orthogonal_keygen import features_from_z, fit_quant_scales, quantize, transformed_features
from .template_spec import candidate_by_name, kost_candidates, storage_bits


def _encode_int16(values: np.ndarray) -> str:
    return base64.b64encode(np.asarray(values, dtype=np.int16).tobytes()).decode("ascii")


def _hash_payload(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def fit_candidate_quant(candidate: dict[str, Any]) -> dict[str, Any]:
    if candidate["candidate"] == "O0_G2_oracle_reference":
        return {"q_bits": None, "scales": {}, "source": "oracle"}
    if candidate.get("q_bits") is None:
        return {"q_bits": None, "scales": {}, "source": "float_unquantized"}
    train = load_npz(G2_TRAIN_NPZ)
    selected, _ = selected_indices(train["user_ids"])
    vectors: list[dict[str, np.ndarray]] = []
    for idx, user in enumerate(train["user_ids"].astype(str)):
        vectors.append(transformed_features(train["z"][idx, selected[user]], candidate, user, "v1", quant=None))
    return fit_quant_scales(vectors, int(candidate["q_bits"]))


def write_templates_for_candidate(candidate_name: str, *, max_templates: int | None = None) -> dict[str, Any]:
    candidate = candidate_by_name(candidate_name)
    out_dir = TEMPLATES_DIR / candidate_name
    out_dir.mkdir(parents=True, exist_ok=True)
    quant = fit_candidate_quant(candidate)
    selected_infos: dict[str, Any] = {}

    def emit(split: str, npz_path: Any) -> list[dict[str, Any]]:
        data = load_npz(npz_path)
        selected, info = selected_indices(data["user_ids"])
        selected_infos[f"selected_info_{split}"] = info
        limit = data["z"].shape[0] if max_templates is None else min(int(max_templates), int(data["z"].shape[0]))
        hashes: list[dict[str, Any]] = []
        with (out_dir / f"{split}_templates.jsonl").open("w", encoding="utf-8") as handle:
            for idx in range(limit):
                user = str(data["user_ids"][idx])
                row = {
                    "template_id": f"{split}_{idx:06d}",
                    "finger_id": user,
                    "impression_id": int(data["impression_ids"][idx]),
                    "version_id": "v1",
                    "transform_type": candidate["transform"],
                    "key_version_id": "v1",
                    "raw_z_stored": False,
                    "per_dim_confidence_stored": False,
                }
                if candidate_name == "O0_G2_oracle_reference":
                    row["template_hash"] = "oracle_score_table_only"
                else:
                    vecs = transformed_features(data["z"][idx, selected[user]], candidate, user, "v1", quant=None)
                    if candidate.get("q_bits") is None:
                        row.update({"float_template_storage": "diagnostic_hash_only_not_deploy", "template_hash": hashlib.sha256(b"".join(vecs[k].tobytes() for k in ("soft", "ternary", "active"))).hexdigest()})
                    else:
                        row.update(
                            {
                                "quantized_soft": _encode_int16(quantize(vecs["soft"], "soft", quant)),
                                "quantized_ternary": _encode_int16(quantize(vecs["ternary"], "ternary", quant)),
                                "quantized_active": _encode_int16(quantize(vecs["active"], "active", quant)),
                            }
                        )
                        row["template_hash"] = _hash_payload(row)
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
                hashes.append({"split": split, "template_id": row["template_id"], "finger_id": user, "template_sha256": row["template_hash"]})
        return hashes

    hashes = emit("train", G2_TRAIN_NPZ) + emit("test", G2_TEST_NPZ)
    manifest = {
        "candidate": candidate_name,
        "transform_type": candidate["transform"],
        "M": candidate["M"],
        "q_bits": candidate.get("q_bits"),
        "block_size": candidate.get("block_size"),
        "selected_dims_source": "Final-D4/G768",
        "quant_scale_source": quant["source"],
        "quantization": quant,
        "raw_z_stored": False,
        "per_dim_confidence_stored": False,
        "final_test_used_for_template_config": False,
        "storage_bits_per_template": storage_bits(candidate),
        "leakage_preflag": candidate["leakage_preflag"],
        "protected_oracle": candidate["protected_oracle"],
        **selected_infos,
    }
    write_json(out_dir / "template_manifest.json", manifest)
    write_csv(out_dir / "template_hashes.csv", hashes)
    return manifest


def build_templates(candidate_names: list[str] | None = None, *, max_templates: int | None = None) -> dict[str, Any]:
    wanted = candidate_names or [row["candidate"] for row in kost_candidates()]
    return {name: write_templates_for_candidate(name, max_templates=max_templates) for name in wanted}

