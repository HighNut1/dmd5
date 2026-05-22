from __future__ import annotations

import json
from typing import Any

from . import EXPECTED_V1, KG_CANDIDATES, KOST_V1_TEMPLATES, TEMPLATES_DIR, write_csv, write_json
from .key_gated_storage import wrap_template_row


def _wrap_file(candidate: str, split: str, max_templates: int | None = None) -> list[dict[str, Any]]:
    spec = KG_CANDIDATES[candidate]
    base = spec["base"]
    out_dir = TEMPLATES_DIR / candidate
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: list[dict[str, Any]] = []
    src = KOST_V1_TEMPLATES / base / f"{split}_templates.jsonl"
    dst = out_dir / f"{split}_templates.jsonl"
    with src.open("r", encoding="utf-8") as handle, dst.open("w", encoding="utf-8") as dest:
        for idx, line in enumerate(handle):
            if max_templates is not None and idx >= int(max_templates):
                break
            row = json.loads(line)
            wrapped = wrap_template_row(row, candidate=candidate, dropout_rate=float(spec["dropout_rate"]))
            dest.write(json.dumps(wrapped, sort_keys=True, separators=(",", ":")) + "\n")
            hashes.append(
                {
                    "split": split,
                    "template_id": wrapped["template_id"],
                    "finger_id": wrapped["finger_id"],
                    "template_sha256": wrapped["template_hash"],
                }
            )
    return hashes


def build_wrapped_templates(candidate_names: list[str] | None = None, *, max_templates: int | None = None) -> dict[str, Any]:
    names = candidate_names or list(KG_CANDIDATES)
    manifests: dict[str, Any] = {}
    for name in names:
        spec = KG_CANDIDATES[name]
        base = spec["base"]
        hashes = _wrap_file(name, "train", max_templates=max_templates) + _wrap_file(name, "test", max_templates=max_templates)
        manifest = {
            "candidate": name,
            "base_candidate": base,
            "q_bits": int(spec["q_bits"]),
            "transform": EXPECTED_V1[base]["transform"],
            "M": 768,
            "block_size": EXPECTED_V1[base]["block_size"],
            "storage_wrapper": "key_gated_shuffle_sign",
            "per_template_salt": True,
            "per_template_permutation": True,
            "per_template_sign_mask": True,
            "dropout_rate": float(spec["dropout_rate"]),
            "strict_key_check": True,
            "raw_z_stored": False,
            "canonical_vector_stored": False,
            "P_D_stored_plaintext": False,
            "final_test_used_for_template_config": False,
            "storage_bits_per_template": 18432 if int(spec["q_bits"]) == 8 else 13824,
            "leakage_expected_improvement": True,
        }
        write_json(TEMPLATES_DIR / name / "template_manifest.json", manifest)
        write_csv(TEMPLATES_DIR / name / "template_hashes.csv", hashes)
        manifests[name] = manifest
    return manifests
