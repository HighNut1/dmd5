from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import TEMPLATES_DIR, write_csv, write_json
from .qctf_matcher import G2_TEST_NPZ, G2_TRAIN_NPZ, fit_quantizer, load_npz, selected_indices
from .template_spec import ALPHA_SOFT, ALPHA_TERNARY, TAU, systemb_variants


def pack_bits(values: np.ndarray) -> str:
    packed = np.packbits(np.asarray(values, dtype=np.uint8))
    return packed.tobytes().hex()


def pack_nbits(values: np.ndarray, bits_per_value: int) -> str:
    vals = np.asarray(values, dtype=np.uint16).ravel()
    out = bytearray()
    acc = 0
    used = 0
    mask = (1 << int(bits_per_value)) - 1
    for value in vals:
        acc = (acc << int(bits_per_value)) | (int(value) & mask)
        used += int(bits_per_value)
        while used >= 8:
            used -= 8
            out.append((acc >> used) & 0xFF)
            acc &= (1 << used) - 1
    if used:
        out.append((acc << (8 - used)) & 0xFF)
    return bytes(out).hex()


def quantize_conf(conf: np.ndarray, quantizer: dict[str, Any]) -> np.ndarray:
    bins = int(quantizer.get("bins", 0))
    if bins <= 0:
        return np.zeros(conf.shape, dtype=np.uint8)
    edges = np.asarray(quantizer["edges"], dtype=np.float32)
    return np.searchsorted(edges[1:-1], conf, side="right").astype(np.uint8)


def selected_hash(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def write_templates_for_variant(variant: dict[str, Any], *, max_templates: int | None = None) -> dict[str, Any]:
    name = variant["variant"]
    out_dir = TEMPLATES_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_npz(G2_TRAIN_NPZ)
    test = load_npz(G2_TEST_NPZ)
    selected_train, selected_info_train = selected_indices(train["user_ids"], permute=bool(variant.get("permutation")))
    selected_test, selected_info_test = selected_indices(test["user_ids"], permute=bool(variant.get("permutation")))
    quantizer = fit_quantizer(train, selected_train, int(variant["quant_bins"]))
    bits_per_bin = int(variant.get("bits_per_bin", 0))

    def emit(split: str, data: dict[str, Any], selected: dict[str, np.ndarray]) -> tuple[Path, list[dict[str, Any]]]:
        path = out_dir / f"{split}_templates.jsonl"
        hashes: list[dict[str, Any]] = []
        limit = data["z"].shape[0] if max_templates is None else min(int(max_templates), data["z"].shape[0])
        with path.open("w", encoding="utf-8") as handle:
            for idx in range(limit):
                user = str(data["user_ids"][idx])
                sel = selected[user]
                conf = np.abs(data["z"][idx, sel]).astype(np.float32)
                sign = (data["z"][idx, sel] >= 0.0).astype(np.uint8)
                mask = (conf >= float(TAU)).astype(np.uint8)
                bins = quantize_conf(conf, quantizer)
                row = {
                    "template_id": f"{split}_{idx:06d}",
                    "finger_id": user,
                    "version_id": "v1",
                    "selected_dims_hash": selected_hash(sel),
                    "sign_bits": pack_bits(sign),
                    "ternary_mask": pack_bits(mask),
                    "confidence_bins": pack_nbits(bins, bits_per_bin) if bits_per_bin else "",
                    "quant_scheme": f"q{variant['quant_bins']}",
                    "mask_threshold": TAU,
                    "alpha_soft": ALPHA_SOFT,
                    "alpha_ternary": ALPHA_TERNARY,
                    "metadata_hash_only": True,
                }
                if name == "V0_replay_float_oracle":
                    row.update({"sign_bits": "", "ternary_mask": "", "confidence_bins": "", "oracle_only": True})
                digest = row_hash(row)
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
                hashes.append({"split": split, "template_id": row["template_id"], "finger_id": user, "template_sha256": digest})
        return path, hashes

    train_path, train_hashes = emit("train", train, selected_train)
    test_path, test_hashes = emit("test", test, selected_test)
    selected_bits = 768
    storage_bits = 0 if name == "V0_replay_float_oracle" else selected_bits * (1 + 1 + bits_per_bin)
    manifest = {
        "variant": name,
        "protected_oracle": variant["protected_oracle"],
        "quant_bins": int(variant["quant_bins"]),
        "bits_per_bin": bits_per_bin,
        "bin_edges_source": quantizer["source"],
        "bin_edges": quantizer.get("edges", []),
        "mask_threshold": TAU,
        "selected_dims_source": "Final-D4/G768",
        "selected_info_train": selected_info_train,
        "selected_info_test": selected_info_test,
        "alpha_soft": ALPHA_SOFT,
        "alpha_ternary": ALPHA_TERNARY,
        "final_test_used_for_template_config": False,
        "storage_bits_per_template": int(storage_bits),
        "confidence_leakage_level": variant["leakage_flag"],
        "raw_image_stored": False,
        "full_prebinary_float_vector_stored": False,
        "full_1024_continuous_confidence_stored": False,
        "final_test_labels_stored": False,
        "unprotected_raw_embedding_stored": False,
        "train_templates": str(train_path),
        "test_templates": str(test_path),
    }
    write_json(out_dir / "template_manifest.json", manifest)
    write_csv(out_dir / "template_hashes.csv", train_hashes + test_hashes)
    return manifest


def build_templates(variant_names: list[str] | None = None, *, max_templates: int | None = None) -> dict[str, Any]:
    wanted = set(variant_names) if variant_names else None
    manifests = {}
    for variant in systemb_variants():
        if wanted is not None and variant["variant"] not in wanted:
            continue
        manifests[variant["variant"]] = write_templates_for_variant(variant, max_templates=max_templates)
    return manifests
