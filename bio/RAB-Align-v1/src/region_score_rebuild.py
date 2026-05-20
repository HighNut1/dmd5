from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .image_alignment import extract_variant_embeddings, transform_for_variant
from .load_pair_scores import rows_to_arrays, unique_sample_paths
from .reporting import BIO_ROOT, ROOT, write_csv, write_json


SOURCE_TEST_EMBEDDINGS = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve" / "results" / "embeddings" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6" / "test_embeddings.npz"


def original_hard_grid(rows: list[dict[str, Any]]) -> dict[str, Any]:
    arr = rows_to_arrays(rows)
    return {
        "variant": "original_hard_grid",
        "scores": arr["blocks"].astype(np.float32),
        "region_names": [f"block_{i}" for i in range(16)],
        "status": "available",
        "source": "previous_pair_level_scores",
        "rebuild_mode": "read_previous_scores",
    }


def bit_groups_4x4() -> list[np.ndarray]:
    return [np.arange(i * 64, (i + 1) * 64, dtype=np.int64) for i in range(16)]


def bit_groups_3x3(total_bits: int = 1024) -> list[np.ndarray]:
    return [np.asarray(chunk, dtype=np.int64) for chunk in np.array_split(np.arange(total_bits, dtype=np.int64), 9)]


def scores_from_embedding_npz(rows: list[dict[str, Any]], npz_path: Path, groups: list[np.ndarray] | None = None) -> np.ndarray:
    payload = np.load(npz_path, allow_pickle=False)
    embeddings = payload["embeddings"].astype(np.float32, copy=False)
    bits = embeddings >= 0.0
    paths = [str(p) for p in payload["image_paths"].astype(str).tolist()]
    path_to_idx = {path: idx for idx, path in enumerate(paths)}
    left = np.asarray([path_to_idx[str(r["sample_a"])] for r in rows], dtype=np.int64)
    right = np.asarray([path_to_idx[str(r["sample_b"])] for r in rows], dtype=np.int64)
    groups = groups or bit_groups_4x4()
    cols: list[np.ndarray] = []
    for group in groups:
        cols.append((bits[left[:, None], group[None, :]] != bits[right[:, None], group[None, :]]).mean(axis=1).astype(np.float32))
    return np.stack(cols, axis=1).astype(np.float32)


def soft_region_scores(base_scores: np.ndarray, sigma: float = 0.85) -> np.ndarray:
    coords = np.asarray([(r, c) for r in range(4) for c in range(4)], dtype=np.float32)
    weights = []
    for center in coords:
        dist2 = np.sum((coords - center) ** 2, axis=1)
        w = np.exp(-dist2 / (2.0 * float(sigma) ** 2))
        w = w / np.sum(w)
        weights.append(w.astype(np.float32))
    weight_mat = np.stack(weights, axis=1)
    return (base_scores @ weight_mat).astype(np.float32)


def build_alignment_variants(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    variants: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    audit: dict[str, Any] = {"variant_audits": [], "fallbacks": []}
    base = original_hard_grid(rows)
    variants[base["variant"]] = base
    summary_rows.append(
        {
            "variant": base["variant"],
            "variant_type": "original",
            "status": base["status"],
            "num_regions": base["scores"].shape[1],
            "source": base["source"],
            "fallback_used": False,
        }
    )

    sample_paths = unique_sample_paths(rows)
    image_cfg = config.get("image_rebuild", {})
    if bool(image_cfg.get("enabled", True)):
        batch_size = int(image_cfg.get("batch_size", 64))
        force = bool(image_cfg.get("force_rebuild", False))
        fg_path, fg_audit = extract_variant_embeddings(
            "foreground_centered_grid",
            sample_paths,
            transform_for_variant("foreground_centered_grid"),
            batch_size=batch_size,
            force=force,
        )
        audit["variant_audits"].append(fg_audit)
        if fg_path is not None:
            scores = scores_from_embedding_npz(rows, fg_path)
            variants["foreground_centered_grid"] = {
                "variant": "foreground_centered_grid",
                "scores": scores,
                "region_names": [f"fg_block_{i}" for i in range(scores.shape[1])],
                "status": "available",
                "source": str(fg_path),
                "rebuild_mode": fg_audit["status"],
            }
            summary_rows.append({"variant": "foreground_centered_grid", "variant_type": "image_alignment", "status": "available", "num_regions": scores.shape[1], "source": str(fg_path), "fallback_used": False})
        else:
            audit["fallbacks"].append({"variant": "foreground_centered_grid", "reason": fg_audit.get("reason", "unknown")})
            summary_rows.append({"variant": "foreground_centered_grid", "variant_type": "image_alignment", "status": "unavailable", "num_regions": 0, "source": "", "fallback_used": True, "fallback_reason": fg_audit.get("reason")})

        for shift in image_cfg.get("shifts", [[-8, 0], [8, 0], [0, -8], [0, 8]]):
            dx, dy = int(shift[0]), int(shift[1])
            name = f"shifted_4x4_grid_dx{dx}_dy{dy}"
            path, sh_audit = extract_variant_embeddings(
                name,
                sample_paths,
                transform_for_variant("shifted_4x4_grid", dx=dx, dy=dy),
                batch_size=batch_size,
                force=force,
            )
            audit["variant_audits"].append(sh_audit)
            if path is not None:
                scores = scores_from_embedding_npz(rows, path)
                variants[name] = {
                    "variant": name,
                    "scores": scores,
                    "region_names": [f"shift_{dx}_{dy}_block_{i}" for i in range(scores.shape[1])],
                    "status": "available",
                    "source": str(path),
                    "rebuild_mode": sh_audit["status"],
                }
                summary_rows.append({"variant": name, "variant_type": "shifted_4x4_grid", "status": "available", "num_regions": scores.shape[1], "source": str(path), "fallback_used": False, "dx": dx, "dy": dy})
            else:
                audit["fallbacks"].append({"variant": name, "reason": sh_audit.get("reason", "unknown")})
                summary_rows.append({"variant": name, "variant_type": "shifted_4x4_grid", "status": "unavailable", "num_regions": 0, "source": "", "fallback_used": True, "fallback_reason": sh_audit.get("reason"), "dx": dx, "dy": dy})

    # Score-space probes from real sample-level embedding/block scores. These are marked explicitly.
    base_scores = variants["original_hard_grid"]["scores"]
    soft = soft_region_scores(base_scores, sigma=float(config.get("soft_region", {}).get("sigma", 0.85)))
    variants["soft_region_pooling_probe"] = {
        "variant": "soft_region_pooling_probe",
        "scores": soft,
        "region_names": [f"soft_block_{i}" for i in range(soft.shape[1])],
        "status": "available",
        "source": "score_space_weighted_average_of_original_hard_grid",
        "rebuild_mode": "score_space_probe",
    }
    summary_rows.append({"variant": "soft_region_pooling_probe", "variant_type": "soft_score_space_probe", "status": "available", "num_regions": soft.shape[1], "source": "original_hard_grid weighted by Gaussian neighbors", "fallback_used": False})

    if SOURCE_TEST_EMBEDDINGS.exists():
        g3 = scores_from_embedding_npz(rows, SOURCE_TEST_EMBEDDINGS, groups=bit_groups_3x3())
        multi_parts = [base_scores, g3]
        names = [f"4x4_block_{i}" for i in range(16)] + [f"3x3_group_{i}" for i in range(9)]
        for name, payload in variants.items():
            if name.startswith("shifted_4x4_grid_dx"):
                multi_parts.append(payload["scores"])
                names.extend([f"{name}_block_{i}" for i in range(payload["scores"].shape[1])])
        multi = np.concatenate(multi_parts, axis=1).astype(np.float32)
        variants["multi_grid_ensemble"] = {
            "variant": "multi_grid_ensemble",
            "scores": multi,
            "region_names": names,
            "status": "available",
            "source": "original_4x4 + contiguous_3x3_embedding_groups + available_shifted_4x4",
            "rebuild_mode": "embedding_score_space_probe",
        }
        summary_rows.append({"variant": "multi_grid_ensemble", "variant_type": "multi_grid_score_space_probe", "status": "available", "num_regions": multi.shape[1], "source": "source embeddings plus available shifted variants", "fallback_used": False})
    else:
        audit["fallbacks"].append({"variant": "multi_grid_ensemble", "reason": f"missing {SOURCE_TEST_EMBEDDINGS}"})
        summary_rows.append({"variant": "multi_grid_ensemble", "variant_type": "multi_grid_score_space_probe", "status": "unavailable", "num_regions": 0, "source": "", "fallback_used": True, "fallback_reason": "source test embeddings missing"})

    audit["num_available_variants"] = sum(1 for row in summary_rows if row["status"] == "available")
    audit["num_unavailable_variants"] = sum(1 for row in summary_rows if row["status"] != "available")
    audit["note"] = "Image-level variants are recomputed through the existing hash model when possible; multi_grid and soft variants are explicitly score-space probes from real embeddings/scores."
    write_csv(ROOT / "results" / "alignment_variant_summary.csv", summary_rows)
    write_json(ROOT / "results" / "alignment_rebuild_audit.json", audit)
    return {"variants": variants, "summary_rows": summary_rows, "audit": audit}

