from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, CACHE_DIR, RESULTS_DIR, write_json
from .pair_table_loader import read_pair_table


FORMULA = "0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel"
ALPHA_SOFT = 0.05
ALPHA_TERNARY = 0.95
NORMALIZATION = "robust"
SOURCE_ID = "OFGv1_G2_multichannel_epoch001"
G2_TRAIN_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz"
G2_TEST_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/test_embeddings.npz"
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
NOBIN_CONFIG = NOBIN_ROOT / "configs/no_binarization_default.json"
DISTANCE_METRICS = NOBIN_ROOT / "src/distance_metrics.py"


def load_distance_metrics() -> Any:
    spec = importlib.util.spec_from_file_location("v2_nobin_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load distance metrics from {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_split(npz_path: Path) -> dict[str, Any]:
    data = np.load(npz_path, allow_pickle=True)
    z = None
    for key in ("prebinary_z", "embeddings", "z_prebinary", "raw_embeddings"):
        if key in data.files:
            z = np.asarray(data[key], dtype=np.float32)
            break
    if z is None:
        raise RuntimeError(f"no embedding field in {npz_path}")
    return {
        "z": z,
        "user_ids": np.asarray(data["user_ids"]).astype(str),
        "finger_ids": np.asarray(data["global_finger_ids"]).astype(str) if "global_finger_ids" in data.files else np.asarray(data["user_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str) if "image_paths" in data.files else np.asarray(data["paths"]).astype(str),
        "path": str(npz_path),
    }


def normalize_fit(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.median(arr)), max(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1e-8)


def normalize_apply(values: np.ndarray, fit: tuple[float, float]) -> np.ndarray:
    loc, scale = fit
    return ((np.asarray(values, dtype=np.float64) - float(loc)) / float(scale)).astype(np.float32)


def compute_component(dm: Any, split_data: dict[str, Any], pairs: dict[str, Any], selected: dict[str, np.ndarray], component: str) -> np.ndarray:
    specs = {
        "g2_soft_b10_sel": {
            "representation_type": "soft_tanh_beta",
            "beta": 10.0,
            "selected_dims_used": True,
            "effective_dim": 768,
        },
        "g2_ternary_t02_sel": {
            "representation_type": "ternary_code",
            "tau": 0.02,
            "selected_dims_used": True,
            "effective_dim": 768,
        },
    }
    distances, _effective = dm.compute_distance(
        split_data["z"],
        split_data["user_ids"],
        pairs["left"],
        pairs["right"],
        specs[component],
        selected_by_user=selected,
    )
    return distances.astype(np.float32)


def final_allpairs_table(dm: Any, test: dict[str, Any]) -> dict[str, Any]:
    left, right, labels = dm.all_pairs(test["user_ids"])
    return {
        "split": "final_allpairs",
        "path": "generated_all_pairs_from_g2_test_embeddings",
        "pair_id": [f"final_allpairs_{idx:08d}" for idx in range(int(len(labels)))],
        "left": left,
        "right": right,
        "label": labels.astype(np.int8),
        "enroll_id": [str(test["image_paths"][int(idx)]) for idx in left],
        "probe_id": [str(test["image_paths"][int(idx)]) for idx in right],
        "finger_id_enroll": [str(test["finger_ids"][int(idx)]) for idx in left],
        "finger_id_probe": [str(test["finger_ids"][int(idx)]) for idx in right],
    }


def write_teacher_table(
    path: Path,
    *,
    split: str,
    pairs: dict[str, Any],
    raw_soft: np.ndarray,
    raw_ternary: np.ndarray,
    soft: np.ndarray,
    ternary: np.ndarray,
    fusion: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pair_id",
        "split",
        "enroll_id",
        "probe_id",
        "finger_id_enroll",
        "finger_id_probe",
        "label",
        "g2_soft_b10_sel",
        "g2_ternary_t02_sel",
        "fusion_score",
        "g2_soft_b10_sel_raw",
        "g2_ternary_t02_sel_raw",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for idx in range(int(len(fusion))):
            writer.writerow(
                {
                    "pair_id": pairs["pair_id"][idx],
                    "split": split,
                    "enroll_id": pairs["enroll_id"][idx],
                    "probe_id": pairs["probe_id"][idx],
                    "finger_id_enroll": pairs["finger_id_enroll"][idx],
                    "finger_id_probe": pairs["finger_id_probe"][idx],
                    "label": int(pairs["label"][idx]),
                    "g2_soft_b10_sel": float(soft[idx]),
                    "g2_ternary_t02_sel": float(ternary[idx]),
                    "fusion_score": float(fusion[idx]),
                    "g2_soft_b10_sel_raw": float(raw_soft[idx]),
                    "g2_ternary_t02_sel_raw": float(raw_ternary[idx]),
                }
            )


def cache_paths() -> dict[str, Path]:
    return {
        "calibration": CACHE_DIR / "teacher_scores_calibration.csv",
        "validation": CACHE_DIR / "teacher_scores_validation.csv",
        "final_test": CACHE_DIR / "teacher_scores_final_test.csv",
        "final_allpairs": CACHE_DIR / "teacher_scores_final_allpairs.csv",
    }


def build_teacher_scores(*, force_rebuild_cache: bool = False) -> dict[str, Any]:
    paths = cache_paths()
    if not force_rebuild_cache and all(path.exists() for path in paths.values()):
        report = {
            "teacher_formula": FORMULA,
            "normalization": NORMALIZATION,
            "rebuilt": False,
            "cache_files": {key: str(path) for key, path in paths.items()},
            "final_test_used_for_training": False,
            "fallback_log": ["used existing v2 cache files"],
        }
        write_json(RESULTS_DIR / "teacher_score_builder_report.json", report)
        return report

    dm = load_distance_metrics()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    train = load_split(G2_TRAIN_NPZ)
    test = load_split(G2_TEST_NPZ)
    selected_train, selected_info_train = dm.selected_indices_by_user(train["user_ids"], config, int(train["z"].shape[1]))
    selected_test, selected_info_test = dm.selected_indices_by_user(test["user_ids"], config, int(test["z"].shape[1]))

    pair_tables = {
        "calibration": read_pair_table("calibration"),
        "validation": read_pair_table("validation"),
        "final_test": read_pair_table("final_test"),
        "final_allpairs": final_allpairs_table(dm, test),
    }

    raw: dict[str, dict[str, np.ndarray]] = {"g2_soft_b10_sel": {}, "g2_ternary_t02_sel": {}}
    for split, pairs in pair_tables.items():
        source = test if split.startswith("final") else train
        selected = selected_test if split.startswith("final") else selected_train
        for component in raw:
            raw[component][split] = compute_component(dm, source, pairs, selected, component)

    soft_fit = normalize_fit(raw["g2_soft_b10_sel"]["calibration"])
    ternary_fit = normalize_fit(raw["g2_ternary_t02_sel"]["calibration"])

    split_rows: dict[str, Any] = {}
    for split, pairs in pair_tables.items():
        soft = normalize_apply(raw["g2_soft_b10_sel"][split], soft_fit)
        ternary = normalize_apply(raw["g2_ternary_t02_sel"][split], ternary_fit)
        fusion = (ALPHA_SOFT * soft + ALPHA_TERNARY * ternary).astype(np.float32)
        write_teacher_table(
            paths[split],
            split=split,
            pairs=pairs,
            raw_soft=raw["g2_soft_b10_sel"][split],
            raw_ternary=raw["g2_ternary_t02_sel"][split],
            soft=soft,
            ternary=ternary,
            fusion=fusion,
        )
        split_rows[split] = {
            "path": str(paths[split]),
            "num_pairs": int(len(fusion)),
            "num_genuine": int(np.sum(pairs["label"] == 1)),
            "num_impostor": int(np.sum(pairs["label"] == 0)),
        }

    report = {
        "teacher_formula": FORMULA,
        "source_id": SOURCE_ID,
        "normalization": NORMALIZATION,
        "normalization_fit_split": "calibration",
        "alpha_soft": ALPHA_SOFT,
        "alpha_ternary": ALPHA_TERNARY,
        "fusion_weight_search": False,
        "rebuilt": True,
        "cache_files": {key: str(path) for key, path in paths.items()},
        "split_rows": split_rows,
        "normalization_params": {
            "g2_soft_b10_sel": {"loc": soft_fit[0], "scale": soft_fit[1]},
            "g2_ternary_t02_sel": {"loc": ternary_fit[0], "scale": ternary_fit[1]},
        },
        "selected_info_train": selected_info_train,
        "selected_info_test": selected_info_test,
        "final_test_used_for_training": False,
        "fallback_log": [
            "original pair-level teacher score tables were not found in old results",
            "rebuilt scores from G2 embeddings and copied distance/selection logic via local import by file path",
            "fixed alpha 0.05/0.95 was used; no fusion weight search was run",
        ],
    }
    write_json(RESULTS_DIR / "teacher_score_builder_report.json", report)
    return report

