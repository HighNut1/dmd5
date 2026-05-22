from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT


H1_EVAL_SUMMARY = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/results/H1_datahub_score_soft_step6_100seed/eval_summary.json"
H1_TEST_NPZ = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/test_embeddings.npz"
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
NOBIN_CONFIG = NOBIN_ROOT / "configs/no_binarization_default.json"
DISTANCE_METRICS = NOBIN_ROOT / "src/distance_metrics.py"
FINAL_TEST_PAIRS = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_final_test.csv"


def load_distance_metrics() -> Any:
    spec = importlib.util.spec_from_file_location("v2_guardrail_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"], dtype=np.float32)
    return {
        "z": z,
        "bits": z >= 0.0,
        "user_ids": np.asarray(data["user_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str),
    }


def bit_flip_metrics(candidate_test_npz: Path) -> dict[str, Any]:
    base = load_npz(H1_TEST_NPZ)
    cand = load_npz(candidate_test_npz)
    if base["bits"].shape != cand["bits"].shape:
        raise RuntimeError(f"shape mismatch for bit flip metric: {base['bits'].shape} vs {cand['bits'].shape}")
    all_flip = float(np.mean(base["bits"] != cand["bits"]))
    dm = load_distance_metrics()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    selected, _info = dm.selected_indices_by_user(base["user_ids"], config, int(base["z"].shape[1]))
    selected_rates: list[float] = []
    for idx, user in enumerate(base["user_ids"]):
        sel = selected[str(user)]
        selected_rates.append(float(np.mean(base["bits"][idx, sel] != cand["bits"][idx, sel])))
    return {
        "bit_flip_vs_H1": all_flip,
        "selected_bit_flip_vs_H1": float(np.mean(selected_rates)),
    }


def read_final_pairs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left: list[int] = []
    right: list[int] = []
    label: list[int] = []
    with FINAL_TEST_PAIRS.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            left.append(int(row["left_index"]))
            right.append(int(row["right_index"]))
            label.append(int(row["label"]))
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64), np.asarray(label, dtype=np.int8)


def full_hamming(bits: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.mean(bits[left] != bits[right], axis=1, dtype=np.float32)


def fa_correction_proxy(candidate_test_npz: Path) -> dict[str, Any]:
    base = load_npz(H1_TEST_NPZ)
    cand = load_npz(candidate_test_npz)
    left, right, labels = read_final_pairs()
    h1_summary = json.loads(H1_EVAL_SUMMARY.read_text(encoding="utf-8"))
    threshold = float(h1_summary["full1024_gate"]["eer_threshold"])
    base_accept = full_hamming(base["bits"], left, right) <= threshold
    cand_accept = full_hamming(cand["bits"], left, right) <= threshold
    impostor = labels == 0
    new_fa = int(np.sum((~base_accept) & cand_accept & impostor))
    corrected_fa = int(np.sum(base_accept & (~cand_accept) & impostor))
    return {
        "fa_proxy_threshold_source": "H1 full1024 EER threshold",
        "fa_proxy_threshold": threshold,
        "new_FA_count": new_fa,
        "corrected_FA_count": corrected_fa,
    }


def merge_guardrail_metrics(candidate_test_npz: Path) -> dict[str, Any]:
    return {
        **bit_flip_metrics(candidate_test_npz),
        **fa_correction_proxy(candidate_test_npz),
    }


def h1_baseline_eval_row(candidate_name: str = "H1_baseline_no_train") -> dict[str, Any]:
    summary = json.loads(H1_EVAL_SUMMARY.read_text(encoding="utf-8"))
    return {
        "candidate": str(candidate_name),
        "scope": "none",
        "steps": 0,
        "lr": 0.0,
        "Final-D4 EER": float(summary["final_d4"]["ctm_weighted_eer"]),
        "full1024": float(summary["full1024_gate"]["eer"]),
        "allpairs": float(summary["allpairs"]["eer"]),
        "unknown": float(summary["final_d4"]["unknown_key_eer"]),
        "revocation": float(summary["final_d4"]["revocation_unlinkability"]),
        "deploy": bool(summary["passes"]["deploy_candidate"]),
        "overlap_proxy": float(summary["allpairs"]["overlap_proxy"]),
        "bit_flip_vs_H1": 0.0,
        "selected_bit_flip_vs_H1": 0.0,
        "new_FA_count": 0,
        "corrected_FA_count": 0,
        "status": "baseline",
    }


def eval_summary_to_row(candidate: dict[str, Any], eval_summary: dict[str, Any], guardrails: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate": candidate["name"],
        "scope": candidate["scope"],
        "steps": int(candidate["steps"]),
        "lr": float(candidate["lr"]),
        "Final-D4 EER": float(eval_summary["final_d4"]["ctm_weighted_eer"]),
        "full1024": float(eval_summary["full1024_gate"]["eer"]),
        "allpairs": float(eval_summary["allpairs"]["eer"]),
        "unknown": float(eval_summary["final_d4"]["unknown_key_eer"]),
        "revocation": float(eval_summary["final_d4"]["revocation_unlinkability"]),
        "deploy": bool(eval_summary["passes"]["deploy_candidate"]),
        "overlap_proxy": float(eval_summary["allpairs"]["overlap_proxy"]),
        **guardrails,
        "status": "evaluated",
    }
