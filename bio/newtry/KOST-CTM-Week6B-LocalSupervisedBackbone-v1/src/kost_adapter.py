"""Week6B KOST-compatible protected score adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT, WEEK2, eer_from_scores, labels_scores, read_csv_dicts, write_csv, write_json
from .candidate_registry import CANDIDATES


def _fwht(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32, copy=True)
    h = 1
    n = y.shape[1]
    while h < n:
        y = y.reshape(y.shape[0], -1, h * 2)
        a = y[:, :, :h].copy()
        b = y[:, :, h : h * 2].copy()
        y[:, :, :h] = a + b
        y[:, :, h : h * 2] = a - b
        y = y.reshape(y.shape[0], n)
        h *= 2
    return y / math.sqrt(n)


def protected_codes(z: np.ndarray, config: dict[str, Any], seed: int | None = None, fit_mask: np.ndarray | None = None) -> np.ndarray:
    kcfg = config.get("kost", {})
    m = int(kcfg.get("m", 768))
    q_scale = float(kcfg.get("q_scale", 32.0))
    seed = int(kcfg.get("key_seed", 20260523) if seed is None else seed)
    z = z.astype(np.float32)
    fit = z if fit_mask is None else z[fit_mask]
    z = (z - fit.mean(axis=0, keepdims=True)) / (fit.std(axis=0, keepdims=True) + 1e-6)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(z.shape[1],))
    perm = rng.permutation(z.shape[1])
    h = _fwht(z * signs[None, :])
    selected = h[:, perm[:m]]
    q = np.clip(np.round(selected * q_scale), -127, 127) / q_scale
    return np.tanh(q).astype(np.float32)


def _score_pairs(codes: np.ndarray, pairs: list[dict[str, str]], split: str, right_codes: np.ndarray | None = None) -> list[dict[str, Any]]:
    other = codes if right_codes is None else right_codes
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        i = int(pair["left_index"])
        j = int(pair["right_index"])
        score = float(np.mean(np.abs(codes[i] - other[j])))
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "left_index": i,
                "right_index": j,
                "label": int(pair["label"]),
                "score": score,
                "split": split,
            }
        )
    return rows


def _threshold_from_dev(cal_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]) -> tuple[float, float]:
    scores, labels = labels_scores(cal_rows + val_rows)
    return eer_from_scores(scores, labels)


def run(config: dict[str, Any], embedding_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = {
        "calibration": read_csv_dicts(WEEK2 / "pair_tables/pairs_calibration.csv"),
        "validation": read_csv_dicts(WEEK2 / "pair_tables/pairs_validation.csv"),
        "final_diagnostic": read_csv_dicts(WEEK2 / "pair_tables/pairs_final_test.csv"),
    }
    summaries: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        name = candidate["name"]
        npz = np.load(ROOT / "embeddings" / f"{name}_db1_embeddings.npz", allow_pickle=True)
        z = np.asarray(npz["prebinary_z"], dtype=np.float32)
        split_arr = np.asarray(npz["split"]).astype(str)
        fit_mask = np.isin(split_arr, ["calibration", "validation"])
        codes = protected_codes(z, config, fit_mask=fit_mask)
        alt_codes = protected_codes(z, config, seed=int(config.get("kost", {}).get("unknown_key_seed", 20260524)), fit_mask=fit_mask)
        out_dir = ROOT / "results" / name
        cal_rows = _score_pairs(codes, pairs["calibration"], "calibration")
        val_rows = _score_pairs(codes, pairs["validation"], "validation")
        final_rows = _score_pairs(codes, pairs["final_diagnostic"], "final_diagnostic")
        unknown_rows = _score_pairs(codes, pairs["calibration"], "calibration_unknown_key", right_codes=alt_codes)
        write_csv(out_dir / "kost_scores_calibration.csv", cal_rows, ["pair_id", "left_index", "right_index", "label", "score", "split"])
        write_csv(out_dir / "kost_scores_validation.csv", val_rows, ["pair_id", "left_index", "right_index", "label", "score", "split"])
        write_csv(out_dir / "kost_scores_final_diagnostic.csv", final_rows, ["pair_id", "left_index", "right_index", "label", "score", "split"])
        eer, threshold = _threshold_from_dev(cal_rows, val_rows)
        us, ul = labels_scores(unknown_rows)
        genuine_unknown_accept = float(((us <= threshold) & (ul == 1)).sum() / max(int((ul == 1).sum()), 1)) if len(us) else math.nan
        threshold_payload = {
            "candidate": name,
            "method": "H2_hadamard_q8_m768_style_key_gated_week6b_adapter",
            "score_direction": "lower_score_more_genuine",
            "threshold_fit": "DB1 calibration+validation only",
            "dev_eer": eer,
            "threshold": threshold,
            "m": int(config.get("kost", {}).get("m", 768)),
            "q_scale": float(config.get("kost", {}).get("q_scale", 32.0)),
            "DB1_final_used_for_threshold": False,
            "DB2_accessed": False,
            "unknown_key_genuine_accept_rate_dev": genuine_unknown_accept,
        }
        write_json(out_dir / "threshold.json", threshold_payload)
        summaries.append(
            {
                "candidate": name,
                "threshold": threshold,
                "dev_eer_from_adapter": eer,
                "unknown_key_genuine_accept_rate_dev": genuine_unknown_accept,
                "KG_applicable": True,
                "DB2_accessed": False,
            }
        )
    write_csv(ROOT / "results/kost_adapter_summary.csv", summaries, ["candidate", "threshold", "dev_eer_from_adapter", "unknown_key_genuine_accept_rate_dev", "KG_applicable", "DB2_accessed"])
    return summaries
