"""Apply unchanged H2/KG-style KOST adapter to Week7A embeddings."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, WEEK2, eer_from_scores, labels_scores, project_path, read_csv_dicts, write_csv, write_json


def _fwht(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32, copy=True)
    n = y.shape[1]
    h = 1
    while h < n:
        y = y.reshape(y.shape[0], -1, h * 2)
        a = y[:, :, :h].copy()
        b = y[:, :, h : h * 2].copy()
        y[:, :, :h] = a + b
        y[:, :, h : h * 2] = a - b
        y = y.reshape(y.shape[0], n)
        h *= 2
    return y / math.sqrt(n)


def _selected_dims(config: dict[str, Any]) -> list[int] | None:
    path = project_path(config["paths"].get("true_selected_dims", ""))
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    dims = data.get("dims")
    return [int(x) for x in dims[: int(config["kost"].get("m", 768))]] if dims else None


def _fit_params(z_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return z_fit.mean(axis=0, keepdims=True), z_fit.std(axis=0, keepdims=True) + 1e-6


def _codes(z: np.ndarray, mean: np.ndarray, std: np.ndarray, config: dict[str, Any], seed: int | None = None) -> np.ndarray:
    z = (z.astype(np.float32) - mean) / std
    rng = np.random.default_rng(int(config["kost"].get("key_seed", 20260523) if seed is None else seed))
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(z.shape[1],))
    h = _fwht(z * signs[None, :])
    dims = _selected_dims(config)
    if dims is None:
        dims = rng.permutation(z.shape[1])[: int(config["kost"].get("m", 768))].tolist()
    q = np.clip(np.round(h[:, dims] * float(config["kost"].get("q_scale", 32.0))), -127, 127) / float(config["kost"].get("q_scale", 32.0))
    return np.tanh(q).astype(np.float32)


def _dynamic_pairs(paths: np.ndarray, fingers: np.ndarray, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = len(paths)
    for i in range(n):
        for j in range(i + 1, n):
            rows.append({"pair_id": f"{split}_{i}_{j}", "left_index": i, "right_index": j, "label": int(fingers[i] == fingers[j]), "split": split})
    return rows


def _final_pairs_for_paths(paths: np.ndarray) -> list[dict[str, Any]]:
    index = {str(p): i for i, p in enumerate(paths)}
    rows: list[dict[str, Any]] = []
    for row in read_csv_dicts(WEEK2 / "pair_tables/pairs_final_test.csv"):
        if row["left_path"] in index and row["right_path"] in index:
            rows.append({"pair_id": row["pair_id"], "left_index": index[row["left_path"]], "right_index": index[row["right_path"]], "label": int(row["label"]), "split": "db1_final_diagnostic"})
    return rows


def _score_pairs(codes: np.ndarray, pairs: list[dict[str, Any]], split: str, other: np.ndarray | None = None) -> list[dict[str, Any]]:
    right = codes if other is None else other
    rows = []
    for pair in pairs:
        i = int(pair["left_index"])
        j = int(pair["right_index"])
        rows.append({"pair_id": pair["pair_id"], "left_index": i, "right_index": j, "label": int(pair["label"]), "score": float(np.mean(np.abs(codes[i] - right[j]))), "split": split})
    return rows


def run(config: dict[str, Any], registry: dict[str, Any], export_summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = sorted({r["group"] for r in export_summary})
    summaries = []
    for group in groups:
        cur = np.load(ROOT / "embeddings" / f"{group}_current_inner_val.npz", allow_pickle=True)
        db1 = np.load(ROOT / "embeddings" / f"{group}_db1_inner_val.npz", allow_pickle=True)
        final = np.load(ROOT / "embeddings" / f"{group}_db1_final_diagnostic.npz", allow_pickle=True)
        z_fit = np.concatenate([cur["prebinary_z"], db1["prebinary_z"]], axis=0)
        mean, std = _fit_params(z_fit)
        cur_codes = _codes(cur["prebinary_z"], mean, std, config)
        db1_codes = _codes(db1["prebinary_z"], mean, std, config)
        final_codes = _codes(final["prebinary_z"], mean, std, config)
        db1_alt = _codes(db1["prebinary_z"], mean, std, config, seed=int(config["kost"].get("unknown_key_seed", 20260524)))
        cur_pairs = _dynamic_pairs(cur["image_paths"], cur["finger_ids"], "current_inner")
        db1_pairs = _dynamic_pairs(db1["image_paths"], db1["finger_ids"], "db1_inner")
        final_pairs = _final_pairs_for_paths(final["image_paths"])
        cur_rows = _score_pairs(cur_codes, cur_pairs, "current_inner")
        db1_rows = _score_pairs(db1_codes, db1_pairs, "db1_inner")
        final_rows = _score_pairs(final_codes, final_pairs, "db1_final_diagnostic")
        out_dir = ROOT / "results" / group
        write_csv(out_dir / "scores_current_inner.csv", cur_rows, ["pair_id", "left_index", "right_index", "label", "score", "split"])
        write_csv(out_dir / "scores_db1_inner.csv", db1_rows, ["pair_id", "left_index", "right_index", "label", "score", "split"])
        write_csv(out_dir / "scores_db1_final_diagnostic.csv", final_rows, ["pair_id", "left_index", "right_index", "label", "score", "split"])
        dev_scores, dev_labels = labels_scores(cur_rows + db1_rows)
        dev_eer, threshold = eer_from_scores(dev_scores, dev_labels)
        unknown_rows = _score_pairs(db1_codes, db1_pairs, "db1_inner_unknown_key", other=db1_alt)
        us, ul = labels_scores(unknown_rows)
        unknown_accept = float(((us <= threshold) & (ul == 1)).sum() / max(int((ul == 1).sum()), 1)) if len(us) else math.nan
        threshold_payload = {
            "group": group,
            "score_direction": "lower_score_more_genuine",
            "threshold_fit": "current_inner_val + db1_inner_val only",
            "threshold": threshold,
            "dev_eer": dev_eer,
            "selected_dims_source": config["paths"].get("true_selected_dims"),
            "KOST_adapter": "H2/KG-style key-gated smoke adapter; old wrapper not modified",
            "DB1_final_used_for_threshold": False,
            "DB2_accessed": False,
            "unknown_key_genuine_accept_rate": unknown_accept,
        }
        write_json(out_dir / "threshold.json", threshold_payload)
        summaries.append({"group": group, "threshold": threshold, "dev_eer": dev_eer, "unknown_key_genuine_accept_rate": unknown_accept, "KG_applicable": True, "DB2_accessed": False})
    write_csv(ROOT / "results/kost_adapter_summary.csv", summaries, ["group", "threshold", "dev_eer", "unknown_key_genuine_accept_rate", "KG_applicable", "DB2_accessed"])
    return summaries

