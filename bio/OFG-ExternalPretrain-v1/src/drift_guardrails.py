from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .eval_frozen_d4 import build_reliability_from_profile, select_confidence_chaos_bits


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8)
    return np.sum(a * b, axis=1) / denom


def selected_indices_for_samples(data: dict[str, np.ndarray], config: dict[str, Any]) -> list[np.ndarray]:
    final_cfg = json.loads(Path(config["final_d4_config"]).read_text(encoding="utf-8")).get("final_d4", {})
    g_count = int(final_cfg.get("G", 768))
    eta = float(final_cfg.get("eta", 0.04))
    order = int(final_cfg.get("order", 6))
    burn_in = int(final_cfg.get("burn_in", 100))
    seed_prefix = str(config.get("d4_seed_prefix") or final_cfg.get("seed_prefix", "stability"))
    ctm_seed = f"chaotic_system_cui_3_v1_kc_nct_v1::ctm::{seed_prefix}_000::v1"
    reliability, _info = build_reliability_from_profile(Path(config["profile_cache"]))
    user_ids = data["user_ids"].astype(str)
    dim = int(data["prebinary_z"].shape[1])
    cache: dict[str, np.ndarray] = {}
    out: list[np.ndarray] = []
    for user in user_ids:
        if user not in cache:
            cache[user] = select_confidence_chaos_bits(user, ctm_seed, dim, g_count, reliability, eta, order, burn_in)
        out.append(cache[user])
    return out


def evaluate_drift(group: str, checkpoint_tag: str, test_npz: Path, r0_test_npz: Path, config: dict[str, Any]) -> dict[str, Any]:
    data = load_npz(test_npz)
    base = load_npz(r0_test_npz)
    z = data["prebinary_z"].astype(np.float32)
    z0 = base["prebinary_z"].astype(np.float32)
    bits = z >= 0
    bits0 = z0 >= 0
    selected = selected_indices_for_samples(data, config)
    selected_flips = []
    selected_near_zero = []
    selected_balance = []
    for idx, sel in enumerate(selected):
        selected_flips.append(float(np.mean(bits[idx, sel] != bits0[idx, sel])))
        selected_near_zero.append(float(np.mean(np.abs(z[idx, sel]) < 0.05)))
        selected_balance.append(float(abs(np.mean((bits[idx, sel].astype(np.float32) * 2.0) - 1.0))))
    row = {
        "group": group,
        "checkpoint_tag": checkpoint_tag,
        "bit_flip_vs_R0": float(np.mean(bits != bits0)),
        "selected_bit_flip_vs_R0": float(np.mean(selected_flips)),
        "z_cosine_vs_R0": float(np.mean(cosine_rows(z, z0))),
        "near_zero_ratio": float(np.mean(np.abs(z) < 0.05)),
        "selected_near_zero_ratio": float(np.mean(selected_near_zero)),
        "bit_balance": float(abs(np.mean((bits.astype(np.float32) * 2.0) - 1.0))),
        "selected_bit_balance": float(np.mean(selected_balance)),
    }
    append_csv(
        Path(config["experiment_root"]) / "results" / "drift_guardrails.csv",
        row,
        ["group", "checkpoint_tag", "bit_flip_vs_R0", "selected_bit_flip_vs_R0", "z_cosine_vs_R0", "near_zero_ratio", "selected_near_zero_ratio", "bit_balance", "selected_bit_balance"],
    )
    return row

