"""Smoke losses for feature-level DG adapter."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


LOSS_CONFIG = {
    "lambda_anchor": 1.0,
    "lambda_same": 1.0,
    "lambda_diff": 1.0,
    "lambda_active": 0.05,
    "lambda_quant": 0.01,
    "lambda_domain": 0.05,
    "margin": 0.60,
    "distance": "mean_abs_tanh_beta10",
    "DB1_final_used": False,
    "DB2_used": False,
}


def run() -> dict[str, Any]:
    write_json(ROOT / "results/loss_config_manifest.json", LOSS_CONFIG)
    return LOSS_CONFIG
