"""Week11H PDS-pAUC feasibility spec.

This phase is a no-training decoder-aware feasibility gate. It calibrates a
soft surrogate of the current erasure-weighted KOST decoder before any future
PDS-pAUC training is allowed.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

sys.dont_write_bytecode = True


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK11A = BIO_ROOT / "newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1"
WEEK11D = BIO_ROOT / "newtry/KOST-CTM-Week11D-R1ReplayR1bA-v1"
WEEK11F = BIO_ROOT / "newtry/KOST-CTM-Week11F-R1bBGeometryLockedDiagnosticSpec-v1"
WEEK11G = BIO_ROOT / "newtry/KOST-CTM-Week11G-R1bBGeometryLockedExecution-v1"

INPUT_DIM = 1024
BIT_DIM = 768
SECURITY_BITS = 32
REP_COUNT = BIT_DIM // SECURITY_BITS
FOLDS = 3
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
R1BA_GAR = 0.4680989583333333
R1BA_FAR = 0.2091346153846154
R1BB_GAR = 0.35498046875
R1BB_FAR = 0.14276175213675213

DEFAULT_TAU_E = 0.05
DEFAULT_TAU_P = 0.08
TAU_E_GRID = [0.03, 0.05, 0.08]
TAU_P_GRID = [0.05, 0.08, 0.12]
ALPHA = 3.0
EPS = 1e-6

RUNS = [
    ("r0", "R0_WEEK9F_REPLAY"),
    ("r1", "R1_MINIMAL_A2_STE_STABLE"),
    ("r1ba", "R1b-A_Impostor_Guarded"),
    ("r1bb", "R1b-B_Geometry_Locked"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\", " db2")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week11H root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return _rel(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_json_safe(value), sort_keys=True)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key, "")) for key in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W11D = _load_module(WEEK11D / "src/week11d.py", "week11d_for_week11h")
W10B = W11D.W10B


class StableHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(INPUT_DIM),
            nn.Linear(INPUT_DIM, INPUT_DIM),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(INPUT_DIM, BIT_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested cuda but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_head_checkpoint(path: Path, device: torch.device) -> StableHead:
    _assert_no_db2(path)
    model = StableHead().to(device)
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def _predict_logits(model: nn.Module, z: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(z.astype(np.float32), dtype=torch.float32, device=device)
    logits = model(x)
    return logits.detach().cpu().numpy().astype(np.float32)


def _anchor_logits(bundle: dict[str, Any], split: str) -> np.ndarray:
    return W11D._anchor_logits(bundle, split)


def _hard_decode(bits: dict[str, np.ndarray], pairs: dict[str, np.ndarray], reliability: np.ndarray, split: str) -> dict[str, Any]:
    return W11D._decode_split(bits, pairs, reliability, split)


def _soft_keyed_transform(soft_bits: np.ndarray, helper_bits: int, key_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(key_seed)
    positions = rng.permutation(soft_bits.shape[1])[:helper_bits].astype(np.int32)
    mask = rng.integers(0, 2, size=helper_bits, dtype=np.uint8).astype(np.bool_)
    sign = np.where(mask, -1.0, 1.0).astype(np.float32)
    return soft_bits[:, positions].astype(np.float32) * sign[None, :], positions


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _soft_decode_split(
    logits: dict[str, np.ndarray],
    pairs: dict[str, np.ndarray],
    reliability: np.ndarray,
    split: str,
    tau_e: float,
    tau_p: float,
) -> dict[str, np.ndarray]:
    soft_bits = {key: np.tanh(ALPHA * value.astype(np.float32)) for key, value in logits.items()}
    keyed: dict[str, np.ndarray] = {}
    positions: np.ndarray | None = None
    for key, value in soft_bits.items():
        keyed[key], pos = _soft_keyed_transform(value, BIT_DIM, KEY_SEED)
        if positions is None:
            positions = pos
    if positions is None:
        raise RuntimeError("soft decoder positions were not generated")
    weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32).reshape(SECURITY_BITS, REP_COUNT)
    cutoff = np.quantile(weights, 0.35, axis=1, keepdims=True)
    keep = _sigmoid((weights - cutoff) / max(float(tau_e), EPS)).astype(np.float32)
    eff_w = keep * weights
    denom = np.maximum(eff_w.sum(axis=1), EPS)
    pair_index = pairs[split]
    left = pair_index["left"]
    right = pair_index["right"]
    diff = 0.5 * (1.0 - keyed[split][left] * keyed[split][right])
    diff = diff.reshape((-1, SECURITY_BITS, REP_COUNT))
    err_block = (diff * eff_w[None, :, :]).sum(axis=2) / denom[None, :]
    p_block = _sigmoid((0.5 - err_block) / max(float(tau_p), EPS)).astype(np.float64)
    log_p_accept = np.log(np.clip(p_block, EPS, 1.0)).sum(axis=1)
    p_accept = np.exp(log_p_accept)
    return {
        "p_accept": p_accept.astype(np.float64),
        "log_p_accept": log_p_accept.astype(np.float64),
        "p_block_mean": p_block.mean(axis=1).astype(np.float64),
    }


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return math.nan
    ar = _rankdata(a)
    br = _rankdata(b)
    if np.std(ar) <= 1e-12 or np.std(br) <= 1e-12:
        return math.nan
    return float(np.corrcoef(ar, br)[0, 1])


def _ece(prob: np.ndarray, target: np.ndarray, bins: int = 10) -> float:
    if len(prob) == 0:
        return math.nan
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(prob))
    out = 0.0
    for idx in range(bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (prob >= lo) & (prob <= hi if idx == bins - 1 else prob < hi)
        if not mask.any():
            continue
        out += (float(mask.sum()) / total) * abs(float(prob[mask].mean()) - float(target[mask].mean()))
    return float(out)


def _top_precision(prob: np.ndarray, target: np.ndarray, fraction: float) -> float:
    if len(prob) == 0:
        return math.nan
    k = max(1, int(math.ceil(float(fraction) * len(prob))))
    order = np.argsort(-prob, kind="mergesort")[:k]
    return float(target[order].mean()) if len(order) else math.nan


def _metrics(prob: np.ndarray, target: np.ndarray, hard_score: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    prob = np.asarray(prob, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    hard_score = np.asarray(hard_score, dtype=np.float64)
    labels = np.asarray(labels)
    imp = labels == 0
    out = {
        "pair_count": int(len(prob)),
        "accept_rate": float(target.mean()) if len(target) else math.nan,
        "p_accept_mean": float(prob.mean()) if len(prob) else math.nan,
        "p_accept_q90": float(np.quantile(prob, 0.90)) if len(prob) else math.nan,
        "p_accept_q99": float(np.quantile(prob, 0.99)) if len(prob) else math.nan,
        "ECE": _ece(prob, target),
        "Brier": float(np.mean((prob - target) ** 2)) if len(prob) else math.nan,
        "Spearman_p_accept_vs_hard_decoder_score": _spearman(prob, hard_score),
        "impostor_pair_count": int(imp.sum()),
        "impostor_true_accept_rate": float(target[imp].mean()) if imp.any() else math.nan,
        "top_1pct_impostor_precision_with_true_accept": _top_precision(prob[imp], target[imp], 0.01) if imp.any() else math.nan,
        "top_5pct_impostor_precision_with_true_accept": _top_precision(prob[imp], target[imp], 0.05) if imp.any() else math.nan,
    }
    return out


def _concat_payload(items: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = ("prob", "target", "hard_score", "labels")
    return {key: np.concatenate([x[key] for x in items], axis=0) if items else np.asarray([], dtype=np.float64) for key in keys}


def _collect_run_payloads(device: torch.device) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, np.ndarray]]], dict[str, Any]]:
    aggregate: dict[str, list[dict[str, np.ndarray]]] = {}
    run_split_records: list[dict[str, Any]] = []
    replay_summaries: dict[str, Any] = {}
    models = {
        "r1": [_load_head_checkpoint(WEEK11A / f"checkpoints/fold{fold}_R1_MINIMAL_A2_STE_STABLE.pt", device) for fold in range(FOLDS)],
        "r1ba": [_load_head_checkpoint(WEEK11D / f"checkpoints/fold{fold}_R1bA_ImpostorGuarded.pt", device) for fold in range(FOLDS)],
        "r1bb": [_load_head_checkpoint(WEEK11G / f"checkpoints/fold{fold}_R1bB_GeometryLocked.pt", device) for fold in range(FOLDS)],
    }
    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        logits_by_run: dict[str, dict[str, np.ndarray]] = {"r0": {}}
        bits_by_run: dict[str, dict[str, np.ndarray]] = {"r0": bundle["bits"]}
        for split in bundle["data"]:
            logits_by_run["r0"][split] = _anchor_logits(bundle, split)
        for run_key in ("r1", "r1ba", "r1bb"):
            logits_by_run[run_key] = {}
            bits_by_run[run_key] = {}
            for split in bundle["data"]:
                logits = _predict_logits(models[run_key][fold], bundle["data"][split]["z"], device)
                logits_by_run[run_key][split] = logits
                bits_by_run[run_key][split] = (logits >= 0.0).astype(np.bool_)
        for run_key, run_name in RUNS:
            reliability = W11D._train_reliability(bits_by_run[run_key], bundle["pairs"])
            for split_group, split_names in (
                ("train", ("current_train", "db1_train")),
                ("holdout", ("current_holdout", "db1_holdout")),
                ("db1_final_diagnostic", ("db1_final_diagnostic",)),
            ):
                hard_items: list[dict[str, np.ndarray]] = []
                for split in split_names:
                    hard = _hard_decode(bits_by_run[run_key], bundle["pairs"], reliability, split)
                    labels = np.asarray(bundle["pairs"][split]["labels"], dtype=np.int8)
                    hard_items.append(
                        {
                            "target": hard["accept"].astype(np.float64),
                            "hard_score": hard["score"].astype(np.float64),
                            "labels": labels.astype(np.float64),
                            "split": split,
                        }
                    )
                    for tau_e in TAU_E_GRID:
                        for tau_p in TAU_P_GRID:
                            soft = _soft_decode_split(logits_by_run[run_key], bundle["pairs"], reliability, split, tau_e, tau_p)
                            payload = {
                                "prob": soft["p_accept"],
                                "target": hard["accept"].astype(np.float64),
                                "hard_score": hard["score"].astype(np.float64),
                                "labels": labels.astype(np.float64),
                            }
                            key = f"{split_group}|{run_key}|{tau_e:.2f}|{tau_p:.2f}"
                            aggregate.setdefault(key, []).append(payload)
                            all_key = f"{split_group}|ALL|{tau_e:.2f}|{tau_p:.2f}"
                            aggregate.setdefault(all_key, []).append(payload)
                hard_metric = W11D._combine_metrics([_hard_decode(bits_by_run[run_key], bundle["pairs"], reliability, s)["metric"] for s in split_names])
                run_split_records.append(
                    {
                        "fold": fold,
                        "run": run_name,
                        "run_key": run_key,
                        "split_group": split_group,
                        "hard_GAR": hard_metric["gar"],
                        "hard_FAR": hard_metric["far"],
                        "pair_count": int(sum(len(x["target"]) for x in hard_items)),
                        "candidate_selection_uses_dev_only": split_group != "db1_final_diagnostic",
                        "DB1_final_used_for_decision": False,
                    }
                )
        replay_summaries["fold_count"] = FOLDS
    return run_split_records, aggregate, replay_summaries


def _aggregate_metric_rows(aggregate: dict[str, list[dict[str, np.ndarray]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, items in sorted(aggregate.items()):
        split_group, run_key, tau_e, tau_p = key.split("|")
        payload = _concat_payload(items)
        metric = _metrics(payload["prob"], payload["target"], payload["hard_score"], payload["labels"])
        row = {
            "split_group": split_group,
            "run_key": run_key,
            "tau_e": float(tau_e),
            "tau_p": float(tau_p),
        }
        row.update(metric)
        rows.append(row)
    return rows


def _select_temperature(rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_rows = [r for r in rows if r["split_group"] == "train" and r["run_key"] == "ALL"]
    if not train_rows:
        raise RuntimeError("no train-fold calibration rows available")
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in train_rows:
        ece = float(row["ECE"])
        brier = float(row["Brier"])
        spearman = float(row["Spearman_p_accept_vs_hard_decoder_score"])
        top1 = float(row["top_1pct_impostor_precision_with_true_accept"])
        top5 = float(row["top_5pct_impostor_precision_with_true_accept"])
        score = ece + brier + 0.10 * max(0.0, 0.60 - spearman) + 0.25 * max(0.0, 0.30 - top1) + 0.10 * max(0.0, 0.50 - top5)
        scored.append((score, row))
    scored.sort(key=lambda x: (x[0], x[1]["tau_e"], x[1]["tau_p"]))
    best = scored[0][1]
    payload = {
        "temperature_selection_uses_train_fold_only": True,
        "holdout_used_for_temperature_selection": False,
        "DB1_final_used_for_temperature_selection": False,
        "default_tau_e": DEFAULT_TAU_E,
        "default_tau_p": DEFAULT_TAU_P,
        "selected_tau_e": best["tau_e"],
        "selected_tau_p": best["tau_p"],
        "selection_objective": "min train ECE+Brier with Spearman/top-risk penalties",
        "selected_train_metrics": best,
    }
    return payload


def _selected_rows(rows: list[dict[str, Any]], tau_e: float, tau_p: float) -> list[dict[str, Any]]:
    return [r for r in rows if abs(float(r["tau_e"]) - tau_e) <= 1e-12 and abs(float(r["tau_p"]) - tau_p) <= 1e-12]


def _calibration_summary(rows: list[dict[str, Any]], selected: dict[str, Any]) -> dict[str, Any]:
    tau_e = float(selected["selected_tau_e"])
    tau_p = float(selected["selected_tau_p"])
    selected_rows = _selected_rows(rows, tau_e, tau_p)
    holdout_all = next(r for r in selected_rows if r["split_group"] == "holdout" and r["run_key"] == "ALL")
    hard_pass = (
        float(holdout_all["ECE"]) <= 0.05
        and float(holdout_all["Brier"]) <= 0.10
        and float(holdout_all["Spearman_p_accept_vs_hard_decoder_score"]) >= 0.60
        and float(holdout_all["top_1pct_impostor_precision_with_true_accept"]) >= 0.30
    )
    soft_pass = (
        float(holdout_all["top_5pct_impostor_precision_with_true_accept"]) >= 0.50
        and float(holdout_all["top_1pct_impostor_precision_with_true_accept"]) >= 0.20
        and float(holdout_all["Brier"]) <= 0.20
        and float(holdout_all["Spearman_p_accept_vs_hard_decoder_score"]) >= 0.40
    )
    grade = "hard_pass" if hard_pass else ("soft_pass" if soft_pass else "fail")
    return {
        "selected_tau_e": tau_e,
        "selected_tau_p": tau_p,
        "selected_train_metrics": selected["selected_train_metrics"],
        "temperature_selection_uses_train_fold_only": selected["temperature_selection_uses_train_fold_only"],
        "surrogate_calibration_grade": grade,
        "surrogate_calibration_pass": bool(hard_pass),
        "soft_pass_only": bool((not hard_pass) and soft_pass),
        "holdout_used_for_temperature_selection": False,
        "DB1_final_used_for_temperature_selection": False,
        "holdout_metrics_all_runs": holdout_all,
        "hard_pass_thresholds": {
            "ECE_max": 0.05,
            "Brier_max": 0.10,
            "Spearman_min": 0.60,
            "top_1pct_impostor_precision_min": 0.30,
        },
        "soft_pass_thresholds": {
            "top_5pct_impostor_precision_min": 0.50,
            "top_1pct_impostor_precision_min": 0.20,
            "Brier_max": 0.20,
            "Spearman_min": 0.40,
        },
    }


def _resource_audit(device: torch.device) -> dict[str, Any]:
    files = [
        _file_record(WEEK11G / "results/week11g_decision.json", "week11g_decision"),
        _file_record(WEEK11G / "results/r1bb_cv_eval_summary.json", "week11g_r1bb_summary"),
        _file_record(WEEK11G / "checkpoints/fold0_R1bB_GeometryLocked.pt", "week11g_fold0_r1bb_checkpoint"),
        _file_record(WEEK11G / "checkpoints/fold1_R1bB_GeometryLocked.pt", "week11g_fold1_r1bb_checkpoint"),
        _file_record(WEEK11G / "checkpoints/fold2_R1bB_GeometryLocked.pt", "week11g_fold2_r1bb_checkpoint"),
        _file_record(WEEK11D / "checkpoints/fold0_R1bA_ImpostorGuarded.pt", "week11d_fold0_r1ba_checkpoint"),
        _file_record(WEEK11D / "checkpoints/fold1_R1bA_ImpostorGuarded.pt", "week11d_fold1_r1ba_checkpoint"),
        _file_record(WEEK11D / "checkpoints/fold2_R1bA_ImpostorGuarded.pt", "week11d_fold2_r1ba_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold0_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold0_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold1_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold1_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold2_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold2_r1_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "week7a_current_a2_embeddings"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "week7a_db1_a2_embeddings"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table_diagnostic_only"),
    ]
    week11g = _read_json(WEEK11G / "results/week11g_decision.json")
    payload = {
        "phase": "week11h_pds_pauc_feasibility_spec",
        "timestamp_utc": _now(),
        "training_run": False,
        "spec_only": True,
        "device_for_frozen_replay": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "external_download": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "checkpoint_written": False,
        "raw_biometric_bits_written": False,
        "protected_templates_written": False,
        "helper_metadata_written": False,
        "pds_pauc_decoder_aware_repair_line": True,
        "not_r1b_continuation": True,
        "not_r2_r3_r4": True,
        "week11g_execution_pass": bool(week11g.get("week11g_execution_pass", False)),
        "week11g_r1bb_signal_grade": week11g.get("r1bb_signal_grade"),
        "week11g_recommend_stop_head_side_line": bool(week11g.get("recommend_stop_head_side_line", False)),
        "files": files,
    }
    payload["blocking_issue"] = any((not f["found"]) and f["required"] for f in files) or not payload["week11g_execution_pass"]
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11H resource audit failed")
    return payload


def _write_registries(calibration: dict[str, Any]) -> None:
    soft_decoder = {
        "BIT_DIM": BIT_DIM,
        "SECURITY_BITS": SECURITY_BITS,
        "rep_count": REP_COUNT,
        "decoder": "erasure_weighted",
        "erase_q": 0.35,
        "KEY_SEED": KEY_SEED,
        "WRONG_KEY_SEED": WRONG_KEY_SEED,
        "alpha": ALPHA,
        "default_tau_e": DEFAULT_TAU_E,
        "default_tau_p": DEFAULT_TAU_P,
        "selected_tau_e": calibration["selected_tau_e"],
        "selected_tau_p": calibration["selected_tau_p"],
        "soft_binary": "b = tanh(alpha * logits)",
        "soft_diff": "diff = 0.5 * (1 - b_left * b_right)",
        "soft_erasure": "keep = sigmoid((reliability - per-logical-bit q35) / tau_e)",
        "soft_block_pass": "p_block = sigmoid((0.5 - weighted_error_rate) / tau_p)",
        "p_accept_implementation": "log_domain",
        "log_p_accept": "sum(log(clamp(p_block, eps, 1.0)))",
        "eps": EPS,
        "mirrors_current_evaluator": True,
    }
    _write_json(RESULTS / "pds_soft_decoder_registry.json", soft_decoder)

    candidate = {
        "PDS-A1_minimal": {
            "initially_executable_if_week11h_hard_pass": True,
            "head": "Week11A StableHead",
            "input": "frozen A2 1024D",
            "init": "from scratch",
            "steps_per_fold": 1000,
            "seed_rule": "20260524 + fold",
            "optimizer": "AdamW",
            "lr": 2e-4,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
        },
        "PDS-A2_auxiliary": {
            "initially_executable": False,
            "allowed_only_after_A1_mechanism_signal": True,
            "adds": ["0.10 * L_RKD_imp", "0.10 * L_chunk_CVaR"],
        },
    }
    _write_json(RESULTS / "pds_training_candidate_registry.json", candidate)

    loss = {
        "PDS-A1_minimal": {
            "formula": "1.00 L_pd_bce + 0.40 L_pAUC + 0.30 L_masked_circle_xbm + lambda_same(t) L_same + 0.03 L_q + 0.05 L_bal",
            "lambda_same_schedule": {
                "steps_0_200": 0.02,
                "steps_200_600": "linear 0.02 -> 0.20",
                "steps_600_1000": "linear 0.20 -> 0.45",
            },
            "pAUC_target_FPR_band": "0.00-0.03",
            "masked_xbm": "train-fold only, p_accept-ranked impostor risk, no holdout/DB1 final/DB2",
        },
        "PDS-A2_auxiliary": {
            "disabled_until_A1_signal": True,
            "additional_terms": {"L_RKD_imp": 0.10, "L_chunk_CVaR": 0.10},
        },
    }
    _write_json(RESULTS / "pds_loss_registry.json", loss)

    metric_gate = {
        "week11h_surrogate_hard_pass": calibration["hard_pass_thresholds"],
        "week11h_surrogate_soft_pass": calibration["soft_pass_thresholds"],
        "week11i_A1_mechanism_positive": {
            "FAR_relative_reduction_vs_R1bB_min": 0.40,
            "FAR_relative_reduction_vs_R1bA_min": 0.60,
            "GAR_min": 0.28,
            "impostor_flip_min": 0.43,
            "block_accept_delta_vs_R0_max": 0.05,
            "chunk_distance_lt_0_20_rate_max": 0.04,
            "surrogate_ECE_max": 0.05,
            "wrong_key_no_key_not_degraded": True,
        },
        "week11i_A1_full_gate": {
            "GAR_min": 0.23,
            "FAR_max": 0.03,
            "impostor_flip_min": 0.45,
            "block_accept_delta_vs_R0_max": 0.02,
            "worst_fold_FAR_max": 0.05,
            "effective_rank_proxy_min": 24,
            "mean_abs_offdiag_bit_corr_max": 0.22,
            "wrong_key_GAR": 0,
            "primary_no_key_GAR": 0,
        },
    }
    _write_json(RESULTS / "pds_metric_gate_registry.json", metric_gate)

    forbidden = {
        "forbidden_in_week11h_and_initial_week11i": [
            "DB2",
            "DB1 final training/selection/decision",
            "joint decoder design",
            "new ECC",
            "teacher branch",
            "source consistency / DANN",
            "local ridge/orientation branch",
            "ranking auxiliary",
            "dynamic stored mask",
            "helper metadata",
            "raw biometric bits output",
            "protected template output",
            "best-by-holdout checkpoint selection",
            "R2/R3/R4",
        ],
        "DB1_final_role": "diagnostic_only",
        "candidate_selection_uses_dev_only": True,
    }
    _write_json(RESULTS / "pds_forbidden_scope_registry.json", forbidden)


def _write_lineage(resource: dict[str, Any]) -> None:
    week11g = _read_json(WEEK11G / "results/week11g_decision.json")
    payload = {
        "source_phase": "Week11G R1b-B Geometry-Locked Diagnostic Execution",
        "week11g_execution_pass": week11g.get("week11g_execution_pass"),
        "week11g_r1bb_signal_grade": week11g.get("r1bb_signal_grade"),
        "r0_baseline_GAR": BASELINE_GAR,
        "r0_baseline_FAR": BASELINE_FAR,
        "r1ba_failed_GAR": R1BA_GAR,
        "r1ba_failed_FAR": R1BA_FAR,
        "r1bb_failed_GAR": R1BB_GAR,
        "r1bb_failed_FAR": R1BB_FAR,
        "week11g_recommend_stop_head_side_line": week11g.get("recommend_stop_head_side_line"),
        "pds_pauc_decoder_aware_repair_line": True,
        "not_r1b_continuation": True,
        "not_r2_r3_r4": True,
        "resource_audit_ref": "results/resource_audit.json",
    }
    _write_json(RESULTS / "week11g_lineage_summary.json", payload)


def _write_decision(resource: dict[str, Any], calibration: dict[str, Any]) -> dict[str, Any]:
    grade = calibration["surrogate_calibration_grade"]
    allow_a1 = grade == "hard_pass"
    decision = {
        "week11h_pass": True,
        "training_run": False,
        "pds_pauc_decoder_aware_repair_line": True,
        "not_r1b_continuation": True,
        "not_r2_r3_r4": True,
        "surrogate_calibration_pass": bool(allow_a1),
        "surrogate_calibration_grade": grade,
        "allow_week11i_pds_a1_training": bool(allow_a1),
        "allow_week11i_pds_a2_auxiliary": False,
        "recommended_next_action": "Week11I_PDS_A1_minimal_training" if allow_a1 else ("PDS_surrogate_revision_spec" if grade == "soft_pass" else "paper_or_diagnostic_pack"),
        "allow_r2_r3_r4": False,
        "allow_joint_decoder_design": False,
        "candidate_selection_uses_dev_only": True,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "selected_tau_e": calibration["selected_tau_e"],
        "selected_tau_p": calibration["selected_tau_p"],
        "holdout_ECE": calibration["holdout_metrics_all_runs"]["ECE"],
        "holdout_Brier": calibration["holdout_metrics_all_runs"]["Brier"],
        "holdout_Spearman": calibration["holdout_metrics_all_runs"]["Spearman_p_accept_vs_hard_decoder_score"],
        "holdout_top_1pct_impostor_precision": calibration["holdout_metrics_all_runs"]["top_1pct_impostor_precision_with_true_accept"],
        "holdout_top_5pct_impostor_precision": calibration["holdout_metrics_all_runs"]["top_5pct_impostor_precision_with_true_accept"],
        "resource_audit_blocking_issue": resource["blocking_issue"],
    }
    _write_json(RESULTS / "week11h_decision.json", decision)
    return decision


def _write_report(decision: dict[str, Any], calibration: dict[str, Any], selected_rows: list[dict[str, Any]]) -> None:
    holdout = calibration["holdout_metrics_all_runs"]
    train = calibration["selected_train_metrics"]
    lines = [
        "# Week11H PDS-pAUC Feasibility Spec Report",
        "",
        "## Scope / Safety",
        "- training_run: False",
        "- PDS-pAUC is a new decoder-aware repair line, not R1b continuation and not R2/R3/R4.",
        "- DB2_accessed: False",
        "- DB1_final_used_for_training: False",
        "- DB1_final_used_for_selection: False",
        "- diagnostic_db1_final_used_for_decision: False",
        "- candidate_selection_uses_dev_only: True",
        "",
        "## Lineage",
        f"- R0 baseline GAR/FAR: {BASELINE_GAR:.12f} / {BASELINE_FAR:.12f}",
        f"- R1b-A failed GAR/FAR: {R1BA_GAR:.12f} / {R1BA_FAR:.12f}",
        f"- R1b-B failed GAR/FAR: {R1BB_GAR:.12f} / {R1BB_FAR:.12f}",
        "",
        "## Soft Decoder",
        f"- BIT_DIM / SECURITY_BITS / rep_count: {BIT_DIM} / {SECURITY_BITS} / {REP_COUNT}",
        "- decoder mirrored: erasure_weighted, 35% per-logical-bit soft erasure",
        "- p_accept implementation: log_domain",
        f"- selected tau_e / tau_p: {decision['selected_tau_e']} / {decision['selected_tau_p']}",
        "- temperature selection: train-fold calibration only; holdout evaluation-only; DB1 final diagnostic-only",
        "",
        "## Calibration",
        f"- train ECE/Brier/Spearman: {train['ECE']:.6f} / {train['Brier']:.6f} / {train['Spearman_p_accept_vs_hard_decoder_score']:.6f}",
        f"- train top-1%/top-5% impostor precision: {train['top_1pct_impostor_precision_with_true_accept']:.6f} / {train['top_5pct_impostor_precision_with_true_accept']:.6f}",
        f"- holdout ECE/Brier/Spearman: {holdout['ECE']:.6f} / {holdout['Brier']:.6f} / {holdout['Spearman_p_accept_vs_hard_decoder_score']:.6f}",
        f"- holdout top-1%/top-5% impostor precision: {holdout['top_1pct_impostor_precision_with_true_accept']:.6f} / {holdout['top_5pct_impostor_precision_with_true_accept']:.6f}",
        "",
        "## Decision",
        f"- week11h_pass: {decision['week11h_pass']}",
        f"- surrogate_calibration_grade: {decision['surrogate_calibration_grade']}",
        f"- surrogate_calibration_pass: {decision['surrogate_calibration_pass']}",
        f"- allow_week11i_pds_a1_training: {decision['allow_week11i_pds_a1_training']}",
        f"- allow_week11i_pds_a2_auxiliary: {decision['allow_week11i_pds_a2_auxiliary']}",
        f"- recommended_next_action: {decision['recommended_next_action']}",
        "- R2/R3/R4, DB2, joint decoder design, new ECC, teacher branch, helper metadata, raw bits, and protected template outputs remain locked.",
        "",
        "## Selected Tau Rows",
        "| split_group | run_key | ECE | Brier | Spearman | top1 impostor precision | top5 impostor precision |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in selected_rows:
        if row["run_key"] not in {"ALL", "r0", "r1", "r1ba", "r1bb"}:
            continue
        if row["split_group"] not in {"train", "holdout", "db1_final_diagnostic"}:
            continue
        lines.append(
            f"| {row['split_group']} | {row['run_key']} | {row['ECE']:.6f} | {row['Brier']:.6f} | "
            f"{row['Spearman_p_accept_vs_hard_decoder_score']:.6f} | "
            f"{row['top_1pct_impostor_precision_with_true_accept']:.6f} | "
            f"{row['top_5pct_impostor_precision_with_true_accept']:.6f} |"
        )
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "week11h_pds_pauc_feasibility_spec_report.md"
    _assert_write_scope(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(device_arg: str = "auto") -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    device = _device(device_arg)
    resource = _resource_audit(device)
    _write_lineage(resource)
    run_split_records, aggregate, _ = _collect_run_payloads(device)
    metric_rows = _aggregate_metric_rows(aggregate)
    selected = _select_temperature(metric_rows)
    calibration = _calibration_summary(metric_rows, selected)
    selected_rows = _selected_rows(metric_rows, calibration["selected_tau_e"], calibration["selected_tau_p"])

    _write_csv(RESULTS / "pds_temperature_calibration_audit.csv", [r for r in metric_rows if r["split_group"] == "train" and r["run_key"] == "ALL"])
    _write_csv(RESULTS / "pds_surrogate_calibration_audit.csv", selected_rows)
    _write_json(RESULTS / "pds_surrogate_calibration_summary.json", {**selected, **calibration, "hard_decode_run_split_records": run_split_records})
    _write_registries(calibration)
    decision = _write_decision(resource, calibration)
    _write_report(decision, calibration, selected_rows)
    return decision


if __name__ == "__main__":
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))
