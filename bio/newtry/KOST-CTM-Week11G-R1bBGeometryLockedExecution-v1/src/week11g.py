"""Week11G R1b-B Geometry-Locked diagnostic execution.

This phase trains only the Week11F pre-registered R1b-B head-side diagnostic.
It reuses the Week11D replay/evaluator utilities, but writes only under the
Week11G directory.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.dont_write_bytecode = True


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints"

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK11A = BIO_ROOT / "newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1"
WEEK11D = BIO_ROOT / "newtry/KOST-CTM-Week11D-R1ReplayR1bA-v1"
WEEK11F = BIO_ROOT / "newtry/KOST-CTM-Week11F-R1bBGeometryLockedDiagnosticSpec-v1"

INPUT_DIM = 1024
BIT_DIM = 768
FOLDS = 3
SECURITY_BITS = 32
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
R1_GAR = 0.455078125
R1_FAR = 0.19150641025641027
R1BA_GAR = 0.4680989583333333
R1BA_FAR = 0.2091346153846154

STEPS = 800
LOG_STEPS = {1, 200, 400, 800}
ANCHOR_IDENTITIES_PER_STEP = 16
BETA = 3.0

R1BB_CONFIG = {
    "candidate": "R1b-B_Geometry_Locked_Stable_Code",
    "method_short_name": "GL-R1b",
    "input": "frozen A2 1024D",
    "head": ["LayerNorm(1024)", "Linear(1024,1024)", "GELU", "Dropout(0.05)", "Linear(1024,768)"],
    "init": "from_scratch",
    "warm_start_from_failed_R1_or_R1bA": False,
    "beta": BETA,
    "eval_binary": "sign(logits)",
    "steps": STEPS,
    "optimizer": "AdamW",
    "lr": 2e-4,
    "lr_min": 2e-5,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "warmup_steps": 50,
    "schedule": "linear_warmup_cosine_decay",
    "geom_delta": 0.02,
    "loss_weights": {
        "lambda_imp_rand": 0.80,
        "lambda_RKD_distance": 0.50,
        "lambda_RKD_angle": 0.20,
        "lambda_geom_imp_asymmetric": 0.80,
        "lambda_q": 0.03,
        "lambda_bal": 0.05,
    },
    "sample_plan": "16 anchor identities * (1 positive + 1 random impostor + 1 teacher-hard impostor + 1 teacher-easy impostor)",
    "forbidden": [
        "R1b-A+B",
        "confirmatory seed in same run",
        "block-level surrogate",
        "chunk loss",
        "protected-domain hard sampler",
        "R2/R3/R4",
        "teacher branch",
        "DB2",
        "DB1 final training/selection/decision",
        "source consistency loss / DANN",
        "local ridge/orientation branch",
        "ranking auxiliary",
        "dynamic stored mask",
        "helper metadata",
        "calibration module",
        "best-by-holdout checkpoint selection",
        "raw biometric bits / protected templates output",
    ],
}


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W11D = _load_module(WEEK11D / "src/week11d.py", "week11d_for_week11g")
W10B = W11D.W10B


StableHead = W11D.StableHead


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
        raise RuntimeError(f"refusing to write outside Week11G root: {path}") from exc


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


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_json_safe(value), sort_keys=True)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested cuda but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _lr_for_step(step: int) -> float:
    base = float(R1BB_CONFIG["lr"])
    min_lr = float(R1BB_CONFIG["lr_min"])
    warmup = int(R1BB_CONFIG["warmup_steps"])
    if step <= warmup:
        return base * step / max(warmup, 1)
    progress = (step - warmup) / max(STEPS - warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return min_lr + (base - min_lr) * cosine


def _lambda_same(step: int) -> float:
    if step <= 200:
        return 0.05
    if step <= 500:
        return 0.05 + (0.35 - 0.05) * ((step - 200) / 300.0)
    return 0.35 + (0.70 - 0.35) * ((step - 500) / 300.0)


def _pair_dist(soft: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.zeros((0,), dtype=soft.dtype, device=soft.device)
    corr = (soft[pairs[:, 0]] * soft[pairs[:, 1]]).mean(dim=1)
    return (1.0 - corr) / 2.0


def _cov_loss(soft: torch.Tensor) -> torch.Tensor:
    centered = soft - soft.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / max(int(soft.shape[0] - 1), 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).mean()


def _rkd_angle_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    if student.shape[0] < 3:
        return torch.zeros((), dtype=student.dtype, device=student.device)
    sd = student[:, None, :] - student[None, :, :]
    td = teacher[:, None, :] - teacher[None, :, :]
    sn = F.normalize(sd, p=2, dim=-1, eps=1e-8)
    tn = F.normalize(td, p=2, dim=-1, eps=1e-8)
    s_angle = torch.einsum("ijd,ikd->ijk", sn, sn)
    t_angle = torch.einsum("ijd,ikd->ijk", tn, tn)
    return F.smooth_l1_loss(s_angle, t_angle)


def _resource_audit(device: torch.device) -> dict[str, Any]:
    files = [
        _file_record(WEEK11F / "results/week11f_decision.json", "week11f_decision"),
        _file_record(WEEK11F / "results/r1bb_loss_schedule_registry.json", "week11f_loss_registry"),
        _file_record(WEEK11F / "results/r1bb_metric_gate_registry.json", "week11f_metric_gate_registry"),
        _file_record(WEEK11F / "results/r1bb_execution_policy_registry.json", "week11f_execution_policy_registry"),
        _file_record(WEEK11F / "results/r1bb_forbidden_scope_registry.json", "week11f_forbidden_scope_registry"),
        _file_record(WEEK11D / "results/r1_replay_summary.json", "week11d_r1_replay_summary"),
        _file_record(WEEK11D / "results/r1ba_cv_eval_summary.json", "week11d_r1ba_summary"),
        _file_record(WEEK11D / "checkpoints/fold0_R1bA_ImpostorGuarded.pt", "week11d_fold0_r1ba_checkpoint"),
        _file_record(WEEK11D / "checkpoints/fold1_R1bA_ImpostorGuarded.pt", "week11d_fold1_r1ba_checkpoint"),
        _file_record(WEEK11D / "checkpoints/fold2_R1bA_ImpostorGuarded.pt", "week11d_fold2_r1ba_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold0_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold0_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold1_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold1_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold2_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold2_r1_checkpoint"),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_fold_manifest"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "week7a_current_a2_embeddings"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "week7a_db1_a2_embeddings"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table_diagnostic_only"),
    ]
    week11f = _read_json(WEEK11F / "results/week11f_decision.json")
    payload = {
        "phase": "week11g_r1bb_geometry_locked_execution",
        "timestamp_utc": _now(),
        "training_run": True,
        "training_scope": "R1b-B Geometry-Locked head only",
        "backbone_training": False,
        "candidate_training": True,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_fallback_used": bool(device.type == "cpu"),
        "external_download": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "candidate_selection_uses_dev_only": True,
        "primary_protocol": "Week9F native identity-disjoint CV holdout",
        "week11f_pass": bool(week11f.get("week11f_pass", False)),
        "week11f_allow_week11g_r1bb_execution": bool(week11f.get("allow_week11g_r1bb_execution", False)),
        "allow_a_plus_b": False,
        "allow_block_level_surrogate": False,
        "allow_chunk_loss": False,
        "allow_protected_domain_hard_sampler": False,
        "allow_r2_r3_r4": False,
        "files": files,
    }
    payload["blocking_issue"] = (
        any((not f["found"]) and f["required"] for f in files)
        or not payload["week11f_pass"]
        or not payload["week11f_allow_week11g_r1bb_execution"]
        or bool(week11f.get("allow_r2_r3_r4", True))
        or bool(week11f.get("allow_block_level_surrogate", True))
        or bool(week11f.get("allow_chunk_loss", True))
        or bool(week11f.get("allow_protected_domain_hard_sampler", True))
    )
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11G resource audit failed")
    return payload


def _run_replays(device: torch.device) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    bundles: dict[int, dict[str, Any]] = {}
    details: dict[int, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        bundles[fold] = bundle
        r0_eval = W11D._r0_evaluate_fold(bundle)
        r1_model = W11D._load_head_checkpoint(WEEK11A / f"checkpoints/fold{fold}_R1_MINIMAL_A2_STE_STABLE.pt", device)
        r1_bits = W11D._bits_for_model(r1_model, bundle, device)
        r1_eval = W11D._evaluate_bits(r1_bits, bundle)
        r1ba_model = W11D._load_head_checkpoint(WEEK11D / f"checkpoints/fold{fold}_R1bA_ImpostorGuarded.pt", device)
        r1ba_bits = W11D._bits_for_model(r1ba_model, bundle, device)
        r1ba_eval = W11D._evaluate_bits(r1ba_bits, bundle)
        r0_eval["bits"] = bundle["bits"]
        r1_eval["bits"] = r1_bits
        r1ba_eval["bits"] = r1ba_bits
        for eval_payload in (r0_eval, r1_eval, r1ba_eval):
            eval_payload["pairs"] = bundle["pairs"]
        for run_name, eval_payload in (
            ("R0_WEEK9F_REPLAY", r0_eval),
            ("R1_MINIMAL_A2_STE_STABLE_REPLAY", r1_eval),
            ("R1b-A_REPLAY", r1ba_eval),
        ):
            rows.append(
                {
                    "run": run_name,
                    "fold": fold,
                    "holdout_GAR": eval_payload["holdout_metric"]["gar"],
                    "holdout_FAR": eval_payload["holdout_metric"]["far"],
                    "diag_GAR": eval_payload["diag_metric"]["gar"],
                    "diag_FAR": eval_payload["diag_metric"]["far"],
                    "wrong_key_GAR": eval_payload["wrong_metric"]["gar"],
                    "wrong_key_FAR": eval_payload["wrong_metric"]["far"],
                    "primary_no_key_GAR": 0.0,
                    "current_holdout_genuine_flip": eval_payload["cur_flip"]["genuine_flip"],
                    "db1_holdout_genuine_flip": eval_payload["db1_flip"]["genuine_flip"],
                    "current_holdout_impostor_flip": eval_payload["cur_flip"]["impostor_flip"],
                    "db1_holdout_impostor_flip": eval_payload["db1_flip"]["impostor_flip"],
                }
            )
        details[fold] = {"r0": r0_eval, "r1_replay": r1_eval, "r1ba": r1ba_eval}

    _, r0_summary = W11D._summarize_eval(details, "r0", "R0_WEEK9F_REPLAY", {"holdout_genuine_flip": 0.37837897406684035})
    r0_summary["GAR_tolerance_pass"] = abs(r0_summary["holdout_GAR"] - BASELINE_GAR) <= 0.005
    r0_summary["FAR_tolerance_pass"] = abs(r0_summary["holdout_FAR"] - BASELINE_FAR) <= 0.002
    _, r1_summary = W11D._summarize_eval(details, "r1_replay", "R1_MINIMAL_A2_STE_STABLE_REPLAY", r0_summary)
    _, r1ba_summary = W11D._summarize_eval(details, "r1ba", "R1b-A_REPLAY", r0_summary)

    r0_block = W11D._block_distribution(details, "r0", label_value=0)
    r1_block = W11D._block_distribution(details, "r1_replay", label_value=0)
    r1ba_block = W11D._block_distribution(details, "r1ba", label_value=0)
    r1_summary["impostor_block_accept_delta_vs_R0"] = float(r1_block["accept_rate"] - r0_block["accept_rate"])
    r1ba_summary["impostor_block_accept_delta_vs_R0"] = float(r1ba_block["accept_rate"] - r0_block["accept_rate"])

    recorded = _read_json(WEEK11A / "results/r1_cv_eval_summary.json")
    r1_replay_pass = (
        abs(r1_summary["holdout_GAR"] - float(recorded.get("holdout_GAR", math.nan))) <= 1e-6
        and abs(r1_summary["holdout_FAR"] - float(recorded.get("holdout_FAR", math.nan))) <= 1e-6
        and bool(r0_summary["GAR_tolerance_pass"])
        and bool(r0_summary["FAR_tolerance_pass"])
        and r1_summary["wrong_key_GAR"] == 0.0
        and r1_summary["primary_no_key_GAR"] == 0.0
    )
    payload = {
        "phase": "week11g_r1_replay_hard_gate",
        "r0_replay_GAR": r0_summary["holdout_GAR"],
        "r0_replay_FAR": r0_summary["holdout_FAR"],
        "r0_replay_GAR_tolerance_pass": r0_summary["GAR_tolerance_pass"],
        "r0_replay_FAR_tolerance_pass": r0_summary["FAR_tolerance_pass"],
        "r1_replay_GAR": r1_summary["holdout_GAR"],
        "r1_replay_FAR": r1_summary["holdout_FAR"],
        "r1_replay_impostor_flip": r1_summary["holdout_impostor_flip"],
        "r1_replay_effective_rank": r1_summary["effective_rank_proxy"],
        "r1_replay_block_accept_delta_vs_R0": r1_summary["impostor_block_accept_delta_vs_R0"],
        "r1ba_replay_GAR": r1ba_summary["holdout_GAR"],
        "r1ba_replay_FAR": r1ba_summary["holdout_FAR"],
        "r1ba_replay_block_accept_delta_vs_R0": r1ba_summary["impostor_block_accept_delta_vs_R0"],
        "r1_replay_wrong_key_GAR": r1_summary["wrong_key_GAR"],
        "r1_replay_primary_no_key_GAR": r1_summary["primary_no_key_GAR"],
        "recorded_week11a_R1_GAR": recorded.get("holdout_GAR"),
        "recorded_week11a_R1_FAR": recorded.get("holdout_FAR"),
        "r1_replay_metric_tolerance": 1e-6,
        "r1_replay_pass": bool(r1_replay_pass),
        "candidate_selection_uses_dev_only": True,
        "DB1_final_used_for_decision": False,
        "DB2_accessed": False,
    }
    _write_csv(RESULTS / "r1_replay_summary.csv", rows)
    _write_json(RESULTS / "r1_replay_summary.json", payload)
    if not r1_replay_pass:
        raise RuntimeError("R1 replay hard gate failed; refusing R1b-B training")
    return bundles, details, r0_summary, r1_summary, r1ba_summary


def _train_arrays(bundle: dict[str, Any]) -> dict[str, Any]:
    return W11D._train_arrays(bundle)


def _build_relation_cache(arrays: dict[str, Any], fold: int) -> dict[str, Any]:
    z = np.asarray(arrays["z"], dtype=np.float32)
    anchor = np.asarray(arrays["anchor"], dtype=np.float32)
    source = np.asarray(arrays["source"], dtype=object)
    finger = np.asarray(arrays["finger"], dtype=object)
    relation_source = "R0_C0_logits"
    fallback_used = False
    fallback_reason = ""
    if anchor.ndim != 2 or anchor.shape[1] != BIT_DIM:
        relation_source = "A2_embeddings_fallback"
        fallback_used = True
        fallback_reason = f"unexpected R0/C0 anchor shape: {anchor.shape}"
        teacher_repr = z
        teacher_norm = teacher_repr / np.maximum(np.linalg.norm(teacher_repr, axis=1, keepdims=True), 1e-8)
        teacher_dist = ((1.0 - teacher_norm @ teacher_norm.T) / 2.0).astype(np.float32)
        teacher_soft = teacher_norm.astype(np.float32)
    else:
        teacher_soft = np.tanh(BETA * anchor).astype(np.float32)
        teacher_dist = ((1.0 - (teacher_soft @ teacher_soft.T) / float(BIT_DIM)) / 2.0).astype(np.float32)

    same_indices: dict[str, np.ndarray] = {}
    source_fingers: dict[str, list[str]] = {}
    for name in sorted(set(map(str, finger))):
        idx = np.where(finger == name)[0].astype(np.int64)
        same_indices[name] = idx
        if len(idx):
            source_fingers.setdefault(str(source[int(idx[0])]), []).append(name)

    random_pool: dict[int, np.ndarray] = {}
    hard_pool: dict[int, np.ndarray] = {}
    easy_pool: dict[int, np.ndarray] = {}
    all_imp_values: list[np.ndarray] = []
    fallback_anchor_count = 0
    for i in range(len(finger)):
        partners = np.where(finger != finger[i])[0].astype(np.int64)
        random_pool[i] = partners
        if len(partners):
            all_imp_values.append(teacher_dist[i, partners])
        if len(partners) < 3:
            hard_pool[i] = partners
            easy_pool[i] = partners
            fallback_anchor_count += 1
            continue
        order = np.argsort(teacher_dist[i, partners], kind="mergesort")
        k = max(1, int(math.ceil(0.10 * len(partners))))
        hard_pool[i] = partners[order[:k]].astype(np.int64)
        lo = int(math.floor(0.40 * len(order)))
        hi = int(math.ceil(0.60 * len(order)))
        easy = partners[order[lo:max(hi, lo + 1)]]
        if len(easy) == 0:
            easy = partners[order[len(order) // 2 : len(order) // 2 + 1]]
        easy_pool[i] = easy.astype(np.int64)
    values = np.concatenate(all_imp_values) if all_imp_values else np.asarray([0.45], dtype=np.float32)
    margin = float(np.clip(np.quantile(values, 0.10), 0.42, 0.48))
    return {
        "fold": fold,
        "relation_cache_source": relation_source,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "teacher_soft": teacher_soft.astype(np.float32),
        "teacher_dist": teacher_dist.astype(np.float32),
        "finger": finger,
        "source": source,
        "same_indices": same_indices,
        "source_fingers": source_fingers,
        "random_pool": random_pool,
        "hard_pool": hard_pool,
        "easy_pool": easy_pool,
        "teacher_hard_pool_rule": "train-fold R0/A2 top 10% similarity pool",
        "teacher_easy_pool_rule": "train-fold R0/A2 40-60% similarity quantile",
        "impostor_margin": margin,
        "fallback_anchor_count": int(fallback_anchor_count),
        "train_sample_count": int(len(finger)),
        "train_unique_fingers": int(len(same_indices)),
        "holdout_used": False,
        "DB1_final_used": False,
        "DB2_used": False,
        "protected_domain_scores_used": False,
    }


def _choose_anchor_fingers(cache: dict[str, Any], rng: np.random.Generator) -> list[str]:
    source_fingers: dict[str, list[str]] = cache["source_fingers"]
    chosen: list[str] = []
    per_source = max(1, ANCHOR_IDENTITIES_PER_STEP // max(len(source_fingers), 1))
    for source in sorted(source_fingers):
        candidates = [f for f in source_fingers[source] if len(cache["same_indices"][f]) >= 2]
        if not candidates:
            continue
        take = min(per_source, len(candidates))
        chosen.extend(rng.choice(np.asarray(candidates, dtype=object), size=take, replace=False).tolist())
    candidates_all = [f for f in cache["same_indices"] if len(cache["same_indices"][f]) >= 2 and f not in set(chosen)]
    while len(chosen) < ANCHOR_IDENTITIES_PER_STEP and candidates_all:
        idx = int(rng.integers(0, len(candidates_all)))
        chosen.append(candidates_all.pop(idx))
    return chosen


def _sample_batch(cache: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    pairs_same: list[tuple[int, int]] = []
    pairs_rand: list[tuple[int, int]] = []
    pairs_hard: list[tuple[int, int]] = []
    pairs_easy: list[tuple[int, int]] = []
    unique_indices: set[int] = set()
    hard_fallbacks = 0
    easy_fallbacks = 0
    random_fallbacks = 0
    for finger_name in _choose_anchor_fingers(cache, rng):
        same = np.asarray(cache["same_indices"][finger_name], dtype=np.int64)
        if len(same) < 2:
            continue
        anchor, positive = rng.choice(same, size=2, replace=False)
        anchor = int(anchor)
        positive = int(positive)
        random_pool = np.asarray(cache["random_pool"].get(anchor, np.asarray([], dtype=np.int64)), dtype=np.int64)
        if len(random_pool) == 0:
            random_fallbacks += 1
            continue
        hard_pool = np.asarray(cache["hard_pool"].get(anchor, np.asarray([], dtype=np.int64)), dtype=np.int64)
        easy_pool = np.asarray(cache["easy_pool"].get(anchor, np.asarray([], dtype=np.int64)), dtype=np.int64)
        if len(hard_pool) == 0:
            hard_pool = random_pool
            hard_fallbacks += 1
        if len(easy_pool) == 0:
            easy_pool = random_pool
            easy_fallbacks += 1
        rand = int(rng.choice(random_pool))
        hard = int(rng.choice(hard_pool))
        easy = int(rng.choice(easy_pool))
        pairs_same.append((anchor, positive))
        pairs_rand.append((anchor, rand))
        pairs_hard.append((anchor, hard))
        pairs_easy.append((anchor, easy))
        unique_indices.update([anchor, positive, rand, hard, easy])

    def arr(values: list[tuple[int, int]]) -> np.ndarray:
        return np.asarray(values, dtype=np.int64) if values else np.zeros((0, 2), dtype=np.int64)

    return (
        {
            "same": arr(pairs_same),
            "rand": arr(pairs_rand),
            "hard": arr(pairs_hard),
            "easy": arr(pairs_easy),
            "imp": arr(pairs_rand + pairs_hard + pairs_easy),
            "unique": np.asarray(sorted(unique_indices), dtype=np.int64),
        },
        {
            "anchor_identity_count": len(pairs_same),
            "same_pairs": len(pairs_same),
            "random_impostor_pairs": len(pairs_rand),
            "teacher_hard_pairs": len(pairs_hard),
            "teacher_easy_pairs": len(pairs_easy),
            "hard_pool_fallbacks": hard_fallbacks,
            "easy_pool_fallbacks": easy_fallbacks,
            "random_pool_fallbacks": random_fallbacks,
        },
    )


def _train_r1bb_fold(fold: int, bundle: dict[str, Any], device: torch.device) -> tuple[StableHead, list[dict[str, Any]], dict[str, Any], dict[str, Any], Path]:
    seed = KEY_SEED + fold
    W11D._set_seed(seed, device)
    arrays = _train_arrays(bundle)
    cache = _build_relation_cache(arrays, fold)
    x = torch.as_tensor(arrays["z"], dtype=torch.float32, device=device)
    teacher_soft = torch.as_tensor(cache["teacher_soft"], dtype=torch.float32, device=device)
    teacher_dist = torch.as_tensor(cache["teacher_dist"], dtype=torch.float32, device=device)
    model = StableHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(R1BB_CONFIG["lr"]), weight_decay=float(R1BB_CONFIG["weight_decay"]))
    rng = np.random.default_rng(seed + 317)
    weights = R1BB_CONFIG["loss_weights"]
    log_rows: list[dict[str, Any]] = []
    sampler_totals = {
        "anchor_identity_count": 0,
        "same_pairs": 0,
        "random_impostor_pairs": 0,
        "teacher_hard_pairs": 0,
        "teacher_easy_pairs": 0,
        "hard_pool_fallbacks": 0,
        "easy_pool_fallbacks": 0,
        "random_pool_fallbacks": 0,
    }

    for step in range(1, STEPS + 1):
        lr = _lr_for_step(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        soft = torch.tanh(BETA * logits)
        batch, batch_stats = _sample_batch(cache, rng)
        for key in sampler_totals:
            sampler_totals[key] += int(batch_stats.get(key, 0))

        same_pairs = torch.as_tensor(batch["same"], dtype=torch.long, device=device)
        rand_pairs = torch.as_tensor(batch["rand"], dtype=torch.long, device=device)
        imp_pairs = torch.as_tensor(batch["imp"], dtype=torch.long, device=device)
        unique = torch.as_tensor(batch["unique"], dtype=torch.long, device=device)

        same_dist = _pair_dist(soft, same_pairs)
        rand_dist = _pair_dist(soft, rand_pairs)
        imp_dist = _pair_dist(soft, imp_pairs)
        teacher_imp_dist = teacher_dist[imp_pairs[:, 0], imp_pairs[:, 1]] if imp_pairs.numel() else torch.zeros((0,), dtype=soft.dtype, device=device)

        loss_same = same_dist.mean() if same_dist.numel() else torch.zeros((), dtype=soft.dtype, device=device)
        margin = float(cache["impostor_margin"])
        loss_imp_rand = F.relu(margin - rand_dist).pow(2).mean() if rand_dist.numel() else torch.zeros((), dtype=soft.dtype, device=device)
        if imp_dist.numel():
            loss_geom = F.relu(teacher_imp_dist - imp_dist - float(R1BB_CONFIG["geom_delta"])).pow(2).mean()
            loss_rkd_distance = F.smooth_l1_loss(imp_dist, teacher_imp_dist)
        else:
            loss_geom = torch.zeros((), dtype=soft.dtype, device=device)
            loss_rkd_distance = torch.zeros((), dtype=soft.dtype, device=device)
        if unique.numel():
            loss_rkd_angle = _rkd_angle_loss(logits[unique], teacher_soft[unique])
        else:
            loss_rkd_angle = torch.zeros((), dtype=soft.dtype, device=device)
        loss_q = (1.0 - soft.abs()).pow(2).mean()
        loss_bal = soft.mean(dim=0).pow(2).mean()
        lam_same = _lambda_same(step)
        loss = (
            lam_same * loss_same
            + float(weights["lambda_imp_rand"]) * loss_imp_rand
            + float(weights["lambda_RKD_distance"]) * loss_rkd_distance
            + float(weights["lambda_RKD_angle"]) * loss_rkd_angle
            + float(weights["lambda_geom_imp_asymmetric"]) * loss_geom
            + float(weights["lambda_q"]) * loss_q
            + float(weights["lambda_bal"]) * loss_bal
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite R1b-B loss on fold {fold} step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(R1BB_CONFIG["grad_clip"]))
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite R1b-B grad norm on fold {fold} step {step}")
        optimizer.step()

        if step in LOG_STEPS:
            log_rows.append(
                {
                    "run": "R1b-B_Geometry_Locked",
                    "fold": fold,
                    "step": step,
                    "seed": seed,
                    "device": str(device),
                    "lr": lr,
                    "lambda_same_t": lam_same,
                    "loss_total": float(loss.detach().cpu().item()),
                    "L_same": float(loss_same.detach().cpu().item()),
                    "L_imp_rand": float(loss_imp_rand.detach().cpu().item()),
                    "L_RKD_distance": float(loss_rkd_distance.detach().cpu().item()),
                    "L_RKD_angle": float(loss_rkd_angle.detach().cpu().item()),
                    "L_geom_imp_asymmetric": float(loss_geom.detach().cpu().item()),
                    "L_q": float(loss_q.detach().cpu().item()),
                    "L_bal": float(loss_bal.detach().cpu().item()),
                    "impostor_margin": margin,
                    "same_pairs_sampled": int(batch_stats["same_pairs"]),
                    "random_impostor_pairs_sampled": int(batch_stats["random_impostor_pairs"]),
                    "teacher_hard_pairs_sampled": int(batch_stats["teacher_hard_pairs"]),
                    "teacher_easy_pairs_sampled": int(batch_stats["teacher_easy_pairs"]),
                    "hard_pool_fallbacks": int(batch_stats["hard_pool_fallbacks"]),
                    "easy_pool_fallbacks": int(batch_stats["easy_pool_fallbacks"]),
                    "random_pool_fallbacks": int(batch_stats["random_pool_fallbacks"]),
                    "grad_norm": float(grad_norm.detach().cpu().item()),
                    "same_loss_extra_outer_multiplier_used": False,
                    "Week11B_Week11E_false_accept_pairs_used_for_training": False,
                    "DB1_final_used_for_training": False,
                    "DB2_accessed": False,
                }
            )

    relation_audit = {
        "fold": fold,
        "relation_cache_source": cache["relation_cache_source"],
        "fallback_used": cache["fallback_used"],
        "fallback_reason": cache["fallback_reason"],
        "train_sample_count": cache["train_sample_count"],
        "train_unique_fingers": cache["train_unique_fingers"],
        "impostor_margin": cache["impostor_margin"],
        "fallback_anchor_count": cache["fallback_anchor_count"],
        "holdout_used_for_relation_cache": False,
        "DB1_final_used_for_relation_cache": False,
        "DB2_used_for_relation_cache": False,
        "keyed_or_protected_block_ratio_used_for_relation_cache": False,
    }
    sampler_audit = {
        "fold": fold,
        "batch_plan": R1BB_CONFIG["sample_plan"],
        "source_balanced_sampling": "data hygiene only",
        "teacher_hard_rule": cache["teacher_hard_pool_rule"],
        "teacher_easy_rule": cache["teacher_easy_pool_rule"],
        "hard_pool_fallbacks_total": sampler_totals["hard_pool_fallbacks"],
        "easy_pool_fallbacks_total": sampler_totals["easy_pool_fallbacks"],
        "random_pool_fallbacks_total": sampler_totals["random_pool_fallbacks"],
        "same_pairs_sampled_total": sampler_totals["same_pairs"],
        "random_impostor_pairs_sampled_total": sampler_totals["random_impostor_pairs"],
        "teacher_hard_pairs_sampled_total": sampler_totals["teacher_hard_pairs"],
        "teacher_easy_pairs_sampled_total": sampler_totals["teacher_easy_pairs"],
        "holdout_used_for_training": False,
        "DB1_final_used_for_training": False,
        "DB2_used_for_training": False,
        "protected_domain_scores_used_for_training": False,
        "false_accept_diagnostic_labels_used_for_training": False,
    }

    ckpt_path = CHECKPOINTS / f"fold{fold}_R1bB_GeometryLocked.pt"
    _assert_write_scope(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run": "R1b-B_Geometry_Locked",
            "fold": fold,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "config": R1BB_CONFIG,
            "final_step": STEPS,
            "loss_log_ref": "results/r1bb_training_log.csv",
            "relation_cache_audit_ref": "results/r1bb_relation_cache_audit.csv",
            "sampler_audit_ref": "results/r1bb_sampler_audit.csv",
            "raw_biometric_bits_written": False,
            "protected_templates_written": False,
            "helper_metadata_written": False,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
        },
        ckpt_path,
    )
    return model, log_rows, relation_audit, sampler_audit, ckpt_path


def _evaluate_r1bb_models(
    models: dict[int, nn.Module],
    bundles: dict[int, dict[str, Any]],
    device: torch.device,
    r0_summary: dict[str, Any],
    details: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for fold, model in models.items():
        bundle = bundles[fold]
        bits = W11D._bits_for_model(model, bundle, device)
        eval_payload = W11D._evaluate_bits(bits, bundle)
        eval_payload["bits"] = bits
        eval_payload["pairs"] = bundle["pairs"]
        details[fold]["r1bb"] = eval_payload
    rows, summary = W11D._summarize_eval(details, "r1bb", "R1b-B_Geometry_Locked", r0_summary)
    r0_block = W11D._block_distribution(details, "r0", label_value=0)
    r1ba_block = W11D._block_distribution(details, "r1ba", label_value=0)
    r1bb_block = W11D._block_distribution(details, "r1bb", label_value=0)
    summary["impostor_block_accept_delta_vs_R0"] = float(r1bb_block["accept_rate"] - r0_block["accept_rate"])
    summary["impostor_block_accept_delta_vs_R1bA"] = float(r1bb_block["accept_rate"] - r1ba_block["accept_rate"])
    _write_csv(RESULTS / "r1bb_fold_eval_summary.csv", rows)
    return rows, summary


def _write_train_config(resource: dict[str, Any]) -> None:
    payload = dict(R1BB_CONFIG)
    payload.update(
        {
            "device": resource["device"],
            "cuda_available": resource["cuda_available"],
            "cpu_fallback_used": resource["cpu_fallback_used"],
            "primary_seed_rule": "20260524 + fold",
            "confirmatory_seed_rule": "20260525 + fold, only if mechanism-positive signal passes",
            "no_hyperparameter_search": True,
            "no_holdout_based_early_stopping": True,
            "final_checkpoint_step": STEPS,
            "log_steps": sorted(LOG_STEPS),
            "relation_cache_source": "train-fold only R0/C0 logits, A2 fallback only if unavailable",
            "same_loss_extra_outer_multiplier_used": False,
            "Week11B_Week11E_false_accept_pairs_used_for_training": False,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
        }
    )
    _write_json(RESULTS / "r1bb_train_config.json", payload)


def _write_bit_entropy_audit(details: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        for split in ("current_holdout", "db1_holdout"):
            for run_key, run_name in (("r0", "R0"), ("r1ba", "R1b-A"), ("r1bb", "R1b-B")):
                bits = details[fold][run_key]["bits"][split]
                row = {"fold": fold, "split": split, "run": run_name}
                row.update(W11D._bit_stats(bits))
                row.update(W11D._split_flip_summary(bits, details[fold][run_key]["pairs"][split]))
                rows.append(row)
    _write_csv(RESULTS / "r1bb_bit_entropy_audit.csv", rows)
    return rows


def _hamming_for_pairs(bits: np.ndarray, pairs: dict[str, np.ndarray], label_value: int = 0) -> np.ndarray:
    labels = pairs["labels"]
    mask = labels == label_value
    if not mask.any():
        return np.asarray([], dtype=np.float32)
    left = pairs["left"][mask]
    right = pairs["right"][mask]
    return np.logical_xor(bits[left], bits[right]).mean(axis=1).astype(np.float32)


def _geometry_and_rank_audits(details: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    geom_rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []
    all_delta_a: list[np.ndarray] = []
    all_delta_b: list[np.ndarray] = []
    all_rank_corr_a: list[float] = []
    all_rank_corr_b: list[float] = []
    b_false_accept_r0_percentiles: list[np.ndarray] = []
    for fold in range(FOLDS):
        for split in ("current_holdout", "db1_holdout"):
            pairs = details[fold]["r0"]["pairs"][split]
            labels = pairs["labels"]
            imp = labels == 0
            if not imp.any():
                continue
            d0 = _hamming_for_pairs(details[fold]["r0"]["bits"][split], pairs, 0)
            da = _hamming_for_pairs(details[fold]["r1ba"]["bits"][split], pairs, 0)
            db = _hamming_for_pairs(details[fold]["r1bb"]["bits"][split], pairs, 0)
            delta_a = da - d0
            delta_b = db - d0
            all_delta_a.append(delta_a)
            all_delta_b.append(delta_b)
            corr_a = _spearman(d0, da)
            corr_b = _spearman(d0, db)
            all_rank_corr_a.append(corr_a)
            all_rank_corr_b.append(corr_b)
            r1ba_accept = np.asarray(details[fold]["r1ba"][f"{split.split('_')[0] if split.startswith('current') else 'db1'}_score"]["accept"])[imp]
            r1bb_accept = np.asarray(details[fold]["r1bb"][f"{split.split('_')[0] if split.startswith('current') else 'db1'}_score"]["accept"])[imp]
            for run_name, delta, accept in (("R1b-A", delta_a, r1ba_accept), ("R1b-B", delta_b, r1bb_accept)):
                acc_delta = delta[accept.astype(bool)] if len(delta) else np.asarray([], dtype=np.float32)
                geom_rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "run": run_name,
                        "impostor_pair_count": int(len(delta)),
                        "delta_vs_R0_mean": float(delta.mean()) if len(delta) else math.nan,
                        "delta_vs_R0_abs_mean": float(np.abs(delta).mean()) if len(delta) else math.nan,
                        "accepted_impostor_count": int(accept.sum()),
                        "accepted_impostor_delta_vs_R0_mean": float(acc_delta.mean()) if len(acc_delta) else math.nan,
                        "accepted_impostor_delta_vs_R0_abs_mean": float(np.abs(acc_delta).mean()) if len(acc_delta) else math.nan,
                    }
                )
            rank_rows.append(
                {
                    "fold": fold,
                    "split": split,
                    "r1ba_spearman_vs_R0": corr_a,
                    "r1bb_spearman_vs_R0": corr_b,
                    "r1bb_rank_corr_improved_vs_R1bA": bool(corr_b >= corr_a),
                }
            )
            if r1bb_accept.any():
                order = np.argsort(d0, kind="mergesort")
                ranks = np.empty_like(order, dtype=np.float32)
                ranks[order] = np.arange(len(order), dtype=np.float32) / max(len(order) - 1, 1)
                b_false_accept_r0_percentiles.append(ranks[r1bb_accept.astype(bool)])
    delta_a_all = np.concatenate(all_delta_a) if all_delta_a else np.asarray([], dtype=np.float32)
    delta_b_all = np.concatenate(all_delta_b) if all_delta_b else np.asarray([], dtype=np.float32)
    b_pct = np.concatenate(b_false_accept_r0_percentiles) if b_false_accept_r0_percentiles else np.asarray([], dtype=np.float32)
    metrics = {
        "r1ba_all_impostor_delta_abs_mean": float(np.abs(delta_a_all).mean()) if len(delta_a_all) else math.nan,
        "r1bb_all_impostor_delta_abs_mean": float(np.abs(delta_b_all).mean()) if len(delta_b_all) else math.nan,
        "r1ba_spearman_vs_R0_mean": float(np.nanmean(all_rank_corr_a)) if all_rank_corr_a else math.nan,
        "r1bb_spearman_vs_R0_mean": float(np.nanmean(all_rank_corr_b)) if all_rank_corr_b else math.nan,
        "r1bb_false_accept_R0_rank_percentile_mean": float(b_pct.mean()) if len(b_pct) else math.nan,
    }
    metrics["pairwise_geometry_drift_reduced_vs_R1bA"] = bool(
        metrics["r1bb_all_impostor_delta_abs_mean"] <= metrics["r1ba_all_impostor_delta_abs_mean"]
        and metrics["r1bb_spearman_vs_R0_mean"] >= metrics["r1ba_spearman_vs_R0_mean"]
    )
    _write_csv(RESULTS / "r1bb_geometry_drift_audit.csv", geom_rows)
    _write_csv(RESULTS / "r1bb_rank_topology_audit.csv", rank_rows)
    return geom_rows, rank_rows, metrics


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return math.nan
    ar = _rankdata(a)
    br = _rankdata(b)
    if np.std(ar) <= 1e-12 or np.std(br) <= 1e-12:
        return math.nan
    return float(np.corrcoef(ar, br)[0, 1])


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _chunk_lt_rate(bits: np.ndarray, pairs: dict[str, np.ndarray], label_value: int) -> float:
    labels = pairs["labels"]
    mask = labels == label_value
    if not mask.any():
        return math.nan
    transformed, _ = W10B._keyed_transform(bits, BIT_DIM, KEY_SEED)
    left = pairs["left"][mask]
    right = pairs["right"][mask]
    xor = np.logical_xor(transformed[left], transformed[right]).reshape((-1, SECURITY_BITS, BIT_DIM // SECURITY_BITS))
    chunk_dist = xor.mean(axis=2)
    return float((chunk_dist < 0.20).mean())


def _write_block_chunk_audit(details: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    base_accept: float | None = None
    r1ba_accept: float | None = None
    for run_key, run_name in (("r0", "R0"), ("r1ba", "R1b-A"), ("r1bb", "R1b-B")):
        for label_value, label_name in ((1, "genuine"), (0, "impostor")):
            dist = W11D._block_distribution(details, run_key, label_value)
            if run_key == "r0" and label_value == 0:
                base_accept = dist["accept_rate"]
            if run_key == "r1ba" and label_value == 0:
                r1ba_accept = dist["accept_rate"]
            chunk_rates: list[float] = []
            for fold in range(FOLDS):
                for split in ("current_holdout", "db1_holdout"):
                    chunk_rates.append(_chunk_lt_rate(details[fold][run_key]["bits"][split], details[fold][run_key]["pairs"][split], label_value))
            row = {"run": run_name, "label": label_name}
            row.update(dist)
            row["chunk_distance_lt_0_20_rate"] = float(np.nanmean(chunk_rates)) if chunk_rates else math.nan
            if label_value == 0 and base_accept is not None:
                row["impostor_block_accept_delta_vs_R0"] = float(dist["accept_rate"] - base_accept)
            if label_value == 0 and r1ba_accept is not None:
                row["impostor_block_accept_delta_vs_R1bA"] = float(dist["accept_rate"] - r1ba_accept)
            rows.append(row)
    _write_csv(RESULTS / "r1bb_block_chunk_diagnostic_audit.csv", rows)
    r0 = next(r for r in rows if r["run"] == "R0" and r["label"] == "impostor")
    a = next(r for r in rows if r["run"] == "R1b-A" and r["label"] == "impostor")
    b = next(r for r in rows if r["run"] == "R1b-B" and r["label"] == "impostor")
    metrics = {
        "r0_impostor_accept_rate": float(r0["accept_rate"]),
        "r1ba_impostor_accept_rate": float(a["accept_rate"]),
        "r1bb_impostor_accept_rate": float(b["accept_rate"]),
        "r1bb_block_accept_delta_vs_R0": float(b["accept_rate"] - r0["accept_rate"]),
        "r1bb_block_accept_delta_vs_R1bA": float(b["accept_rate"] - a["accept_rate"]),
        "r1bb_chunk_distance_lt_0_20_rate": float(b["chunk_distance_lt_0_20_rate"]),
    }
    metrics["block_accept_delta_decreased_vs_R1bA"] = bool(metrics["r1bb_block_accept_delta_vs_R0"] < float(a["accept_rate"] - r0["accept_rate"]))
    return rows, metrics


def _write_security_audit(summary: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "wrong_key": {
            "R1bB_GAR": summary["wrong_key_GAR"],
            "R1bB_FAR": summary["wrong_key_FAR"],
            "pass": summary["wrong_key_GAR"] == 0.0,
        },
        "primary_no_key": {
            "rule": "strict missing-key/tag reject",
            "R1bB_GAR": summary["primary_no_key_GAR"],
            "pass": summary["primary_no_key_GAR"] == 0.0,
        },
        "DB1_final": {
            "role": "diagnostic_only",
            "used_for_training": False,
            "used_for_selection": False,
            "used_for_decision": False,
        },
        "helper_metadata": {
            "stored": False,
            "dynamic_mask_stored": False,
        },
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "r1bb_security_audit.json", payload)
    return payload


def _full_gate_fail_reasons(summary: dict[str, Any]) -> list[str]:
    gate = _read_json(WEEK11F / "results/r1bb_metric_gate_registry.json").get("full_gate", {})
    reasons: list[str] = []
    if float(summary["holdout_GAR"]) < float(gate.get("GAR_min", 0.23)):
        reasons.append("GAR_below_required")
    if float(summary["holdout_FAR"]) > float(gate.get("FAR_max", 0.023)):
        reasons.append("FAR_above_required")
    if float(summary["wrong_key_GAR"]) != 0.0:
        reasons.append("wrong_key_nonzero")
    if float(summary["primary_no_key_GAR"]) != 0.0:
        reasons.append("primary_no_key_nonzero")
    if float(summary["holdout_genuine_flip_relative_reduction"]) < float(gate.get("genuine_flip_reduction_vs_R0_min", 0.10)):
        reasons.append("genuine_flip_reduction_below_required")
    if float(summary["holdout_impostor_flip"]) < float(gate.get("impostor_flip_min", 0.45)):
        reasons.append("impostor_flip_below_required")
    if float(summary["effective_rank_proxy"]) < float(gate.get("effective_rank_proxy_min", 24.0)):
        reasons.append("effective_rank_below_required")
    if float(summary["mean_abs_offdiag_bit_corr"]) > float(gate.get("mean_abs_offdiag_bit_corr_max", 0.22)):
        reasons.append("bit_corr_above_required")
    if float(summary["worst_fold_FAR"]) > float(gate.get("worst_fold_FAR_max", 0.05)):
        reasons.append("worst_fold_FAR_above_required")
    if float(summary["impostor_block_accept_delta_vs_R0"]) > float(gate.get("impostor_block_accept_rate_delta_vs_R0_max", 0.02)):
        reasons.append("block_accept_delta_above_full_gate")
    if not bool(summary.get("candidate_selection_uses_dev_only", True)):
        reasons.append("candidate_selection_not_dev_only")
    return reasons


def _mechanism_gate_fail_reasons(summary: dict[str, Any], geometry: dict[str, float], block: dict[str, float]) -> list[str]:
    gate = _read_json(WEEK11F / "results/r1bb_metric_gate_registry.json").get("mechanism_positive_gate", {})
    reasons: list[str] = []
    far_reduction = (R1BA_FAR - float(summary["holdout_FAR"])) / max(R1BA_FAR, 1e-12)
    summary["FAR_relative_reduction_vs_R1bA"] = far_reduction
    if far_reduction < float(gate.get("FAR_relative_reduction_vs_R1bA_min", 0.50)):
        reasons.append("FAR_reduction_vs_R1bA_below_required")
    if float(summary["holdout_GAR"]) < float(gate.get("GAR_min", BASELINE_GAR)):
        reasons.append("GAR_below_required")
    if float(summary["holdout_impostor_flip"]) < float(gate.get("impostor_flip_min", 0.44)):
        reasons.append("impostor_flip_below_required")
    if not bool(geometry.get("pairwise_geometry_drift_reduced_vs_R1bA", False)):
        reasons.append("pairwise_geometry_drift_not_reduced")
    if not bool(block.get("block_accept_delta_decreased_vs_R1bA", False)):
        reasons.append("block_accept_delta_not_reduced")
    if float(summary["effective_rank_proxy"]) < float(gate.get("effective_rank_proxy_min", 22.0)):
        reasons.append("effective_rank_below_required")
    if float(summary["mean_abs_offdiag_bit_corr"]) > float(gate.get("mean_abs_offdiag_bit_corr_max", 0.22)):
        reasons.append("bit_corr_above_required")
    if float(summary["wrong_key_GAR"]) != 0.0:
        reasons.append("wrong_key_nonzero")
    if float(summary["primary_no_key_GAR"]) != 0.0:
        reasons.append("primary_no_key_nonzero")
    if not bool(summary.get("candidate_selection_uses_dev_only", True)):
        reasons.append("candidate_selection_not_dev_only")
    return reasons


def _write_decision(
    resource: dict[str, Any],
    replay: dict[str, Any],
    r0_summary: dict[str, Any],
    r1_summary: dict[str, Any],
    r1bb_summary: dict[str, Any],
    geometry: dict[str, float],
    block: dict[str, float],
    checkpoints: list[Path],
) -> dict[str, Any]:
    r1bb_summary["candidate_selection_uses_dev_only"] = True
    r1bb_summary["impostor_block_accept_delta_vs_R0"] = block["r1bb_block_accept_delta_vs_R0"]
    full_reasons = _full_gate_fail_reasons(r1bb_summary)
    mech_reasons = _mechanism_gate_fail_reasons(r1bb_summary, geometry, block)
    if not full_reasons:
        grade = "full_gate"
    elif not mech_reasons:
        grade = "mechanism_positive"
    else:
        grade = "fail"
    if grade == "mechanism_positive":
        if float(r1bb_summary["holdout_FAR"]) <= 0.10:
            strength = "strong"
            weak_reason = ""
        else:
            strength = "weak"
            weak_reason = "FAR_still_above_0.10"
    elif grade == "full_gate":
        strength = "strong"
        weak_reason = ""
    else:
        strength = "none"
        weak_reason = ""
    decision = {
        "phase": "week11g_r1bb_geometry_locked_execution",
        "week11g_execution_pass": True,
        "r1_replay_pass": bool(replay["r1_replay_pass"]),
        "r1bb_training_started": True,
        "r1bb_signal_grade": grade,
        "mechanism_signal_strength": strength,
        "mechanism_signal_weak_reason": weak_reason,
        "full_gate_fail_reasons": full_reasons,
        "mechanism_gate_fail_reasons": mech_reasons,
        "allow_r2_pre_registration": grade == "full_gate",
        "allow_confirmatory_seed": grade in {"full_gate", "mechanism_positive"},
        "execute_confirmatory_seed_in_this_run": False,
        "recommend_r1bc_block_chunk_spec": grade == "mechanism_positive",
        "block_chunk_spec_requires_new_review": True,
        "recommend_stop_head_side_line": grade == "fail",
        "allow_a_plus_b": False,
        "allow_block_level_surrogate": False,
        "allow_chunk_loss": False,
        "allow_protected_domain_hard_sampler": False,
        "candidate_selection_uses_dev_only": True,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "old_directories_modified": False,
        "external_download": False,
        "r0_replay_GAR": r0_summary["holdout_GAR"],
        "r0_replay_FAR": r0_summary["holdout_FAR"],
        "r1_replay_GAR": r1_summary["holdout_GAR"],
        "r1_replay_FAR": r1_summary["holdout_FAR"],
        "r1ba_replay_GAR": R1BA_GAR,
        "r1ba_replay_FAR": R1BA_FAR,
        "r1bb_holdout_GAR": r1bb_summary["holdout_GAR"],
        "r1bb_holdout_FAR": r1bb_summary["holdout_FAR"],
        "r1bb_FAR_relative_reduction_vs_R1bA": r1bb_summary["FAR_relative_reduction_vs_R1bA"],
        "r1bb_impostor_flip": r1bb_summary["holdout_impostor_flip"],
        "r1bb_effective_rank": r1bb_summary["effective_rank_proxy"],
        "r1bb_mean_abs_offdiag_bit_corr": r1bb_summary["mean_abs_offdiag_bit_corr"],
        "r1bb_genuine_flip_reduction_vs_R0": r1bb_summary["holdout_genuine_flip_relative_reduction"],
        "r1bb_worst_fold_FAR": r1bb_summary["worst_fold_FAR"],
        "r1bb_impostor_block_accept_delta_vs_R0": block["r1bb_block_accept_delta_vs_R0"],
        "r1bb_impostor_block_accept_delta_vs_R1bA": block["r1bb_block_accept_delta_vs_R1bA"],
        "pairwise_geometry_drift_reduced_vs_R1bA": geometry["pairwise_geometry_drift_reduced_vs_R1bA"],
        "r1bb_spearman_vs_R0_mean": geometry["r1bb_spearman_vs_R0_mean"],
        "r1bb_false_accept_R0_rank_percentile_mean": geometry["r1bb_false_accept_R0_rank_percentile_mean"],
        "checkpoint_count": len(checkpoints),
        "checkpoints": [_rel(path) for path in checkpoints],
        "checkpoint_policy": "final minimal R1b-B head checkpoint per fold only",
        "device": resource["device"],
        "cpu_fallback_used": resource["cpu_fallback_used"],
    }
    _write_json(RESULTS / "week11g_decision.json", decision)
    return decision


def _write_report(decision: dict[str, Any], r1bb_summary: dict[str, Any], train_rows: list[dict[str, Any]], relation_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Week11G R1b-B Geometry-Locked Diagnostic Execution Report",
        "",
        "## Scope / Safety",
        "- training_run: True",
        "- training_scope: R1b-B Geometry-Locked head only",
        "- backbone_training: False",
        f"- DB2_accessed: {decision['DB2_accessed']}",
        f"- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}",
        f"- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}",
        f"- diagnostic_db1_final_used_for_decision: {decision['diagnostic_db1_final_used_for_decision']}",
        f"- candidate_selection_uses_dev_only: {decision['candidate_selection_uses_dev_only']}",
        f"- allow_r2_pre_registration: {decision['allow_r2_pre_registration']}",
        f"- allow_block_level_surrogate: {decision['allow_block_level_surrogate']}",
        f"- allow_chunk_loss: {decision['allow_chunk_loss']}",
        f"- allow_protected_domain_hard_sampler: {decision['allow_protected_domain_hard_sampler']}",
        "",
        "## Baseline Comparison",
        f"- R0 GAR/FAR: {_fmt(decision['r0_replay_GAR'])} / {_fmt(decision['r0_replay_FAR'])}",
        f"- R1 replay GAR/FAR: {_fmt(decision['r1_replay_GAR'])} / {_fmt(decision['r1_replay_FAR'])}",
        f"- R1b-A replay GAR/FAR: {_fmt(decision['r1ba_replay_GAR'])} / {_fmt(decision['r1ba_replay_FAR'])}",
        "",
        "## R1b-B Candidate",
        f"- holdout GAR/FAR: {_fmt(r1bb_summary['holdout_GAR'])} / {_fmt(r1bb_summary['holdout_FAR'])}",
        f"- DB1 final diagnostic GAR/FAR: {_fmt(r1bb_summary['diag_GAR'])} / {_fmt(r1bb_summary['diag_FAR'])}",
        f"- wrong-key GAR: {_fmt(r1bb_summary['wrong_key_GAR'])}",
        f"- primary no-key GAR: {_fmt(r1bb_summary['primary_no_key_GAR'])}",
        f"- genuine flip reduction vs R0: {_fmt(r1bb_summary['holdout_genuine_flip_relative_reduction'])}",
        f"- impostor flip: {_fmt(r1bb_summary['holdout_impostor_flip'])}",
        f"- effective rank proxy: {_fmt(r1bb_summary['effective_rank_proxy'])}",
        f"- mean abs offdiag bit corr: {_fmt(r1bb_summary['mean_abs_offdiag_bit_corr'])}",
        f"- impostor block accept delta vs R0: {_fmt(decision['r1bb_impostor_block_accept_delta_vs_R0'])}",
        f"- impostor block accept delta vs R1b-A: {_fmt(decision['r1bb_impostor_block_accept_delta_vs_R1bA'])}",
        f"- worst-fold FAR: {_fmt(r1bb_summary['worst_fold_FAR'])}",
        f"- pairwise geometry drift reduced vs R1b-A: {decision['pairwise_geometry_drift_reduced_vs_R1bA']}",
        "",
        "## Gate Decision",
        f"- r1bb_signal_grade: {decision['r1bb_signal_grade']}",
        f"- mechanism_signal_strength: {decision['mechanism_signal_strength']}",
        f"- mechanism_signal_weak_reason: {decision['mechanism_signal_weak_reason']}",
        f"- full_gate_fail_reasons: `{json.dumps(decision['full_gate_fail_reasons'])}`",
        f"- mechanism_gate_fail_reasons: `{json.dumps(decision['mechanism_gate_fail_reasons'])}`",
        f"- allow_confirmatory_seed: {decision['allow_confirmatory_seed']}",
        f"- recommend_r1bc_block_chunk_spec: {decision['recommend_r1bc_block_chunk_spec']}",
        f"- recommend_stop_head_side_line: {decision['recommend_stop_head_side_line']}",
        "",
        "## Relation Cache",
        "| fold | source | fallback | reason | margin |",
        "| ---: | --- | --- | --- | ---: |",
    ]
    for row in relation_rows:
        lines.append(
            f"| {row['fold']} | {row['relation_cache_source']} | {row['fallback_used']} | {row['fallback_reason']} | {_fmt(row['impostor_margin'])} |"
        )
    lines.extend(
        [
            "",
            "## Training Log",
            "| fold | step | lambda_same | loss | L_same | L_imp_rand | L_RKD_distance | L_geom |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in train_rows:
        lines.append(
            f"| {row['fold']} | {row['step']} | {_fmt(row['lambda_same_t'])} | {_fmt(row['loss_total'])} | {_fmt(row['L_same'])} | {_fmt(row['L_imp_rand'])} | {_fmt(row['L_RKD_distance'])} | {_fmt(row['L_geom_imp_asymmetric'])} |"
        )
    lines.extend(
        [
            "",
            "- A+B, confirmatory seed, block-level surrogate, chunk loss, protected-domain hard sampler, R2/R3/R4, teacher branch, DB2, and DB1-final selection were not run.",
            "- DB1 final appears only in diagnostic fields and does not affect gates.",
            "- block_chunk_spec_requires_new_review: True",
        ]
    )
    path = REPORTS / "week11g_r1bb_geometry_locked_execution_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(device_arg: str = "auto") -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    device = _device(device_arg)
    resource = _resource_audit(device)
    _write_train_config(resource)
    bundles, details, r0_summary, r1_summary, _ = _run_replays(device)
    replay_payload = _read_json(RESULTS / "r1_replay_summary.json")

    train_rows: list[dict[str, Any]] = []
    relation_rows: list[dict[str, Any]] = []
    sampler_rows: list[dict[str, Any]] = []
    checkpoints: list[Path] = []
    models: dict[int, StableHead] = {}
    for fold in range(FOLDS):
        model, fold_train_rows, relation_audit, sampler_audit, ckpt_path = _train_r1bb_fold(fold, bundles[fold], device)
        models[fold] = model
        train_rows.extend(fold_train_rows)
        relation_rows.append(relation_audit)
        sampler_rows.append(sampler_audit)
        checkpoints.append(ckpt_path)
    _write_csv(RESULTS / "r1bb_training_log.csv", train_rows)
    _write_csv(RESULTS / "r1bb_relation_cache_audit.csv", relation_rows)
    _write_csv(RESULTS / "r1bb_sampler_audit.csv", sampler_rows)

    _, r1bb_summary = _evaluate_r1bb_models(models, bundles, device, r0_summary, details)
    _write_json(RESULTS / "r1bb_cv_eval_summary.json", r1bb_summary)
    _write_bit_entropy_audit(details)
    _, _, geometry = _geometry_and_rank_audits(details)
    _, block = _write_block_chunk_audit(details)
    _write_security_audit(r1bb_summary)
    decision = _write_decision(resource, replay_payload, r0_summary, r1_summary, r1bb_summary, geometry, block, checkpoints)
    _write_report(decision, r1bb_summary, train_rows, relation_rows)
    return decision


if __name__ == "__main__":
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))

