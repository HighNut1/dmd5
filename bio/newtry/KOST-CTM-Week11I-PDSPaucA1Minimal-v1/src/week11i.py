"""Week11I PDS-A1 minimal decoder-aware training.

This phase trains only the Week11H-authorized PDS-A1 minimal head. It uses a
soft surrogate of the existing erasure-weighted protected decoder during
training and evaluates with the unchanged hard KOST-compatible decoder.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import random
import sys
from collections import defaultdict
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
WEEK11G = BIO_ROOT / "newtry/KOST-CTM-Week11G-R1bBGeometryLockedExecution-v1"
WEEK11H = BIO_ROOT / "newtry/KOST-CTM-Week11H-PDSPaucFeasibilitySpec-v1"

INPUT_DIM = 1024
BIT_DIM = 768
SECURITY_BITS = 32
REP_COUNT = BIT_DIM // SECURITY_BITS
FOLDS = 3
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
R1BA_FAR = 0.2091346153846154
R1BB_FAR = 0.14276175213675213
R1BB_GAR = 0.35498046875

STEPS = 1000
LOG_STEPS = {1, 200, 600, 1000}
SAME_PAIRS_PER_STEP = 512
RAND_IMP_PAIRS_PER_STEP = 1024
PDS_HARD_PAIRS_PER_STEP = 512
XBM_MEMORY_SIZE = 8192
XBM_CANDIDATE_PAIRS = 4096
TOP_RISK_POOL = 512
ALPHA = 3.0
TAU_E = 0.03
TAU_P = 0.05
EPS = 1e-6

PDS_A1_CONFIG = {
    "candidate": "PDS-A1_minimal",
    "method": "decoder-aware PDS-pAUC repair line",
    "not_r1b_continuation": True,
    "not_r2_r3_r4": True,
    "input": "frozen A2 1024D",
    "head": ["LayerNorm(1024)", "Linear(1024,1024)", "GELU", "Dropout(0.05)", "Linear(1024,768)"],
    "init": "from_scratch",
    "warm_start_from_R1_R1bA_R1bB": False,
    "train_binary": "tanh(3.0 * logits)",
    "eval_binary": "sign(logits)",
    "steps": STEPS,
    "optimizer": "AdamW",
    "lr": 2e-4,
    "lr_min": 2e-5,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "warmup_steps": 50,
    "schedule": "linear_warmup_cosine_decay",
    "soft_decoder": {
        "BIT_DIM": BIT_DIM,
        "SECURITY_BITS": SECURITY_BITS,
        "rep_count": REP_COUNT,
        "erase_q": 0.35,
        "alpha": ALPHA,
        "tau_e": TAU_E,
        "tau_p": TAU_P,
        "p_accept_implementation": "log_domain",
    },
    "loss_weights": {
        "L_pd_bce": 1.00,
        "L_pAUC": 0.40,
        "L_masked_circle_xbm": 0.30,
        "L_q": 0.03,
        "L_bal": 0.05,
    },
    "same_loss_schedule": {
        "steps_0_200": 0.02,
        "steps_200_600": "linear 0.02 -> 0.20",
        "steps_600_1000": "linear 0.20 -> 0.45",
    },
    "pauc_margin": 0.10,
    "xbm_memory_size": XBM_MEMORY_SIZE,
    "sample_counts": {
        "same_pairs_per_step": SAME_PAIRS_PER_STEP,
        "random_impostor_pairs_per_step": RAND_IMP_PAIRS_PER_STEP,
        "pds_hard_impostor_pairs_per_step": PDS_HARD_PAIRS_PER_STEP,
    },
    "forbidden": [
        "PDS-A2 auxiliary",
        "R2/R3/R4",
        "full RASH-KOST / MTSC-lite",
        "joint decoder design",
        "new ECC",
        "teacher branch",
        "source consistency / DANN",
        "local ridge/orientation branch",
        "ranking auxiliary",
        "dynamic stored mask",
        "helper metadata",
        "DB2",
        "DB1 final training/selection/decision",
        "holdout pair mining",
        "best-by-holdout checkpoint selection",
        "raw biometric bits / protected template output",
    ],
}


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
        raise RuntimeError(f"refusing to write outside Week11I root: {path}") from exc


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


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W11D = _load_module(WEEK11D / "src/week11d.py", "week11d_for_week11i")
W11H = _load_module(WEEK11H / "src/week11h.py", "week11h_for_week11i")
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


def _set_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _lr_for_step(step: int) -> float:
    base = float(PDS_A1_CONFIG["lr"])
    min_lr = float(PDS_A1_CONFIG["lr_min"])
    warmup = int(PDS_A1_CONFIG["warmup_steps"])
    if step <= warmup:
        return base * step / max(warmup, 1)
    progress = (step - warmup) / max(STEPS - warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return min_lr + (base - min_lr) * cosine


def _lambda_same(step: int) -> float:
    if step <= 200:
        return 0.02
    if step <= 600:
        return 0.02 + (0.20 - 0.02) * ((step - 200) / 400.0)
    return 0.20 + (0.45 - 0.20) * ((step - 600) / 400.0)


def _load_head_checkpoint(path: Path, device: torch.device) -> StableHead:
    _assert_no_db2(path)
    model = StableHead().to(device)
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def _predict_bits(model: nn.Module, z: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(z.astype(np.float32), dtype=torch.float32, device=device)
    logits = model(x)
    return (logits.detach().cpu().numpy() >= 0.0).astype(np.bool_)


def _bits_for_model(model: nn.Module, bundle: dict[str, Any], device: torch.device) -> dict[str, np.ndarray]:
    return {split: _predict_bits(model, bundle["data"][split]["z"], device) for split in bundle["data"]}


def _sample_np(arr: np.ndarray, total: int, rng: np.random.Generator) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    idx = rng.choice(len(arr), size=total, replace=len(arr) < total)
    return arr[idx].astype(np.int64)


def _all_pair_indices(finger: np.ndarray, source: np.ndarray) -> dict[str, np.ndarray]:
    same: list[tuple[int, int]] = []
    imp: list[tuple[int, int]] = []
    imp_by_context: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i in range(len(finger)):
        for j in range(i + 1, len(finger)):
            if finger[i] == finger[j]:
                same.append((i, j))
            else:
                imp.append((i, j))
                ctx = "cross" if source[i] != source[j] else str(source[i])
                imp_by_context[ctx].append((i, j))
    out = {
        "same_all": np.asarray(same, dtype=np.int64) if same else np.zeros((0, 2), dtype=np.int64),
        "imp_all": np.asarray(imp, dtype=np.int64) if imp else np.zeros((0, 2), dtype=np.int64),
    }
    for key, values in imp_by_context.items():
        out[f"imp_{key}"] = np.asarray(values, dtype=np.int64)
    return out


def _train_arrays(bundle: dict[str, Any]) -> dict[str, Any]:
    return W11D._train_arrays(bundle)


def _torch_key_material(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(KEY_SEED)
    positions = rng.permutation(BIT_DIM)[:BIT_DIM].astype(np.int64)
    mask = rng.integers(0, 2, size=BIT_DIM, dtype=np.uint8).astype(np.bool_)
    sign = np.where(mask, -1.0, 1.0).astype(np.float32)
    return torch.as_tensor(positions, dtype=torch.long, device=device), torch.as_tensor(sign, dtype=torch.float32, device=device)


@torch.no_grad()
def _current_reliability(logits: torch.Tensor, same_pairs: torch.Tensor) -> torch.Tensor:
    bits = logits >= 0.0
    if same_pairs.numel() == 0:
        rel = torch.ones((BIT_DIM,), dtype=torch.float32, device=logits.device)
    else:
        diff = torch.logical_xor(bits[same_pairs[:, 0]], bits[same_pairs[:, 1]]).float()
        rel = (1.0 - diff.mean(dim=0)).clamp(0.01, 1.0)
    return rel.detach()


def _soft_decode_pairs_torch(
    logits: torch.Tensor,
    pairs: torch.Tensor,
    reliability: torch.Tensor,
    positions: torch.Tensor,
    sign: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if pairs.numel() == 0:
        z = torch.zeros((0,), dtype=logits.dtype, device=logits.device)
        return {"p_accept": z, "log_p_accept": z, "accept_logit": z, "p_block_mean": z}
    soft = torch.tanh(ALPHA * logits)
    keyed = soft[:, positions] * sign[None, :]
    weights = reliability[positions].reshape(SECURITY_BITS, REP_COUNT)
    cutoff = torch.quantile(weights, 0.35, dim=1, keepdim=True)
    keep = torch.sigmoid((weights - cutoff) / TAU_E)
    eff_w = keep * weights
    denom = eff_w.sum(dim=1).clamp_min(EPS)
    diff = 0.5 * (1.0 - keyed[pairs[:, 0]] * keyed[pairs[:, 1]])
    diff = diff.reshape((-1, SECURITY_BITS, REP_COUNT))
    err_block = (diff * eff_w[None, :, :]).sum(dim=2) / denom[None, :]
    p_block = torch.sigmoid((0.5 - err_block) / TAU_P)
    log_p_accept = torch.log(p_block.clamp(EPS, 1.0)).sum(dim=1)
    p_accept = torch.exp(log_p_accept).clamp(EPS, 1.0 - EPS)
    accept_logit = torch.logit(p_accept, eps=EPS)
    return {
        "p_accept": p_accept,
        "log_p_accept": log_p_accept,
        "accept_logit": accept_logit,
        "p_block_mean": p_block.mean(dim=1),
    }


def _pair_corr(soft: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.zeros((0,), dtype=soft.dtype, device=soft.device)
    return (soft[pairs[:, 0]] * soft[pairs[:, 1]]).mean(dim=1)


def _balanced_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.numel() == 0:
        return torch.zeros((), dtype=logits.dtype, device=logits.device)
    pos = targets > 0.5
    neg = ~pos
    n = float(targets.numel())
    weights = torch.ones_like(targets)
    if pos.any():
        weights[pos] = n / (2.0 * float(pos.sum().item()))
    if neg.any():
        weights[neg] = n / (2.0 * float(neg.sum().item()))
    return F.binary_cross_entropy_with_logits(logits, targets, weight=weights, reduction="mean")


class PairScoreMemory:
    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self.entries: list[tuple[int, int, float, str]] = []

    def add(self, pairs: np.ndarray, scores: np.ndarray, fold: int) -> None:
        for (left, right), score in zip(pairs.tolist(), scores.tolist()):
            self.entries.append((int(left), int(right), float(score), f"fold{fold}"))
        if len(self.entries) > self.max_size:
            self.entries = sorted(self.entries, key=lambda x: x[2], reverse=True)[: self.max_size]

    def top_pairs(self, k: int) -> np.ndarray:
        if not self.entries:
            return np.zeros((0, 2), dtype=np.int64)
        entries = sorted(self.entries, key=lambda x: x[2], reverse=True)[:k]
        return np.asarray([(e[0], e[1]) for e in entries], dtype=np.int64)

    def audit(self, fold: int) -> dict[str, Any]:
        scores = [e[2] for e in self.entries]
        return {
            "fold": fold,
            "memory_size": int(len(self.entries)),
            "memory_limit": int(self.max_size),
            "stores_pair_indices": True,
            "stores_labels": True,
            "stores_source_fold_metadata": True,
            "stores_detached_p_accept_logit_score": True,
            "stores_logits": False,
            "stores_binary_codes": False,
            "stores_raw_bits": False,
            "stores_protected_templates": False,
            "stores_helper_data": False,
            "stores_raw_biometric_features": False,
            "score_max": float(max(scores)) if scores else math.nan,
            "score_mean": float(np.mean(scores)) if scores else math.nan,
        }


def _train_pds_a1_fold(fold: int, bundle: dict[str, Any], device: torch.device) -> tuple[StableHead, list[dict[str, Any]], dict[str, Any], dict[str, Any], Path]:
    seed = KEY_SEED + fold
    _set_seed(seed, device)
    arrays = _train_arrays(bundle)
    pair_sets = _all_pair_indices(np.asarray(arrays["finger"], dtype=object), np.asarray(arrays["source"], dtype=object))
    x = torch.as_tensor(arrays["z"], dtype=torch.float32, device=device)
    same_all = torch.as_tensor(pair_sets["same_all"], dtype=torch.long, device=device)
    positions, sign = _torch_key_material(device)
    rng = np.random.default_rng(seed + 311)
    model = StableHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(PDS_A1_CONFIG["lr"]), weight_decay=float(PDS_A1_CONFIG["weight_decay"]))
    memory = PairScoreMemory(XBM_MEMORY_SIZE)
    log_rows: list[dict[str, Any]] = []
    hard_pairs_seen_total = 0
    xbm_fallback_steps = 0
    context_counts: defaultdict[str, int] = defaultdict(int)

    for step in range(1, STEPS + 1):
        lr = _lr_for_step(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        reliability = _current_reliability(logits.detach(), same_all)

        same_np = _sample_np(pair_sets["same_all"], SAME_PAIRS_PER_STEP, rng)
        rand_np = _sample_np(pair_sets["imp_all"], RAND_IMP_PAIRS_PER_STEP, rng)
        cand_np = _sample_np(pair_sets["imp_all"], XBM_CANDIDATE_PAIRS, rng)
        same_pairs = torch.as_tensor(same_np, dtype=torch.long, device=device)
        rand_pairs = torch.as_tensor(rand_np, dtype=torch.long, device=device)
        cand_pairs = torch.as_tensor(cand_np, dtype=torch.long, device=device)

        cand_dec = _soft_decode_pairs_torch(logits, cand_pairs, reliability, positions, sign)
        top_k = min(TOP_RISK_POOL, int(cand_pairs.shape[0]))
        if top_k > 0:
            top_idx = torch.topk(cand_dec["p_accept"].detach(), k=top_k).indices
            top_np = cand_np[top_idx.detach().cpu().numpy()]
            top_scores = cand_dec["accept_logit"].detach().cpu().numpy()[top_idx.detach().cpu().numpy()]
            memory.add(top_np, top_scores, fold)
            hard_np = top_np[:PDS_HARD_PAIRS_PER_STEP]
        else:
            hard_np = np.zeros((0, 2), dtype=np.int64)
        if len(hard_np) < PDS_HARD_PAIRS_PER_STEP:
            mem_np = memory.top_pairs(PDS_HARD_PAIRS_PER_STEP)
            if len(mem_np):
                need = PDS_HARD_PAIRS_PER_STEP - len(hard_np)
                hard_np = np.concatenate([hard_np, mem_np[:need]], axis=0)
            if len(hard_np) < PDS_HARD_PAIRS_PER_STEP:
                xbm_fallback_steps += 1
                extra = _sample_np(pair_sets["imp_all"], PDS_HARD_PAIRS_PER_STEP - len(hard_np), rng)
                hard_np = np.concatenate([hard_np, extra], axis=0)
        hard_pairs = torch.as_tensor(hard_np[:PDS_HARD_PAIRS_PER_STEP], dtype=torch.long, device=device)
        hard_pairs_seen_total += int(hard_pairs.shape[0])

        for key, arr in pair_sets.items():
            if key.startswith("imp_") and key != "imp_all":
                context_counts[key] = int(arr.shape[0])

        same_dec = _soft_decode_pairs_torch(logits, same_pairs, reliability, positions, sign)
        rand_dec = _soft_decode_pairs_torch(logits, rand_pairs, reliability, positions, sign)
        hard_dec = _soft_decode_pairs_torch(logits, hard_pairs, reliability, positions, sign)

        bce_logits = torch.cat([same_dec["accept_logit"], rand_dec["accept_logit"], hard_dec["accept_logit"]], dim=0)
        bce_targets = torch.cat(
            [
                torch.ones_like(same_dec["accept_logit"]),
                torch.zeros_like(rand_dec["accept_logit"]),
                torch.zeros_like(hard_dec["accept_logit"]),
            ],
            dim=0,
        )
        loss_pd_bce = _balanced_bce(bce_logits, bce_targets)

        pos_scores = same_dec["accept_logit"]
        neg_scores = torch.cat([rand_dec["accept_logit"], hard_dec["accept_logit"]], dim=0)
        if pos_scores.numel() and neg_scores.numel():
            k = min(int(pos_scores.numel()), int(neg_scores.numel()), PDS_HARD_PAIRS_PER_STEP)
            risky_neg = torch.topk(neg_scores, k=k).values
            pos_for_rank = pos_scores[torch.arange(k, device=device) % pos_scores.numel()]
            loss_pauc = F.softplus(risky_neg - pos_for_rank + float(PDS_A1_CONFIG["pauc_margin"])).mean()
        else:
            loss_pauc = torch.zeros((), dtype=logits.dtype, device=device)

        xbm_np = memory.top_pairs(PDS_HARD_PAIRS_PER_STEP)
        if len(xbm_np) and same_pairs.numel():
            xbm_pairs = torch.as_tensor(xbm_np, dtype=torch.long, device=device)
            xbm_dec = _soft_decode_pairs_torch(logits, xbm_pairs, reliability, positions, sign)
            k = min(int(xbm_dec["accept_logit"].numel()), int(pos_scores.numel()))
            xbm_neg = xbm_dec["accept_logit"][:k]
            xbm_pos = pos_scores[torch.arange(k, device=device) % pos_scores.numel()]
            loss_xbm = F.softplus(xbm_neg - xbm_pos + float(PDS_A1_CONFIG["pauc_margin"])).mean()
        else:
            loss_xbm = torch.zeros((), dtype=logits.dtype, device=device)

        soft = torch.tanh(ALPHA * logits)
        same_dist = (1.0 - _pair_corr(soft, same_pairs)) / 2.0
        loss_same = same_dist.mean() if same_dist.numel() else torch.zeros((), dtype=logits.dtype, device=device)
        loss_q = (1.0 - soft.abs()).pow(2).mean()
        loss_bal = soft.mean(dim=0).pow(2).mean()
        lam_same = _lambda_same(step)
        weights = PDS_A1_CONFIG["loss_weights"]
        loss = (
            float(weights["L_pd_bce"]) * loss_pd_bce
            + float(weights["L_pAUC"]) * loss_pauc
            + float(weights["L_masked_circle_xbm"]) * loss_xbm
            + lam_same * loss_same
            + float(weights["L_q"]) * loss_q
            + float(weights["L_bal"]) * loss_bal
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite PDS-A1 loss on fold {fold} step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(PDS_A1_CONFIG["grad_clip"]))
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite PDS-A1 grad norm on fold {fold} step {step}")
        optimizer.step()

        if step in LOG_STEPS:
            log_rows.append(
                {
                    "run": "PDS-A1_minimal",
                    "fold": fold,
                    "step": step,
                    "seed": seed,
                    "device": str(device),
                    "lr": lr,
                    "lambda_same_t": lam_same,
                    "loss_total": float(loss.detach().cpu().item()),
                    "L_pd_bce": float(loss_pd_bce.detach().cpu().item()),
                    "L_pAUC": float(loss_pauc.detach().cpu().item()),
                    "L_masked_circle_xbm": float(loss_xbm.detach().cpu().item()),
                    "L_same": float(loss_same.detach().cpu().item()),
                    "L_q": float(loss_q.detach().cpu().item()),
                    "L_bal": float(loss_bal.detach().cpu().item()),
                    "same_pairs_sampled": int(same_pairs.shape[0]),
                    "random_impostor_pairs_sampled": int(rand_pairs.shape[0]),
                    "pds_hard_impostor_pairs_sampled": int(hard_pairs.shape[0]),
                    "xbm_memory_size": int(len(memory.entries)),
                    "bce_positive_negative_weighting": "inverse-frequency normalized per batch",
                    "holdout_used_for_training": False,
                    "DB1_final_used_for_training": False,
                    "DB2_accessed": False,
                    "grad_norm": float(grad_norm.detach().cpu().item()),
                }
            )

    sampler_audit = {
        "run": "PDS-A1_minimal",
        "fold": fold,
        "train_sample_count": int(len(arrays["finger"])),
        "same_pair_count_train": int(pair_sets["same_all"].shape[0]),
        "impostor_pair_count_train": int(pair_sets["imp_all"].shape[0]),
        "same_pairs_per_step": SAME_PAIRS_PER_STEP,
        "random_impostor_pairs_per_step": RAND_IMP_PAIRS_PER_STEP,
        "pds_hard_pairs_per_step": PDS_HARD_PAIRS_PER_STEP,
        "hard_pairs_seen_total": int(hard_pairs_seen_total),
        "xbm_fallback_steps": int(xbm_fallback_steps),
        "source_balanced_sampling": "data hygiene only",
        "impostor_context_pair_counts": dict(context_counts),
        "holdout_used_for_sampling": False,
        "DB1_final_used_for_sampling": False,
        "DB2_used_for_sampling": False,
        "false_accept_diagnostic_labels_used_for_training": False,
    }
    xbm_audit = memory.audit(fold)

    ckpt_path = CHECKPOINTS / f"fold{fold}_PDS_A1_Minimal.pt"
    _assert_write_scope(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run": "PDS-A1_minimal",
            "fold": fold,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "config": PDS_A1_CONFIG,
            "final_step": STEPS,
            "loss_log_ref": "results/pds_a1_training_log.csv",
            "sampler_audit_ref": "results/pds_a1_sampler_audit.csv",
            "xbm_audit_ref": "results/pds_a1_xbm_audit.csv",
            "raw_biometric_bits_written": False,
            "protected_templates_written": False,
            "helper_metadata_written": False,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
        },
        ckpt_path,
    )
    return model, log_rows, sampler_audit, xbm_audit, ckpt_path


def _resource_audit(device: torch.device) -> dict[str, Any]:
    files = [
        _file_record(WEEK11H / "results/week11h_decision.json", "week11h_decision"),
        _file_record(WEEK11H / "results/pds_soft_decoder_registry.json", "week11h_soft_decoder_registry"),
        _file_record(WEEK11H / "results/pds_loss_registry.json", "week11h_loss_registry"),
        _file_record(WEEK11H / "results/pds_metric_gate_registry.json", "week11h_metric_gate_registry"),
        _file_record(WEEK11H / "results/pds_forbidden_scope_registry.json", "week11h_forbidden_scope_registry"),
        _file_record(WEEK11G / "results/week11g_decision.json", "week11g_decision"),
        _file_record(WEEK11G / "results/r1bb_cv_eval_summary.json", "week11g_r1bb_summary"),
        _file_record(WEEK11D / "results/r1ba_cv_eval_summary.json", "week11d_r1ba_summary"),
        _file_record(WEEK11A / "results/r1_cv_eval_summary.json", "week11a_r1_summary"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "week7a_current_a2_embeddings"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "week7a_db1_a2_embeddings"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table_diagnostic_only"),
    ]
    week11h = _read_json(WEEK11H / "results/week11h_decision.json")
    payload = {
        "phase": "week11i_pds_a1_minimal_training",
        "timestamp_utc": _now(),
        "training_run": True,
        "training_scope": "PDS-A1 minimal decoder-aware head only",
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
        "week11h_pass": bool(week11h.get("week11h_pass", False)),
        "week11h_surrogate_calibration_grade": week11h.get("surrogate_calibration_grade"),
        "week11h_allow_week11i_pds_a1_training": bool(week11h.get("allow_week11i_pds_a1_training", False)),
        "week11h_selected_tau_e": week11h.get("selected_tau_e"),
        "week11h_selected_tau_p": week11h.get("selected_tau_p"),
        "allow_pds_a2_auxiliary": False,
        "allow_r2_r3_r4": False,
        "allow_db2_gate": False,
        "files": files,
    }
    payload["blocking_issue"] = (
        any((not f["found"]) and f["required"] for f in files)
        or not payload["week11h_pass"]
        or payload["week11h_surrogate_calibration_grade"] != "hard_pass"
        or not payload["week11h_allow_week11i_pds_a1_training"]
        or abs(float(payload["week11h_selected_tau_e"]) - TAU_E) > 1e-12
        or abs(float(payload["week11h_selected_tau_p"]) - TAU_P) > 1e-12
    )
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11I resource audit failed")
    return payload


def _run_preflight(device: torch.device) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    bundles: dict[int, dict[str, Any]] = {}
    details: dict[int, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        bundles[fold] = bundle
        r0_eval = W11D._r0_evaluate_fold(bundle)
        r1_model = _load_head_checkpoint(WEEK11A / f"checkpoints/fold{fold}_R1_MINIMAL_A2_STE_STABLE.pt", device)
        r1_eval = W11D._evaluate_bits(_bits_for_model(r1_model, bundle, device), bundle)
        r1ba_model = _load_head_checkpoint(WEEK11D / f"checkpoints/fold{fold}_R1bA_ImpostorGuarded.pt", device)
        r1ba_eval = W11D._evaluate_bits(_bits_for_model(r1ba_model, bundle, device), bundle)
        r1bb_model = _load_head_checkpoint(WEEK11G / f"checkpoints/fold{fold}_R1bB_GeometryLocked.pt", device)
        r1bb_eval = W11D._evaluate_bits(_bits_for_model(r1bb_model, bundle, device), bundle)
        r0_eval["bits"] = bundle["bits"]
        for name, payload in (("r1", r1_eval), ("r1ba", r1ba_eval), ("r1bb", r1bb_eval)):
            payload["bits"] = _bits_for_model({"r1": r1_model, "r1ba": r1ba_model, "r1bb": r1bb_model}[name], bundle, device)
        for payload in (r0_eval, r1_eval, r1ba_eval, r1bb_eval):
            payload["pairs"] = bundle["pairs"]
        details[fold] = {"r0": r0_eval, "r1": r1_eval, "r1ba": r1ba_eval, "r1bb": r1bb_eval}
        for run_key, run_name in (("r0", "R0_WEEK9F_REPLAY"), ("r1", "R1_REPLAY"), ("r1ba", "R1b-A_REPLAY"), ("r1bb", "R1b-B_REPLAY")):
            payload = details[fold][run_key]
            rows.append(
                {
                    "run": run_name,
                    "fold": fold,
                    "holdout_GAR": payload["holdout_metric"]["gar"],
                    "holdout_FAR": payload["holdout_metric"]["far"],
                    "diag_GAR": payload["diag_metric"]["gar"],
                    "diag_FAR": payload["diag_metric"]["far"],
                    "wrong_key_GAR": payload["wrong_metric"]["gar"],
                    "wrong_key_FAR": payload["wrong_metric"]["far"],
                    "primary_no_key_GAR": 0.0,
                    "DB1_final_used_for_decision": False,
                    "DB2_accessed": False,
                }
            )

    _, r0_summary = W11D._summarize_eval(details, "r0", "R0_WEEK9F_REPLAY", {"holdout_genuine_flip": 0.37837897406684035})
    _, r1_summary = W11D._summarize_eval(details, "r1", "R1_REPLAY", r0_summary)
    _, r1ba_summary = W11D._summarize_eval(details, "r1ba", "R1b-A_REPLAY", r0_summary)
    _, r1bb_summary = W11D._summarize_eval(details, "r1bb", "R1b-B_REPLAY", r0_summary)
    r0_block = W11D._block_distribution(details, "r0", label_value=0)
    r1bb_block = W11D._block_distribution(details, "r1bb", label_value=0)
    r1bb_summary["impostor_block_accept_delta_vs_R0"] = float(r1bb_block["accept_rate"] - r0_block["accept_rate"])
    preflight_pass = (
        abs(r0_summary["holdout_GAR"] - BASELINE_GAR) <= 0.005
        and abs(r0_summary["holdout_FAR"] - BASELINE_FAR) <= 0.002
        and r0_summary["wrong_key_GAR"] == 0.0
        and r0_summary["primary_no_key_GAR"] == 0.0
    )
    payload = {
        "phase": "week11i_preflight_replay",
        "week11h_preflight_pass": bool(preflight_pass),
        "r0_replay_GAR": r0_summary["holdout_GAR"],
        "r0_replay_FAR": r0_summary["holdout_FAR"],
        "r0_GAR_tolerance_pass": abs(r0_summary["holdout_GAR"] - BASELINE_GAR) <= 0.005,
        "r0_FAR_tolerance_pass": abs(r0_summary["holdout_FAR"] - BASELINE_FAR) <= 0.002,
        "r0_wrong_key_GAR": r0_summary["wrong_key_GAR"],
        "r0_primary_no_key_GAR": r0_summary["primary_no_key_GAR"],
        "r1_replay_GAR": r1_summary["holdout_GAR"],
        "r1_replay_FAR": r1_summary["holdout_FAR"],
        "r1ba_replay_GAR": r1ba_summary["holdout_GAR"],
        "r1ba_replay_FAR": r1ba_summary["holdout_FAR"],
        "r1bb_replay_GAR": r1bb_summary["holdout_GAR"],
        "r1bb_replay_FAR": r1bb_summary["holdout_FAR"],
        "candidate_selection_uses_dev_only": True,
        "DB1_final_used_for_decision": False,
        "DB2_accessed": False,
        "rows": rows,
    }
    _write_json(RESULTS / "preflight_replay_summary.json", payload)
    if not preflight_pass:
        raise RuntimeError("Week11I preflight replay failed")
    return bundles, details, r0_summary, r1_summary, r1ba_summary, r1bb_summary


def _evaluate_models(
    models: dict[int, nn.Module],
    bundles: dict[int, dict[str, Any]],
    device: torch.device,
    details: dict[int, dict[str, Any]],
    r0_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for fold, model in models.items():
        bundle = bundles[fold]
        bits = _bits_for_model(model, bundle, device)
        payload = W11D._evaluate_bits(bits, bundle)
        payload["bits"] = bits
        payload["pairs"] = bundle["pairs"]
        details[fold]["pds_a1"] = payload
    rows, summary = W11D._summarize_eval(details, "pds_a1", "PDS-A1_minimal", r0_summary)
    r0_block = W11D._block_distribution(details, "r0", label_value=0)
    pds_block = W11D._block_distribution(details, "pds_a1", label_value=0)
    summary["impostor_block_accept_delta_vs_R0"] = float(pds_block["accept_rate"] - r0_block["accept_rate"])
    _write_csv(RESULTS / "pds_a1_fold_eval_summary.csv", rows)
    _write_json(RESULTS / "pds_a1_cv_eval_summary.json", summary)
    return rows, summary


def _chunk_lt_rate(bits: np.ndarray, pairs: dict[str, np.ndarray], label_value: int) -> float:
    labels = pairs["labels"]
    mask = labels == label_value
    if not mask.any():
        return math.nan
    transformed, _ = W10B._keyed_transform(bits, BIT_DIM, KEY_SEED)
    left = pairs["left"][mask]
    right = pairs["right"][mask]
    xor = np.logical_xor(transformed[left], transformed[right]).reshape((-1, SECURITY_BITS, REP_COUNT))
    chunk_dist = xor.mean(axis=2)
    return float((chunk_dist < 0.20).mean())


def _write_block_chunk_audit(details: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    base_accept: float | None = None
    for run_key, run_name in (("r0", "R0"), ("r1ba", "R1b-A"), ("r1bb", "R1b-B"), ("pds_a1", "PDS-A1")):
        for label_value, label_name in ((1, "genuine"), (0, "impostor")):
            dist = W11D._block_distribution(details, run_key, label_value)
            if run_key == "r0" and label_value == 0:
                base_accept = dist["accept_rate"]
            chunk_rates: list[float] = []
            for fold in range(FOLDS):
                for split in ("current_holdout", "db1_holdout"):
                    chunk_rates.append(_chunk_lt_rate(details[fold][run_key]["bits"][split], details[fold][run_key]["pairs"][split], label_value))
            row = {"run": run_name, "label": label_name}
            row.update(dist)
            row["chunk_distance_lt_0_20_rate"] = float(np.nanmean(chunk_rates)) if chunk_rates else math.nan
            if label_value == 0 and base_accept is not None:
                row["impostor_block_accept_delta_vs_R0"] = float(dist["accept_rate"] - base_accept)
            rows.append(row)
    _write_csv(RESULTS / "pds_a1_block_chunk_audit.csv", rows)
    pds = next(r for r in rows if r["run"] == "PDS-A1" and r["label"] == "impostor")
    metrics = {
        "pds_a1_impostor_accept_rate": float(pds["accept_rate"]),
        "pds_a1_block_accept_delta_vs_R0": float(pds["impostor_block_accept_delta_vs_R0"]),
        "pds_a1_chunk_distance_lt_0_20_rate": float(pds["chunk_distance_lt_0_20_rate"]),
    }
    return rows, metrics


def _write_bit_entropy_audit(details: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        for split in ("current_holdout", "db1_holdout"):
            for run_key, run_name in (("r0", "R0"), ("r1ba", "R1b-A"), ("r1bb", "R1b-B"), ("pds_a1", "PDS-A1")):
                bits = details[fold][run_key]["bits"][split]
                row = {"fold": fold, "split": split, "run": run_name}
                row.update(W11D._bit_stats(bits))
                row.update(W11D._split_flip_summary(bits, details[fold][run_key]["pairs"][split]))
                rows.append(row)
    _write_csv(RESULTS / "pds_a1_bit_entropy_audit.csv", rows)
    return rows


@torch.no_grad()
def _predict_logits(model: nn.Module, z: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(z.astype(np.float32), dtype=torch.float32, device=device)
    return model(x).detach().cpu().numpy().astype(np.float32)


def _write_soft_calibration_audit(models: dict[int, nn.Module], bundles: dict[int, dict[str, Any]], device: torch.device) -> dict[str, Any]:
    aggregate: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)
    for fold, model in models.items():
        bundle = bundles[fold]
        logits = {split: _predict_logits(model, bundle["data"][split]["z"], device) for split in bundle["data"]}
        bits = {split: (value >= 0.0).astype(np.bool_) for split, value in logits.items()}
        reliability = W11D._train_reliability(bits, bundle["pairs"])
        for split_group, split_names in (
            ("train", ("current_train", "db1_train")),
            ("holdout", ("current_holdout", "db1_holdout")),
            ("db1_final_diagnostic", ("db1_final_diagnostic",)),
        ):
            for split in split_names:
                hard = W11D._decode_split(bits, bundle["pairs"], reliability, split)
                soft = W11H._soft_decode_split(logits, bundle["pairs"], reliability, split, TAU_E, TAU_P)
                aggregate[split_group].append(
                    {
                        "prob": soft["p_accept"],
                        "target": hard["accept"].astype(np.float64),
                        "hard_score": hard["score"].astype(np.float64),
                        "labels": bundle["pairs"][split]["labels"].astype(np.float64),
                    }
                )
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for split_group, items in aggregate.items():
        payload = W11H._concat_payload(items)
        metric = W11H._metrics(payload["prob"], payload["target"], payload["hard_score"], payload["labels"])
        row = {"run": "PDS-A1_minimal", "split_group": split_group, "tau_e": TAU_E, "tau_p": TAU_P}
        row.update(metric)
        rows.append(row)
        if split_group == "holdout":
            summary = row
    _write_csv(RESULTS / "pds_a1_soft_decoder_calibration_audit.csv", rows)
    return {
        "post_train_holdout_surrogate_ECE": float(summary.get("ECE", math.nan)),
        "post_train_holdout_surrogate_Brier": float(summary.get("Brier", math.nan)),
        "post_train_holdout_surrogate_Spearman": float(summary.get("Spearman_p_accept_vs_hard_decoder_score", math.nan)),
        "post_train_holdout_top_1pct_impostor_precision": float(summary.get("top_1pct_impostor_precision_with_true_accept", math.nan)),
        "post_train_holdout_top_5pct_impostor_precision": float(summary.get("top_5pct_impostor_precision_with_true_accept", math.nan)),
        "surrogate_calibration_degraded": bool(float(summary.get("ECE", math.inf)) > 0.05),
    }


def _write_security_audit(summary: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "wrong_key": {
            "PDS_A1_GAR": summary["wrong_key_GAR"],
            "PDS_A1_FAR": summary["wrong_key_FAR"],
            "pass": summary["wrong_key_GAR"] == 0.0,
        },
        "primary_no_key": {
            "rule": "strict missing-key/tag reject",
            "PDS_A1_GAR": summary["primary_no_key_GAR"],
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
    _write_json(RESULTS / "pds_a1_security_audit.json", payload)
    return payload


def _full_gate_fail_reasons(summary: dict[str, Any], block: dict[str, float], calibration: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if float(summary["holdout_GAR"]) < 0.23:
        reasons.append("GAR_below_0.23")
    if float(summary["holdout_FAR"]) > 0.03:
        reasons.append("FAR_above_0.03")
    if float(summary["wrong_key_GAR"]) != 0.0:
        reasons.append("wrong_key_nonzero")
    if float(summary["primary_no_key_GAR"]) != 0.0:
        reasons.append("primary_no_key_nonzero")
    if float(summary["holdout_impostor_flip"]) < 0.45:
        reasons.append("impostor_flip_below_0.45")
    if float(summary["effective_rank_proxy"]) < 24.0:
        reasons.append("effective_rank_below_24")
    if float(summary["mean_abs_offdiag_bit_corr"]) > 0.22:
        reasons.append("bit_corr_above_0.22")
    if float(summary["worst_fold_FAR"]) > 0.05:
        reasons.append("worst_fold_FAR_above_0.05")
    if float(block["pds_a1_block_accept_delta_vs_R0"]) > 0.02:
        reasons.append("block_accept_delta_above_0.02")
    if float(calibration["post_train_holdout_surrogate_ECE"]) > 0.05:
        reasons.append("post_train_surrogate_ECE_above_0.05")
    if not bool(summary.get("candidate_selection_uses_dev_only", True)):
        reasons.append("candidate_selection_not_dev_only")
    return reasons


def _mechanism_gate_fail_reasons(summary: dict[str, Any], block: dict[str, float], calibration: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    far = float(summary["holdout_FAR"])
    reduction_vs_r1bb = (R1BB_FAR - far) / max(R1BB_FAR, 1e-12)
    reduction_vs_r1ba = (R1BA_FAR - far) / max(R1BA_FAR, 1e-12)
    summary["FAR_relative_reduction_vs_R1bB"] = reduction_vs_r1bb
    summary["FAR_relative_reduction_vs_R1bA"] = reduction_vs_r1ba
    if reduction_vs_r1bb < 0.40:
        reasons.append("FAR_reduction_vs_R1bB_below_40pct")
    if reduction_vs_r1ba < 0.60:
        reasons.append("FAR_reduction_vs_R1bA_below_60pct")
    if float(summary["holdout_GAR"]) < 0.28:
        reasons.append("GAR_below_0.28")
    if float(summary["holdout_impostor_flip"]) < 0.43:
        reasons.append("impostor_flip_below_0.43")
    if float(block["pds_a1_block_accept_delta_vs_R0"]) > 0.05:
        reasons.append("block_accept_delta_above_0.05")
    if float(block["pds_a1_chunk_distance_lt_0_20_rate"]) > 0.04:
        reasons.append("chunk_lt_0.20_rate_above_0.04")
    if float(calibration["post_train_holdout_surrogate_ECE"]) > 0.05:
        reasons.append("post_train_surrogate_ECE_above_0.05")
    if float(summary["wrong_key_GAR"]) != 0.0:
        reasons.append("wrong_key_nonzero")
    if float(summary["primary_no_key_GAR"]) != 0.0:
        reasons.append("primary_no_key_nonzero")
    if not bool(summary.get("candidate_selection_uses_dev_only", True)):
        reasons.append("candidate_selection_not_dev_only")
    return reasons


def _write_decision(
    resource: dict[str, Any],
    preflight: dict[str, Any],
    r0_summary: dict[str, Any],
    pds_summary: dict[str, Any],
    block: dict[str, float],
    calibration: dict[str, Any],
    checkpoints: list[Path],
) -> dict[str, Any]:
    pds_summary["candidate_selection_uses_dev_only"] = True
    pds_summary["impostor_block_accept_delta_vs_R0"] = block["pds_a1_block_accept_delta_vs_R0"]
    full_reasons = _full_gate_fail_reasons(pds_summary, block, calibration)
    mech_reasons = _mechanism_gate_fail_reasons(pds_summary, block, calibration)
    if not full_reasons:
        grade = "full_gate"
    elif not mech_reasons:
        grade = "mechanism_positive"
    else:
        grade = "fail"
    decision = {
        "phase": "week11i_pds_a1_minimal_training",
        "week11i_execution_pass": True,
        "week11h_preflight_pass": bool(preflight["week11h_preflight_pass"]),
        "pds_a1_training_started": True,
        "pds_a1_signal_grade": grade,
        "full_gate_fail_reasons": full_reasons,
        "mechanism_gate_fail_reasons": mech_reasons,
        "post_train_holdout_surrogate_ECE": calibration["post_train_holdout_surrogate_ECE"],
        "post_train_holdout_surrogate_Brier": calibration["post_train_holdout_surrogate_Brier"],
        "post_train_holdout_surrogate_Spearman": calibration["post_train_holdout_surrogate_Spearman"],
        "surrogate_calibration_degraded": calibration["surrogate_calibration_degraded"],
        "allow_pds_a2_auxiliary_spec": grade == "mechanism_positive",
        "allow_r2_pre_registration": grade == "full_gate",
        "allow_r2_r3_r4": False,
        "allow_db2_gate": False,
        "candidate_selection_uses_dev_only": True,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "old_directories_modified": False,
        "external_download": False,
        "r0_replay_GAR": r0_summary["holdout_GAR"],
        "r0_replay_FAR": r0_summary["holdout_FAR"],
        "pds_a1_holdout_GAR": pds_summary["holdout_GAR"],
        "pds_a1_holdout_FAR": pds_summary["holdout_FAR"],
        "pds_a1_diag_GAR": pds_summary["diag_GAR"],
        "pds_a1_diag_FAR": pds_summary["diag_FAR"],
        "pds_a1_wrong_key_GAR": pds_summary["wrong_key_GAR"],
        "pds_a1_primary_no_key_GAR": pds_summary["primary_no_key_GAR"],
        "pds_a1_impostor_flip": pds_summary["holdout_impostor_flip"],
        "pds_a1_genuine_flip_reduction_vs_R0": pds_summary["holdout_genuine_flip_relative_reduction"],
        "pds_a1_effective_rank": pds_summary["effective_rank_proxy"],
        "pds_a1_mean_abs_offdiag_bit_corr": pds_summary["mean_abs_offdiag_bit_corr"],
        "pds_a1_worst_fold_FAR": pds_summary["worst_fold_FAR"],
        "pds_a1_block_accept_delta_vs_R0": block["pds_a1_block_accept_delta_vs_R0"],
        "pds_a1_chunk_distance_lt_0_20_rate": block["pds_a1_chunk_distance_lt_0_20_rate"],
        "pds_a1_FAR_relative_reduction_vs_R1bB": pds_summary["FAR_relative_reduction_vs_R1bB"],
        "pds_a1_FAR_relative_reduction_vs_R1bA": pds_summary["FAR_relative_reduction_vs_R1bA"],
        "checkpoint_count": len(checkpoints),
        "checkpoints": [_rel(path) for path in checkpoints],
        "checkpoint_policy": "final PDS-A1 head checkpoint per fold only",
        "device": resource["device"],
        "cpu_fallback_used": resource["cpu_fallback_used"],
        "recommended_next_action": "R2_pre_registration_review" if grade == "full_gate" else ("PDS_A2_auxiliary_spec" if grade == "mechanism_positive" else "PDS_A1_failure_attribution_or_paper_pack"),
    }
    _write_json(RESULTS / "week11i_decision.json", decision)
    return decision


def _write_train_config(resource: dict[str, Any]) -> None:
    payload = dict(PDS_A1_CONFIG)
    payload.update(
        {
            "device": resource["device"],
            "cuda_available": resource["cuda_available"],
            "cpu_fallback_used": resource["cpu_fallback_used"],
            "primary_seed_rule": "20260524 + fold",
            "no_hyperparameter_search": True,
            "no_holdout_based_early_stopping": True,
            "final_checkpoint_step": STEPS,
            "log_steps": sorted(LOG_STEPS),
            "BCE_positive_negative_weights": "inverse-frequency normalized per batch",
            "XBM_storage_policy": "pair indices, labels/source/fold metadata, detached p_accept/logit score only",
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
        }
    )
    _write_json(RESULTS / "pds_a1_train_config.json", payload)


def _write_report(decision: dict[str, Any], summary: dict[str, Any], train_rows: list[dict[str, Any]], xbm_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Week11I PDS-A1 Minimal Training Report",
        "",
        "## Scope / Safety",
        "- training_run: True",
        "- training_scope: PDS-A1 minimal decoder-aware head only",
        "- PDS-A1 is not R1b continuation and not R2/R3/R4.",
        f"- DB2_accessed: {decision['DB2_accessed']}",
        f"- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}",
        f"- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}",
        f"- diagnostic_db1_final_used_for_decision: {decision['diagnostic_db1_final_used_for_decision']}",
        f"- candidate_selection_uses_dev_only: {decision['candidate_selection_uses_dev_only']}",
        f"- allow_pds_a2_auxiliary_spec: {decision['allow_pds_a2_auxiliary_spec']}",
        f"- allow_r2_pre_registration: {decision['allow_r2_pre_registration']}",
        "",
        "## Candidate",
        f"- holdout GAR/FAR: {_fmt(summary['holdout_GAR'])} / {_fmt(summary['holdout_FAR'])}",
        f"- DB1 final diagnostic GAR/FAR: {_fmt(summary['diag_GAR'])} / {_fmt(summary['diag_FAR'])}",
        f"- wrong-key GAR: {_fmt(summary['wrong_key_GAR'])}",
        f"- primary no-key GAR: {_fmt(summary['primary_no_key_GAR'])}",
        f"- impostor flip: {_fmt(summary['holdout_impostor_flip'])}",
        f"- genuine flip reduction vs R0: {_fmt(summary['holdout_genuine_flip_relative_reduction'])}",
        f"- effective rank proxy: {_fmt(summary['effective_rank_proxy'])}",
        f"- mean abs offdiag bit corr: {_fmt(summary['mean_abs_offdiag_bit_corr'])}",
        f"- block accept delta vs R0: {_fmt(decision['pds_a1_block_accept_delta_vs_R0'])}",
        f"- chunk distance < 0.20 rate: {_fmt(decision['pds_a1_chunk_distance_lt_0_20_rate'])}",
        f"- post-train holdout surrogate ECE: {_fmt(decision['post_train_holdout_surrogate_ECE'])}",
        f"- surrogate_calibration_degraded: {decision['surrogate_calibration_degraded']}",
        "",
        "## Gate Decision",
        f"- pds_a1_signal_grade: {decision['pds_a1_signal_grade']}",
        f"- full_gate_fail_reasons: `{json.dumps(decision['full_gate_fail_reasons'])}`",
        f"- mechanism_gate_fail_reasons: `{json.dumps(decision['mechanism_gate_fail_reasons'])}`",
        f"- recommended_next_action: {decision['recommended_next_action']}",
        "",
        "## XBM Audit",
        "| fold | memory size | score max | stores logits | stores bits/templates/helper |",
        "| ---: | ---: | ---: | --- | --- |",
    ]
    for row in xbm_rows:
        stores_forbidden = bool(row["stores_logits"] or row["stores_binary_codes"] or row["stores_raw_bits"] or row["stores_protected_templates"] or row["stores_helper_data"])
        lines.append(f"| {row['fold']} | {row['memory_size']} | {_fmt(row['score_max'])} | {row['stores_logits']} | {stores_forbidden} |")
    lines.extend(
        [
            "",
            "## Training Log",
            "| fold | step | loss | L_pd_bce | L_pAUC | L_xbm | lambda_same | L_same |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in train_rows:
        lines.append(
            f"| {row['fold']} | {row['step']} | {_fmt(row['loss_total'])} | {_fmt(row['L_pd_bce'])} | {_fmt(row['L_pAUC'])} | {_fmt(row['L_masked_circle_xbm'])} | {_fmt(row['lambda_same_t'])} | {_fmt(row['L_same'])} |"
        )
    lines.extend(
        [
            "",
            "- PDS-A2, R2/R3/R4, DB2, joint decoder design, new ECC, teacher branch, helper metadata, raw bits, protected templates, and DB1-final selection were not run.",
            "- DB1 final appears only in diagnostic fields and does not affect gates.",
        ]
    )
    path = REPORTS / "week11i_pds_a1_minimal_report.md"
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
    bundles, details, r0_summary, _, _, _ = _run_preflight(device)
    preflight = _read_json(RESULTS / "preflight_replay_summary.json")

    train_rows: list[dict[str, Any]] = []
    sampler_rows: list[dict[str, Any]] = []
    xbm_rows: list[dict[str, Any]] = []
    checkpoints: list[Path] = []
    models: dict[int, StableHead] = {}
    for fold in range(FOLDS):
        model, fold_log, sampler, xbm, ckpt = _train_pds_a1_fold(fold, bundles[fold], device)
        models[fold] = model
        train_rows.extend(fold_log)
        sampler_rows.append(sampler)
        xbm_rows.append(xbm)
        checkpoints.append(ckpt)
    _write_csv(RESULTS / "pds_a1_training_log.csv", train_rows)
    _write_csv(RESULTS / "pds_a1_sampler_audit.csv", sampler_rows)
    _write_csv(RESULTS / "pds_a1_xbm_audit.csv", xbm_rows)

    _, pds_summary = _evaluate_models(models, bundles, device, details, r0_summary)
    _write_bit_entropy_audit(details)
    _, block = _write_block_chunk_audit(details)
    calibration = _write_soft_calibration_audit(models, bundles, device)
    _write_security_audit(pds_summary)
    decision = _write_decision(resource, preflight, r0_summary, pds_summary, block, calibration, checkpoints)
    _write_report(decision, pds_summary, train_rows, xbm_rows)
    return decision


if __name__ == "__main__":
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))
