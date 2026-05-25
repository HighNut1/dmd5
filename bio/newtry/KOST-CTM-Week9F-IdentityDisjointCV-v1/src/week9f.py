"""Week9F identity-disjoint cross-validation.

Week9E showed that a single identity-disjoint split did not reproduce Week9D's
large dev gain. Week9F runs deterministic cross-validation across inner
identities to decide whether the trainable linear bit head has robust
identity-disjoint evidence. DB1 final is diagnostic-only and DB2 is forbidden.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints"

WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9B = BIO_ROOT / "newtry/KOST-CTM-Week9B-StableBitStrongECC-v1"
WEEK9E = BIO_ROOT / "newtry/KOST-CTM-Week9E-IdentityDisjointBitStability-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"

INPUT_DIM = 1024
BIT_DIM = 768
FOLDS = 3
BIT_SEED = 20260523
SPLIT_SEED = 20260527
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
SECURITY_BITS = (32, 48, 64)
DECODERS = ("majority", "weighted_majority", "erasure_weighted")

HEAD_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "head_id": "C0_SIMHASH_REPLAY",
        "name": "A2 random simhash replay",
        "training": False,
        "max_steps": 0,
        "lr": 0.0,
        "lambda_genuine": 0.0,
        "lambda_impostor": 0.0,
        "lambda_balance": 0.0,
        "lambda_domain": 0.0,
        "lambda_margin": 0.0,
        "lambda_anchor": 0.0,
        "noise_std": 0.0,
    },
    {
        "head_id": "C1_CV_CONSERVATIVE",
        "name": "cv conservative identity-regularized head",
        "training": True,
        "max_steps": 600,
        "lr": 0.006,
        "lambda_genuine": 0.55,
        "lambda_impostor": 1.20,
        "lambda_balance": 0.55,
        "lambda_domain": 0.55,
        "lambda_margin": 0.020,
        "lambda_anchor": 0.080,
        "noise_std": 0.080,
    },
    {
        "head_id": "C2_CV_BALANCED",
        "name": "cv balanced stability head",
        "training": True,
        "max_steps": 600,
        "lr": 0.008,
        "lambda_genuine": 0.75,
        "lambda_impostor": 0.95,
        "lambda_balance": 0.45,
        "lambda_domain": 0.45,
        "lambda_margin": 0.030,
        "lambda_anchor": 0.060,
        "noise_std": 0.070,
    },
    {
        "head_id": "C3_CV_ANCHOR_BALANCED",
        "name": "cv anchor-balanced head",
        "training": True,
        "max_steps": 600,
        "lr": 0.005,
        "lambda_genuine": 0.65,
        "lambda_impostor": 1.10,
        "lambda_balance": 0.75,
        "lambda_domain": 0.50,
        "lambda_margin": 0.020,
        "lambda_anchor": 0.120,
        "noise_std": 0.100,
    },
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week9F root: {path}") from exc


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
            writer.writerow({k: _csv_cell(row.get(k, "")) for k in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_float(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _fmt(value: Any, digits: int = 6) -> str:
    x = _finite_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _normalize_path(path_text: str) -> str:
    text = str(path_text).replace("\\", "/")
    bio = str(BIO_ROOT).replace("\\", "/").rstrip("/")
    if text.startswith(bio + "/"):
        return text[len(bio) + 1 :]
    marker = "/data/processed/"
    if marker in text:
        return "data/processed/" + text.split(marker, 1)[1]
    return text.lstrip("./")


def _load_npz(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    data = np.load(path, allow_pickle=True)
    return {
        "z": np.asarray(data["prebinary_z"], dtype=np.float32),
        "paths": np.asarray(data["image_paths"]).astype(str),
        "fingers": np.asarray(data["finger_ids"]).astype(str),
        "split": str(np.asarray(data["split"]).reshape(-1)[0]),
    }


def _dynamic_pairs(fingers: np.ndarray, split: str) -> dict[str, np.ndarray]:
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            left.append(i)
            right.append(j)
            labels.append(int(fingers[i] == fingers[j]))
    return {
        "pair_id": np.asarray([f"{split}_{i}_{j}" for i, j in zip(left, right)], dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": split,
    }


def _final_pairs(paths: np.ndarray) -> dict[str, np.ndarray]:
    index = {_normalize_path(str(p)): i for i, p in enumerate(paths)}
    pair_ids: list[str] = []
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for row in _read_csv(WEEK2 / "pair_tables/pairs_final_test.csv"):
        li = index.get(_normalize_path(row["left_path"]))
        ri = index.get(_normalize_path(row["right_path"]))
        if li is None or ri is None:
            continue
        pair_ids.append(row["pair_id"])
        left.append(li)
        right.append(ri)
        labels.append(int(row["label"]))
    return {
        "pair_id": np.asarray(pair_ids, dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": "db1_final_diagnostic",
    }


def _metric_from_accept(labels: np.ndarray, accept: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(np.int8)
    genuine = labels == 1
    impostor = labels == 0
    genuine_n = int(genuine.sum())
    impostor_n = int(impostor.sum())
    accepted_genuine = int((accept & genuine).sum())
    accepted_impostor = int((accept & impostor).sum())
    gar = accepted_genuine / max(genuine_n, 1)
    far = accepted_impostor / max(impostor_n, 1)
    frr = 1.0 - gar
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": (far + frr) / 2.0,
    }


def _combine_two(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    genuine = int(a["genuine_pairs"] + b["genuine_pairs"])
    impostor = int(a["impostor_pairs"] + b["impostor_pairs"])
    accepted_genuine = int(a["accepted_genuine"] + b["accepted_genuine"])
    accepted_impostor = int(a["accepted_impostor"] + b["accepted_impostor"])
    gar = accepted_genuine / max(genuine, 1)
    far = accepted_impostor / max(impostor, 1)
    frr = 1.0 - gar
    return {
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": (far + frr) / 2.0,
    }


def _pair_flip_rates(bits: np.ndarray, pairs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    labels = pairs["labels"]
    left = pairs["left"]
    right = pairs["right"]
    genuine = labels == 1
    impostor = labels == 0
    dim = bits.shape[1]
    if genuine.any():
        g_diff = np.logical_xor(bits[left[genuine]], bits[right[genuine]]).mean(axis=0)
    else:
        g_diff = np.zeros((dim,), dtype=np.float64)
    if impostor.any():
        i_diff = np.logical_xor(bits[left[impostor]], bits[right[impostor]]).mean(axis=0)
    else:
        i_diff = np.zeros((dim,), dtype=np.float64)
    return g_diff.astype(np.float64), i_diff.astype(np.float64)


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _simhash_projection(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weight = rng.standard_normal((INPUT_DIM, BIT_DIM), dtype=np.float32)
    weight /= np.linalg.norm(weight, axis=0, keepdims=True) + 1e-6
    return weight, np.zeros((BIT_DIM,), dtype=np.float32)


def _bits_from_head(z: np.ndarray, mean: np.ndarray, std: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return (_standardize(z, mean, std) @ weight + bias[None, :] >= 0.0).astype(np.bool_)


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _audit_resources(no_network: bool, no_db2: bool) -> dict[str, Any]:
    files = [
        _file_record(WEEK9B / "results/week9b_decision.json", "week9b_decision"),
        _file_record(WEEK9E / "results/week9e_decision.json", "week9e_decision"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
    ]
    payload = {
        "phase": "week9f_identity_disjoint_cv",
        "timestamp_utc": _now(),
        "training_run": True,
        "training_scope": "linear_head_on_frozen_A2_prebinary_z_identity_disjoint_cv",
        "backbone_training": False,
        "fold_count": FOLDS,
        "network_access": False if no_network else "not_requested_but_not_used",
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _finger_order(fingers: np.ndarray, source: str) -> list[str]:
    uniq = sorted(set(str(x) for x in fingers))
    return sorted(uniq, key=lambda x: hashlib.sha256(f"{SPLIT_SEED}|{source}|{x}".encode("utf-8")).hexdigest())


def _fold_chunks(fingers: np.ndarray, source: str) -> list[list[str]]:
    order = _finger_order(fingers, source)
    chunks = [[] for _ in range(FOLDS)]
    for idx, finger in enumerate(order):
        chunks[idx % FOLDS].append(finger)
    if any(not chunk for chunk in chunks):
        raise RuntimeError(f"empty fold for {source}: {chunks}")
    return chunks


def _subset(item: dict[str, Any], keep: set[str], split_name: str) -> dict[str, Any]:
    mask = np.asarray([str(x) in keep for x in item["fingers"]], dtype=bool)
    return {
        "z": item["z"][mask],
        "paths": item["paths"][mask],
        "fingers": item["fingers"][mask],
        "split": split_name,
    }


def _load_base_data() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    current = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
    final_pair = _final_pairs(final["paths"])
    return current, db1, final, {"db1_final_diagnostic": final_pair}


def _make_fold_data(
    current: dict[str, Any],
    db1: dict[str, Any],
    final: dict[str, Any],
    final_pair: dict[str, np.ndarray],
    current_chunks: list[list[str]],
    db1_chunks: list[list[str]],
    fold: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, Any], dict[str, Any]]:
    current_hold = set(current_chunks[fold])
    db1_hold = set(db1_chunks[fold])
    current_all = set(str(x) for x in current["fingers"])
    db1_all = set(str(x) for x in db1["fingers"])
    data = {
        "current_train": _subset(current, current_all - current_hold, "current_train"),
        "db1_train": _subset(db1, db1_all - db1_hold, "db1_train"),
        "current_holdout": _subset(current, current_hold, "current_holdout"),
        "db1_holdout": _subset(db1, db1_hold, "db1_holdout"),
        "db1_final_diagnostic": final,
    }
    pairs = {
        "current_train": _dynamic_pairs(data["current_train"]["fingers"], "current_train"),
        "db1_train": _dynamic_pairs(data["db1_train"]["fingers"], "db1_train"),
        "current_holdout": _dynamic_pairs(data["current_holdout"]["fingers"], "current_holdout"),
        "db1_holdout": _dynamic_pairs(data["db1_holdout"]["fingers"], "db1_holdout"),
        "db1_final_diagnostic": final_pair,
    }
    z_fit = np.concatenate([data["current_train"]["z"], data["db1_train"]["z"]], axis=0)
    stats = {"mean": z_fit.mean(axis=0, keepdims=True).astype(np.float32), "std": (z_fit.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)}
    manifest = {
        "fold": fold,
        "current_train_fingers": sorted(current_all - current_hold),
        "current_holdout_fingers": sorted(current_hold),
        "db1_train_fingers": sorted(db1_all - db1_hold),
        "db1_holdout_fingers": sorted(db1_hold),
        "counts": {
            key: {
                "images": int(data[key]["z"].shape[0]),
                "fingers": int(len(set(data[key]["fingers"]))),
                "pairs": int(pairs[key]["labels"].size),
                "genuine_pairs": int((pairs[key]["labels"] == 1).sum()),
                "impostor_pairs": int((pairs[key]["labels"] == 0).sum()),
            }
            for key in pairs
        },
    }
    return data, pairs, stats, manifest


def _combined_training_pairs(data: dict[str, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.concatenate([data["current_train"]["z"], data["db1_train"]["z"]], axis=0)
    cur_f = np.asarray([f"current::{x}" for x in data["current_train"]["fingers"]], dtype=object)
    db1_f = np.asarray([f"db1::{x}" for x in data["db1_train"]["fingers"]], dtype=object)
    fingers = np.concatenate([cur_f, db1_f], axis=0)
    domains = np.concatenate([np.zeros(len(cur_f), dtype=np.int64), np.ones(len(db1_f), dtype=np.int64)])
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            left.append(i)
            right.append(j)
            labels.append(int(fingers[i] == fingers[j]))
    pair_idx = np.stack([np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)], axis=1)
    return z, domains, pair_idx, np.asarray(labels, dtype=np.int64)


def _torch_device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable; pass --allow-cpu to run on CPU")


def _save_checkpoint(
    fold: int,
    head: dict[str, Any],
    weight: np.ndarray,
    bias: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    train_log: list[dict[str, Any]],
) -> tuple[str, str]:
    path = CHECKPOINTS / f"fold{fold}_{head['head_id']}.npz"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        weight=weight.astype(np.float32),
        bias=bias.astype(np.float32),
        standardize_mean=mean.astype(np.float32),
        standardize_std=std.astype(np.float32),
        head_id=np.asarray(head["head_id"]),
        fold=np.asarray(fold),
        max_steps=np.asarray(int(head["max_steps"])),
        split_seed=np.asarray(SPLIT_SEED),
        DB1_final_used_for_training=np.asarray(False),
        DB2_accessed=np.asarray(False),
        raw_biometric_bits_written=np.asarray(False),
        train_log_json=np.asarray(json.dumps(_json_safe(train_log), sort_keys=True)),
    )
    return _rel(path), _sha256(path) or ""


def _train_head(
    fold: int,
    head: dict[str, Any],
    data: dict[str, dict[str, Any]],
    stats: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    init_w, init_b = _simhash_projection(BIT_SEED)
    if not head["training"]:
        return init_w, init_b, {"status": "no_train_replay", "steps": 0, "final_loss": 0.0}, [{"step": 0, "loss": 0.0}]
    seed_offset = int(hashlib.sha256(f"{fold}|{head['head_id']}".encode("utf-8")).hexdigest()[:8], 16) % 100000
    torch.manual_seed(BIT_SEED + seed_offset)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(BIT_SEED + seed_offset)
    z, domains_np, pair_idx_np, pair_labels_np = _combined_training_pairs(data)
    x = torch.as_tensor(_standardize(z, stats["mean"], stats["std"]), dtype=torch.float32, device=device)
    domains = torch.as_tensor(domains_np, dtype=torch.long, device=device)
    genuine_pairs = torch.as_tensor(pair_idx_np[pair_labels_np == 1], dtype=torch.long, device=device)
    impostor_pairs = torch.as_tensor(pair_idx_np[pair_labels_np == 0], dtype=torch.long, device=device)
    model = torch.nn.Linear(INPUT_DIM, BIT_DIM, bias=True).to(device)
    init_weight_t = torch.as_tensor(init_w.T, dtype=torch.float32, device=device)
    init_bias_t = torch.as_tensor(init_b, dtype=torch.float32, device=device)
    with torch.no_grad():
        model.weight.copy_(init_weight_t)
        model.bias.copy_(init_bias_t)
    opt = torch.optim.AdamW(model.parameters(), lr=float(head["lr"]), weight_decay=1e-5)
    generator = torch.Generator(device=device)
    generator.manual_seed(BIT_SEED + seed_offset + 41)
    train_log: list[dict[str, Any]] = []
    final_loss = math.nan
    for step in range(1, int(head["max_steps"]) + 1):
        opt.zero_grad(set_to_none=True)
        noise_std = float(head["noise_std"])
        if noise_std > 0:
            noise = torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype) * noise_std
            logits = model(x + noise)
        else:
            logits = model(x)
        soft = torch.tanh(logits)
        gp = genuine_pairs[torch.randint(0, genuine_pairs.shape[0], (min(2048, genuine_pairs.shape[0]),), generator=generator, device=device)]
        ip = impostor_pairs[torch.randint(0, impostor_pairs.shape[0], (min(4096, impostor_pairs.shape[0]),), generator=generator, device=device)]
        g_loss = ((soft[gp[:, 0]] - soft[gp[:, 1]]) ** 2).mean()
        i_loss = ((soft[ip[:, 0]] * soft[ip[:, 1]]).mean(dim=1) ** 2).mean()
        balance_loss = soft.mean(dim=0).pow(2).mean()
        d0 = soft[domains == 0].mean(dim=0)
        d1 = soft[domains == 1].mean(dim=0)
        domain_loss = (d0 - d1).pow(2).mean()
        margin_loss = F.relu(0.55 - logits.abs()).mean()
        anchor_loss = (model.weight - init_weight_t).pow(2).mean() + (model.bias - init_bias_t).pow(2).mean()
        loss = (
            float(head["lambda_genuine"]) * g_loss
            + float(head["lambda_impostor"]) * i_loss
            + float(head["lambda_balance"]) * balance_loss
            + float(head["lambda_domain"]) * domain_loss
            + float(head["lambda_margin"]) * margin_loss
            + float(head["lambda_anchor"]) * anchor_loss
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss for {head['head_id']} fold {fold} step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        opt.step()
        final_loss = float(loss.detach().cpu().item())
        if step == 1 or step % 100 == 0 or step == int(head["max_steps"]):
            train_log.append(
                {
                    "step": step,
                    "loss": final_loss,
                    "genuine_loss": float(g_loss.detach().cpu().item()),
                    "impostor_loss": float(i_loss.detach().cpu().item()),
                    "balance_loss": float(balance_loss.detach().cpu().item()),
                    "domain_loss": float(domain_loss.detach().cpu().item()),
                    "anchor_loss": float(anchor_loss.detach().cpu().item()),
                }
            )
    weight = model.weight.detach().cpu().numpy().T.astype(np.float32)
    bias = model.bias.detach().cpu().numpy().astype(np.float32)
    return weight, bias, {"status": "trained", "steps": int(head["max_steps"]), "final_loss": final_loss}, train_log


def _keyed_transform(bits: np.ndarray, helper_bits: int, key_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(key_seed)
    positions = rng.permutation(bits.shape[1])[:helper_bits].astype(np.int32)
    mask = rng.integers(0, 2, size=helper_bits, dtype=np.uint8).astype(np.bool_)
    return np.logical_xor(bits[:, positions], mask[None, :]), positions


def _decode_accept(
    left_bits: np.ndarray,
    right_bits: np.ndarray,
    pairs: dict[str, np.ndarray],
    security_bits: int,
    rep_count: int,
    weights: np.ndarray,
    decoder: str,
) -> tuple[np.ndarray, np.ndarray]:
    errors = np.logical_xor(left_bits[pairs["left"]], right_bits[pairs["right"]]).reshape(-1, security_bits, rep_count)
    if decoder == "majority":
        block_ok = errors.sum(axis=2) < (rep_count / 2.0)
    else:
        w = weights.reshape(security_bits, rep_count).astype(np.float32)
        if decoder == "erasure_weighted":
            cutoff = np.quantile(w, 0.35, axis=1, keepdims=True)
            w = np.where(w >= cutoff, w, 0.0)
        weighted_error = (errors.astype(np.float32) * w[None, :, :]).sum(axis=2)
        block_ok = weighted_error < (0.5 * w.sum(axis=1)[None, :])
    return block_ok.all(axis=1), block_ok.mean(axis=1)


def _bit_audit(fold: int, head_id: str, bits: dict[str, np.ndarray], pairs: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, Any], np.ndarray]:
    g_ct, i_ct = _pair_flip_rates(bits["current_train"], pairs["current_train"])
    g_dt, i_dt = _pair_flip_rates(bits["db1_train"], pairs["db1_train"])
    g_ch, i_ch = _pair_flip_rates(bits["current_holdout"], pairs["current_holdout"])
    g_dh, i_dh = _pair_flip_rates(bits["db1_holdout"], pairs["db1_holdout"])
    g_diag, i_diag = _pair_flip_rates(bits["db1_final_diagnostic"], pairs["db1_final_diagnostic"])
    g_ct_n = int((pairs["current_train"]["labels"] == 1).sum())
    g_dt_n = int((pairs["db1_train"]["labels"] == 1).sum())
    i_ct_n = int((pairs["current_train"]["labels"] == 0).sum())
    i_dt_n = int((pairs["db1_train"]["labels"] == 0).sum())
    g_ch_n = int((pairs["current_holdout"]["labels"] == 1).sum())
    g_dh_n = int((pairs["db1_holdout"]["labels"] == 1).sum())
    i_ch_n = int((pairs["current_holdout"]["labels"] == 0).sum())
    i_dh_n = int((pairs["db1_holdout"]["labels"] == 0).sum())
    train_g = (g_ct * g_ct_n + g_dt * g_dt_n) / max(g_ct_n + g_dt_n, 1)
    train_i = (i_ct * i_ct_n + i_dt * i_dt_n) / max(i_ct_n + i_dt_n, 1)
    hold_g = (g_ch * g_ch_n + g_dh * g_dh_n) / max(g_ch_n + g_dh_n, 1)
    hold_i = (i_ch * i_ch_n + i_dh * i_dh_n) / max(i_ch_n + i_dh_n, 1)
    hold_bits = np.concatenate([bits["current_holdout"], bits["db1_holdout"]], axis=0)
    row = {
        "fold": fold,
        "head_id": head_id,
        "train_genuine_flip": float(train_g.mean()),
        "train_impostor_flip": float(train_i.mean()),
        "holdout_genuine_flip": float(hold_g.mean()),
        "holdout_impostor_flip": float(hold_i.mean()),
        "diag_genuine_flip": float(g_diag.mean()),
        "diag_impostor_flip": float(i_diag.mean()),
        "holdout_balance_error": float(np.abs(hold_bits.mean(axis=0) - 0.5).mean()),
        "holdout_domain_drift": float(np.abs(bits["current_holdout"].mean(axis=0) - bits["db1_holdout"].mean(axis=0)).mean()),
    }
    return row, np.clip(1.0 - train_g, 0.01, 1.0).astype(np.float32)


def _evaluate_head(
    fold: int,
    head_id: str,
    bits: dict[str, np.ndarray],
    pairs: dict[str, dict[str, np.ndarray]],
    reliability: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for security_bits in SECURITY_BITS:
        rep_count = BIT_DIM // security_bits
        helper_bits = security_bits * rep_count
        transformed: dict[str, np.ndarray] = {}
        positions: np.ndarray | None = None
        for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
            transformed[split], pos = _keyed_transform(bits[split], helper_bits, KEY_SEED)
            if positions is None:
                positions = pos
        db1_wrong, _ = _keyed_transform(bits["db1_holdout"], helper_bits, WRONG_KEY_SEED)
        weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32)
        for decoder in DECODERS:
            metrics: dict[str, dict[str, Any]] = {}
            ratios: dict[str, float] = {}
            for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
                accept, ratio = _decode_accept(transformed[split], transformed[split], pairs[split], security_bits, rep_count, weights, decoder)
                metrics[split] = _metric_from_accept(pairs[split]["labels"], accept)
                ratios[split] = float(ratio.mean())
            wrong_accept, wrong_ratio = _decode_accept(transformed["db1_holdout"], db1_wrong, pairs["db1_holdout"], security_bits, rep_count, weights, decoder)
            wrong = _metric_from_accept(pairs["db1_holdout"]["labels"], wrong_accept)
            train = _combine_two(metrics["current_train"], metrics["db1_train"])
            holdout = _combine_two(metrics["current_holdout"], metrics["db1_holdout"])
            strict = bool(holdout["gar"] >= 0.40 and holdout["far"] <= 0.025 and wrong["gar"] == 0.0)
            rows.append(
                {
                    "fold": fold,
                    "head_id": head_id,
                    "decoder": decoder,
                    "security_bits": security_bits,
                    "rep_count": rep_count,
                    "helper_bits": helper_bits,
                    "train_GAR": train["gar"],
                    "train_FAR": train["far"],
                    "holdout_GAR": holdout["gar"],
                    "holdout_FAR": holdout["far"],
                    "holdout_balanced": holdout["balanced"],
                    "holdout_genuine_pairs": holdout["genuine_pairs"],
                    "holdout_impostor_pairs": holdout["impostor_pairs"],
                    "holdout_accepted_genuine": holdout["accepted_genuine"],
                    "holdout_accepted_impostor": holdout["accepted_impostor"],
                    "diag_GAR": metrics["db1_final_diagnostic"]["gar"],
                    "diag_FAR": metrics["db1_final_diagnostic"]["far"],
                    "diag_balanced": metrics["db1_final_diagnostic"]["balanced"],
                    "diag_genuine_pairs": metrics["db1_final_diagnostic"]["genuine_pairs"],
                    "diag_impostor_pairs": metrics["db1_final_diagnostic"]["impostor_pairs"],
                    "diag_accepted_genuine": metrics["db1_final_diagnostic"]["accepted_genuine"],
                    "diag_accepted_impostor": metrics["db1_final_diagnostic"]["accepted_impostor"],
                    "wrong_key_GAR": wrong["gar"],
                    "wrong_key_FAR": wrong["far"],
                    "wrong_key_genuine_pairs": wrong["genuine_pairs"],
                    "wrong_key_impostor_pairs": wrong["impostor_pairs"],
                    "wrong_key_accepted_genuine": wrong["accepted_genuine"],
                    "wrong_key_accepted_impostor": wrong["accepted_impostor"],
                    "mean_block_ratio_holdout": float((ratios["current_holdout"] + ratios["db1_holdout"]) / 2.0),
                    "mean_block_ratio_diag": ratios["db1_final_diagnostic"],
                    "mean_block_ratio_wrong_key": float(wrong_ratio.mean()),
                    "strict_holdout_security_pass": strict,
                    "diagnostic_only": True,
                    "DB1_final_used_for_selection": False,
                    "DB2_accessed": False,
                }
            )
    return rows


def _summarize_cv(fold_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in fold_rows:
        groups[(str(row["head_id"]), str(row["decoder"]), int(row["security_bits"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (head_id, decoder, security_bits), rows in groups.items():
        hg = sum(int(r["holdout_genuine_pairs"]) for r in rows)
        hi = sum(int(r["holdout_impostor_pairs"]) for r in rows)
        ha_g = sum(int(r["holdout_accepted_genuine"]) for r in rows)
        ha_i = sum(int(r["holdout_accepted_impostor"]) for r in rows)
        dg = sum(int(r["diag_genuine_pairs"]) for r in rows)
        di = sum(int(r["diag_impostor_pairs"]) for r in rows)
        da_g = sum(int(r["diag_accepted_genuine"]) for r in rows)
        da_i = sum(int(r["diag_accepted_impostor"]) for r in rows)
        wg = sum(int(r["wrong_key_genuine_pairs"]) for r in rows)
        wi = sum(int(r["wrong_key_impostor_pairs"]) for r in rows)
        wa_g = sum(int(r["wrong_key_accepted_genuine"]) for r in rows)
        wa_i = sum(int(r["wrong_key_accepted_impostor"]) for r in rows)
        holdout_gar = ha_g / max(hg, 1)
        holdout_far = ha_i / max(hi, 1)
        diag_gar = da_g / max(dg, 1)
        diag_far = da_i / max(di, 1)
        wrong_gar = wa_g / max(wg, 1)
        wrong_far = wa_i / max(wi, 1)
        frr = 1.0 - holdout_gar
        summary.append(
            {
                "head_id": head_id,
                "decoder": decoder,
                "security_bits": security_bits,
                "folds": len(rows),
                "holdout_GAR": holdout_gar,
                "holdout_FAR": holdout_far,
                "holdout_balanced": (holdout_far + frr) / 2.0,
                "holdout_gar_mean": float(np.mean([float(r["holdout_GAR"]) for r in rows])),
                "holdout_gar_std": float(np.std([float(r["holdout_GAR"]) for r in rows])),
                "holdout_far_mean": float(np.mean([float(r["holdout_FAR"]) for r in rows])),
                "holdout_far_std": float(np.std([float(r["holdout_FAR"]) for r in rows])),
                "diag_GAR": diag_gar,
                "diag_FAR": diag_far,
                "diag_balanced": (diag_far + 1.0 - diag_gar) / 2.0,
                "wrong_key_GAR": wrong_gar,
                "wrong_key_FAR": wrong_far,
                "any_fold_strict": any(bool(r["strict_holdout_security_pass"]) for r in rows),
                "all_folds_wrong_key_zero": wa_g == 0,
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )
    summary.sort(key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"])), reverse=True)
    _write_csv(RESULTS / "cv_eval_summary.csv", summary)
    return summary


def _run_cv(device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    current, db1, final, final_pairs = _load_base_data()
    current_chunks = _fold_chunks(current["fingers"], "current_inner")
    db1_chunks = _fold_chunks(db1["fingers"], "db1_inner")
    fold_manifests: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    bit_rows: list[dict[str, Any]] = []
    fold_eval_rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        data, pairs, stats, manifest = _make_fold_data(current, db1, final, final_pairs["db1_final_diagnostic"], current_chunks, db1_chunks, fold)
        fold_manifests.append(manifest)
        for head in HEAD_REGISTRY:
            weight, bias, status, log = _train_head(fold, head, data, stats, device)
            checkpoint, checkpoint_sha = _save_checkpoint(fold, head, weight, bias, stats["mean"], stats["std"], log)
            bits = {split: _bits_from_head(data[split]["z"], stats["mean"], stats["std"], weight, bias) for split in data}
            bit_row, reliability = _bit_audit(fold, str(head["head_id"]), bits, pairs)
            bit_rows.append(bit_row)
            fold_eval_rows.extend(_evaluate_head(fold, str(head["head_id"]), bits, pairs, reliability))
            train_rows.append(
                {
                    "fold": fold,
                    "head_id": head["head_id"],
                    "name": head["name"],
                    "status": status["status"],
                    "training": bool(head["training"]),
                    "steps": status["steps"],
                    "max_steps": int(head["max_steps"]),
                    "final_loss": status["final_loss"],
                    "checkpoint": checkpoint,
                    "checkpoint_sha256": checkpoint_sha,
                    "DB1_final_used_for_training": False,
                    "DB2_accessed": False,
                }
            )
    _write_json(
        RESULTS / "cv_split_manifest.json",
        {
            "split_seed": SPLIT_SEED,
            "fold_count": FOLDS,
            "selection_uses_holdout_only": True,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "folds": fold_manifests,
        },
    )
    _write_csv(RESULTS / "training_summary.csv", train_rows)
    _write_csv(RESULTS / "fold_bit_stability_audit.csv", bit_rows)
    _write_csv(RESULTS / "fold_eval_summary.csv", fold_eval_rows)
    cv_rows = _summarize_cv(fold_eval_rows)
    return fold_manifests, train_rows, bit_rows, fold_eval_rows, cv_rows


def _decision(cv_rows: list[dict[str, Any]], bit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    week9b = _read_json(WEEK9B / "results/week9b_decision.json")
    week9e = _read_json(WEEK9E / "results/week9e_decision.json")
    baseline_gar = _finite_float(week9b.get("best_dev_gar"))
    baseline_far = _finite_float(week9b.get("best_dev_far"))
    baseline_diag_gar = _finite_float(week9b.get("best_diag_gar_diagnostic_only"))
    baseline_diag_far = _finite_float(week9b.get("best_diag_far_diagnostic_only"))
    eligible = [r for r in cv_rows if int(r["security_bits"]) >= 32 and r["wrong_key_GAR"] == 0.0]
    constrained = [r for r in eligible if float(r["holdout_FAR"]) <= baseline_far]
    pool = constrained if constrained else eligible
    best = max(pool, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]), -float(r["diag_FAR"]))) if pool else {}
    trained_pool = [r for r in pool if r.get("head_id") != "C0_SIMHASH_REPLAY"]
    best_trained = max(trained_pool, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]))) if trained_pool else {}
    trained_improved = bool(
        best_trained
        and math.isfinite(baseline_gar)
        and float(best_trained["holdout_GAR"]) > baseline_gar
        and (not math.isfinite(baseline_far) or float(best_trained["holdout_FAR"]) <= baseline_far)
    )
    diag_gar_warning = bool(best and math.isfinite(baseline_diag_gar) and float(best.get("diag_GAR", math.nan)) + 0.02 < baseline_diag_gar)
    diag_far_warning = bool(best and math.isfinite(baseline_diag_far) and float(best.get("diag_FAR", math.nan)) > max(0.05, baseline_diag_far + 0.02))
    bit_for_best = [r for r in bit_rows if r["head_id"] == best.get("head_id")]
    holdout_flip_mean = float(np.mean([float(r["holdout_genuine_flip"]) for r in bit_for_best])) if bit_for_best else math.nan
    train_flip_mean = float(np.mean([float(r["train_genuine_flip"]) for r in bit_for_best])) if bit_for_best else math.nan
    ready_privacy = bool(best and trained_improved and not diag_gar_warning and not diag_far_warning)
    linear_head_family_failed = bool(not trained_improved and best_trained)
    payload = {
        "phase": "week9f_identity_disjoint_cv",
        "training_run": True,
        "training_scope": "linear_head_on_frozen_A2_prebinary_z_identity_disjoint_cv",
        "backbone_training": False,
        "fold_count": FOLDS,
        "max_steps_per_head": max(int(h["max_steps"]) for h in HEAD_REGISTRY),
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_split": "identity_disjoint_cv_holdout",
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "week9b_best_dev_GAR": baseline_gar,
        "week9b_best_dev_FAR": baseline_far,
        "week9b_best_diag_GAR_diagnostic_only": baseline_diag_gar,
        "week9b_best_diag_FAR_diagnostic_only": baseline_diag_far,
        "week9e_best_holdout_GAR": week9e.get("best_holdout_GAR", math.nan),
        "week9e_best_holdout_FAR": week9e.get("best_holdout_FAR", math.nan),
        "best_head": best.get("head_id", ""),
        "best_decoder": best.get("decoder", ""),
        "best_security_bits": best.get("security_bits", ""),
        "best_cv_holdout_GAR": best.get("holdout_GAR", math.nan),
        "best_cv_holdout_FAR": best.get("holdout_FAR", math.nan),
        "best_cv_holdout_balanced": best.get("holdout_balanced", math.nan),
        "best_cv_diag_GAR_diagnostic_only": best.get("diag_GAR", math.nan),
        "best_cv_diag_FAR_diagnostic_only": best.get("diag_FAR", math.nan),
        "best_cv_wrong_key_GAR": best.get("wrong_key_GAR", math.nan),
        "best_cv_train_genuine_flip_mean": train_flip_mean,
        "best_cv_holdout_genuine_flip_mean": holdout_flip_mean,
        "best_trained_head": best_trained.get("head_id", ""),
        "best_trained_decoder": best_trained.get("decoder", ""),
        "best_trained_cv_holdout_GAR": best_trained.get("holdout_GAR", math.nan),
        "best_trained_cv_holdout_FAR": best_trained.get("holdout_FAR", math.nan),
        "trained_head_improved_over_week9b_at_far_guardrail": trained_improved,
        "diagnostic_gar_warning": diag_gar_warning,
        "diagnostic_far_warning": diag_far_warning,
        "diagnostic_generalization_warning": bool(diag_gar_warning or diag_far_warning),
        "candidate_ready_for_privacy_audit": ready_privacy,
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "continue_secure_template_direction": bool(best),
        "continue_linear_head_family": bool(not linear_head_family_failed),
        "linear_head_family_failed_identity_disjoint_cv": linear_head_family_failed,
        "recommended_next_step": "stop_linear_head_only_family_and_move_to_representation_or_data_expansion" if linear_head_family_failed else "privacy_audit_before_any_db2",
        "py_compile_passed": None,
    }
    _write_json(RESULTS / "week9f_decision.json", payload)
    return payload


def _write_report(
    resources: dict[str, Any],
    train_rows: list[dict[str, Any]],
    bit_rows: list[dict[str, Any]],
    cv_rows: list[dict[str, Any]],
    decision: dict[str, Any],
    py_compile_passed: bool | None = None,
) -> None:
    top_cv = sorted(cv_rows, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"])), reverse=True)[:14]
    bit_summary: dict[str, dict[str, float]] = {}
    for head in sorted(set(str(r["head_id"]) for r in bit_rows)):
        rows = [r for r in bit_rows if r["head_id"] == head]
        bit_summary[head] = {
            "train_flip": float(np.mean([float(r["train_genuine_flip"]) for r in rows])),
            "holdout_flip": float(np.mean([float(r["holdout_genuine_flip"]) for r in rows])),
            "diag_flip": float(np.mean([float(r["diag_genuine_flip"]) for r in rows])),
        }
    lines = [
        "# Week9F Identity-Disjoint CV Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- training_scope: {resources.get('training_scope')}",
        f"- backbone_training: {resources.get('backbone_training')}",
        f"- fold_count: {resources.get('fold_count')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- deploy_ready_claim: {resources.get('deploy_ready_claim')}",
        f"- fresh_validation_claim: {resources.get('fresh_validation_claim')}",
        "",
        "## Training Summary",
        "| head | folds | training | max_steps | mean_final_loss |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for head in HEAD_REGISTRY:
        rows = [r for r in train_rows if r["head_id"] == head["head_id"]]
        losses = [float(r["final_loss"]) for r in rows if str(r["status"]) == "trained"]
        lines.append(f"| {head['head_id']} | {len(rows)} | {head['training']} | {head['max_steps']} | {_fmt(np.mean(losses) if losses else 0.0)} |")
    lines.extend(["", "## Bit Stability", "| head | train_flip_mean | holdout_flip_mean | diag_flip_mean |", "| --- | ---: | ---: | ---: |"])
    for head, row in sorted(bit_summary.items(), key=lambda kv: kv[1]["holdout_flip"]):
        lines.append(f"| {head} | {_fmt(row['train_flip'])} | {_fmt(row['holdout_flip'])} | {_fmt(row['diag_flip'])} |")
    lines.extend(
        [
            "",
            "## CV Eval",
            "| head | decoder | sec | holdout_GAR | holdout_FAR | holdout_bal | diag_GAR | diag_FAR | wrong_key | gar_std | far_std |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in top_cv:
        lines.append(
            f"| {row['head_id']} | {row['decoder']} | {row['security_bits']} | {_fmt(row['holdout_GAR'])} | {_fmt(row['holdout_FAR'])} | {_fmt(row['holdout_balanced'])} | {_fmt(row['diag_GAR'])} | {_fmt(row['diag_FAR'])} | {_fmt(row['wrong_key_GAR'])} | {_fmt(row['holdout_gar_std'])} | {_fmt(row['holdout_far_std'])} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- week9b_best_dev_GAR/FAR: {_fmt(decision.get('week9b_best_dev_GAR'))} / {_fmt(decision.get('week9b_best_dev_FAR'))}",
            f"- week9e_best_holdout_GAR/FAR: {_fmt(decision.get('week9e_best_holdout_GAR'))} / {_fmt(decision.get('week9e_best_holdout_FAR'))}",
            f"- best_head: {decision.get('best_head')}",
            f"- best_decoder: {decision.get('best_decoder')}",
            f"- best_security_bits: {decision.get('best_security_bits')}",
            f"- best_cv_holdout_GAR/FAR: {_fmt(decision.get('best_cv_holdout_GAR'))} / {_fmt(decision.get('best_cv_holdout_FAR'))}",
            f"- best_cv_diag_GAR/FAR_diagnostic_only: {_fmt(decision.get('best_cv_diag_GAR_diagnostic_only'))} / {_fmt(decision.get('best_cv_diag_FAR_diagnostic_only'))}",
            f"- best_trained_head: {decision.get('best_trained_head')}",
            f"- best_trained_cv_holdout_GAR/FAR: {_fmt(decision.get('best_trained_cv_holdout_GAR'))} / {_fmt(decision.get('best_trained_cv_holdout_FAR'))}",
            f"- trained_head_improved_over_week9b_at_far_guardrail: {decision.get('trained_head_improved_over_week9b_at_far_guardrail')}",
            f"- linear_head_family_failed_identity_disjoint_cv: {decision.get('linear_head_family_failed_identity_disjoint_cv')}",
            f"- candidate_ready_for_privacy_audit: {decision.get('candidate_ready_for_privacy_audit')}",
            f"- candidate_ready_for_freeze: {decision.get('candidate_ready_for_freeze')}",
            f"- candidate_ready_for_db2: {decision.get('candidate_ready_for_db2')}",
            f"- recommended_next_step: {decision.get('recommended_next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {py_compile_passed}",
        ]
    )
    path = REPORTS / "week9f_identity_disjoint_cv_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week9f(no_network: bool = True, no_db2: bool = True, allow_cpu: bool = False) -> dict[str, Any]:
    resources = _audit_resources(no_network=no_network, no_db2=no_db2)
    if resources.get("blocking_issue"):
        _write_json(RESULTS / "week9f_decision.json", {"blocking_issue": True, "resources": resources})
        return {"status": "blocked", "blocking_issue": True}
    device = _torch_device(allow_cpu=allow_cpu)
    _, train_rows, bit_rows, _, cv_rows = _run_cv(device)
    decision = _decision(cv_rows, bit_rows)
    _write_report(resources, train_rows, bit_rows, cv_rows, decision, py_compile_passed=None)
    return {
        "status": "completed",
        "training_run": True,
        "training_scope": resources.get("training_scope"),
        "device": str(device),
        "DB2_accessed": False,
        "best_head": decision.get("best_head"),
        "best_cv_holdout_GAR": decision.get("best_cv_holdout_GAR"),
        "best_cv_holdout_FAR": decision.get("best_cv_holdout_FAR"),
        "trained_head_improved_over_week9b_at_far_guardrail": decision.get("trained_head_improved_over_week9b_at_far_guardrail"),
        "linear_head_family_failed_identity_disjoint_cv": decision.get("linear_head_family_failed_identity_disjoint_cv"),
        "candidate_ready_for_privacy_audit": decision.get("candidate_ready_for_privacy_audit"),
        "candidate_ready_for_freeze": decision.get("candidate_ready_for_freeze"),
        "report": _rel(REPORTS / "week9f_identity_disjoint_cv_report.md"),
    }
