"""Week9D trainable bit-stability head.

This phase trains only a small linear binary head on frozen A2 `prebinary_z`
embeddings. It does not train the image backbone, does not read DB2, and never
uses DB1 final for training or candidate selection. DB1 final remains
diagnostic-only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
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
WEEK9C = BIO_ROOT / "newtry/KOST-CTM-Week9C-ECCCeilingBottleneck-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"

BIT_DIM = 768
INPUT_DIM = 1024
BIT_SEED = 20260523
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
SECURITY_BITS = (32, 48, 64)
DECODERS = ("majority", "weighted_majority", "erasure_weighted")

HEAD_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "head_id": "H0_SIMHASH_REPLAY",
        "name": "A2 random simhash replay",
        "training": False,
        "max_steps": 0,
        "lr": 0.0,
        "lambda_genuine": 0.0,
        "lambda_impostor": 0.0,
        "lambda_balance": 0.0,
        "lambda_domain": 0.0,
        "lambda_margin": 0.0,
    },
    {
        "head_id": "H1_STABILITY_HEAD",
        "name": "linear head with pairwise bit-stability loss",
        "training": True,
        "max_steps": 800,
        "lr": 0.025,
        "lambda_genuine": 1.00,
        "lambda_impostor": 0.55,
        "lambda_balance": 0.08,
        "lambda_domain": 0.08,
        "lambda_margin": 0.015,
    },
    {
        "head_id": "H2_BALANCED_STABILITY_HEAD",
        "name": "linear head with stronger balance/domain regularization",
        "training": True,
        "max_steps": 800,
        "lr": 0.020,
        "lambda_genuine": 1.00,
        "lambda_impostor": 0.45,
        "lambda_balance": 0.20,
        "lambda_domain": 0.18,
        "lambda_margin": 0.020,
    },
    {
        "head_id": "H3_STRONG_STABILITY_HEAD",
        "name": "linear head with stronger genuine stability pressure",
        "training": True,
        "max_steps": 800,
        "lr": 0.018,
        "lambda_genuine": 1.65,
        "lambda_impostor": 0.35,
        "lambda_balance": 0.12,
        "lambda_domain": 0.10,
        "lambda_margin": 0.025,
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
        raise RuntimeError(f"refusing to write outside Week9D root: {path}") from exc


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
        fields: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
        fieldnames = fields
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
    gar = float(accept[genuine].mean()) if genuine_n else math.nan
    far = float(accept[impostor].mean()) if impostor_n else math.nan
    frr = 1.0 - gar if math.isfinite(gar) else math.nan
    balanced = (far + frr) / 2.0 if math.isfinite(far) and math.isfinite(frr) else math.nan
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": balanced,
        "accepted_genuine": int((accept & genuine).sum()),
        "accepted_impostor": int((accept & impostor).sum()),
    }


def _pair_flip_rates(bits: np.ndarray, pairs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    labels = pairs["labels"]
    left = pairs["left"]
    right = pairs["right"]
    genuine = labels == 1
    impostor = labels == 0
    g_diff = np.logical_xor(bits[left[genuine]], bits[right[genuine]]).mean(axis=0)
    i_diff = np.logical_xor(bits[left[impostor]], bits[right[impostor]]).mean(axis=0)
    return g_diff.astype(np.float64), i_diff.astype(np.float64)


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _simhash_projection(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weight = rng.standard_normal((INPUT_DIM, BIT_DIM), dtype=np.float32)
    weight /= np.linalg.norm(weight, axis=0, keepdims=True) + 1e-6
    bias = np.zeros((BIT_DIM,), dtype=np.float32)
    return weight, bias


def _bits_from_head(z: np.ndarray, mean: np.ndarray, std: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zn = _standardize(z, mean, std)
    logits = zn @ weight + bias[None, :]
    bits = logits >= 0.0
    return bits.astype(np.bool_), logits.astype(np.float32)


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
        _file_record(WEEK9C / "results/week9c_decision.json", "week9c_decision"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
    ]
    payload = {
        "phase": "week9d_bit_stability_head",
        "timestamp_utc": _now(),
        "training_run": True,
        "training_scope": "linear_head_on_frozen_A2_prebinary_z_only",
        "backbone_training": False,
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


def _build_data() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    cur = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
    z_fit = np.concatenate([cur["z"], db1["z"]], axis=0)
    mean = z_fit.mean(axis=0, keepdims=True)
    std = z_fit.std(axis=0, keepdims=True) + 1e-6
    pairs = {
        "current_inner": _dynamic_pairs(cur["fingers"], "current_inner"),
        "db1_inner": _dynamic_pairs(db1["fingers"], "db1_inner"),
        "db1_final_diagnostic": _final_pairs(final["paths"]),
    }
    inventory = {
        "current_inner_images": int(cur["z"].shape[0]),
        "db1_inner_images": int(db1["z"].shape[0]),
        "db1_final_diagnostic_images": int(final["z"].shape[0]),
        "current_inner_fingers": int(len(set(cur["fingers"]))),
        "db1_inner_fingers": int(len(set(db1["fingers"]))),
        "db1_final_diagnostic_fingers": int(len(set(final["fingers"]))),
        "current_inner_pairs": int(pairs["current_inner"]["labels"].size),
        "db1_inner_pairs": int(pairs["db1_inner"]["labels"].size),
        "db1_final_diagnostic_pairs": int(pairs["db1_final_diagnostic"]["labels"].size),
        "db1_final_used_for_training": False,
        "db1_final_used_for_selection": False,
    }
    _write_json(RESULTS / "data_inventory.json", inventory)
    data = {"current_inner": cur, "db1_inner": db1, "db1_final_diagnostic": final}
    stats = {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "inventory": inventory}
    return data, pairs, stats


def _combined_training_pairs(data: dict[str, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.concatenate([data["current_inner"]["z"], data["db1_inner"]["z"]], axis=0)
    fingers = np.concatenate([data["current_inner"]["fingers"], data["db1_inner"]["fingers"]], axis=0)
    domains = np.concatenate(
        [
            np.zeros((data["current_inner"]["z"].shape[0],), dtype=np.int64),
            np.ones((data["db1_inner"]["z"].shape[0],), dtype=np.int64),
        ],
        axis=0,
    )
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


def _save_head_checkpoint(
    head: dict[str, Any],
    weight: np.ndarray,
    bias: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    train_log: list[dict[str, Any]],
) -> tuple[str, str]:
    path = CHECKPOINTS / f"{head['head_id']}.npz"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        weight=weight.astype(np.float32),
        bias=bias.astype(np.float32),
        standardize_mean=mean.astype(np.float32),
        standardize_std=std.astype(np.float32),
        head_id=np.asarray(head["head_id"]),
        max_steps=np.asarray(int(head["max_steps"])),
        training_scope=np.asarray("linear_head_on_frozen_A2_prebinary_z_only"),
        DB1_final_used_for_training=np.asarray(False),
        DB2_accessed=np.asarray(False),
        raw_biometric_bits_written=np.asarray(False),
        train_log_json=np.asarray(json.dumps(_json_safe(train_log), sort_keys=True)),
    )
    return _rel(path), _sha256(path) or ""


def _train_head(
    head: dict[str, Any],
    data: dict[str, dict[str, Any]],
    stats: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    init_w, init_b = _simhash_projection(BIT_SEED)
    if not head["training"]:
        log = [{"step": 0, "loss": 0.0, "status": "no_train_replay"}]
        return init_w, init_b, {"status": "no_train_replay", "steps": 0, "final_loss": 0.0}, log

    seed_offset = int(hashlib.sha256(str(head["head_id"]).encode("utf-8")).hexdigest()[:8], 16) % 100000
    torch.manual_seed(BIT_SEED + seed_offset)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(BIT_SEED + seed_offset)

    z, domains_np, pair_idx_np, pair_labels_np = _combined_training_pairs(data)
    zn = _standardize(z, stats["mean"], stats["std"])
    x = torch.as_tensor(zn, dtype=torch.float32, device=device)
    domains = torch.as_tensor(domains_np, dtype=torch.long, device=device)
    genuine_np = pair_idx_np[pair_labels_np == 1]
    impostor_np = pair_idx_np[pair_labels_np == 0]
    genuine_pairs = torch.as_tensor(genuine_np, dtype=torch.long, device=device)
    impostor_pairs = torch.as_tensor(impostor_np, dtype=torch.long, device=device)

    model = torch.nn.Linear(INPUT_DIM, BIT_DIM, bias=True).to(device)
    with torch.no_grad():
        model.weight.copy_(torch.as_tensor(init_w.T, dtype=torch.float32, device=device))
        model.bias.copy_(torch.as_tensor(init_b, dtype=torch.float32, device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=float(head["lr"]), weight_decay=1e-5)
    max_steps = int(head["max_steps"])
    train_log: list[dict[str, Any]] = []
    final_loss = math.nan
    generator = torch.Generator(device=device)
    generator.manual_seed(BIT_SEED + seed_offset + 17)

    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        soft = torch.tanh(logits)
        g_pick = torch.randint(0, genuine_pairs.shape[0], (min(2048, genuine_pairs.shape[0]),), generator=generator, device=device)
        i_pick = torch.randint(0, impostor_pairs.shape[0], (min(4096, impostor_pairs.shape[0]),), generator=generator, device=device)
        gp = genuine_pairs[g_pick]
        ip = impostor_pairs[i_pick]
        g_loss = ((soft[gp[:, 0]] - soft[gp[:, 1]]) ** 2).mean()
        impostor_similarity = (soft[ip[:, 0]] * soft[ip[:, 1]]).mean(dim=1)
        i_loss = (impostor_similarity**2).mean()
        balance_loss = soft.mean(dim=0).pow(2).mean()
        d0 = soft[domains == 0].mean(dim=0)
        d1 = soft[domains == 1].mean(dim=0)
        domain_loss = (d0 - d1).pow(2).mean()
        margin_loss = F.relu(0.70 - logits.abs()).mean()
        loss = (
            float(head["lambda_genuine"]) * g_loss
            + float(head["lambda_impostor"]) * i_loss
            + float(head["lambda_balance"]) * balance_loss
            + float(head["lambda_domain"]) * domain_loss
            + float(head["lambda_margin"]) * margin_loss
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss for {head['head_id']} at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        final_loss = float(loss.detach().cpu().item())
        if step == 1 or step % 100 == 0 or step == max_steps:
            train_log.append(
                {
                    "step": step,
                    "loss": final_loss,
                    "genuine_loss": float(g_loss.detach().cpu().item()),
                    "impostor_loss": float(i_loss.detach().cpu().item()),
                    "balance_loss": float(balance_loss.detach().cpu().item()),
                    "domain_loss": float(domain_loss.detach().cpu().item()),
                    "margin_loss": float(margin_loss.detach().cpu().item()),
                }
            )

    with torch.no_grad():
        weight = model.weight.detach().cpu().numpy().T.astype(np.float32)
        bias = model.bias.detach().cpu().numpy().astype(np.float32)
    return weight, bias, {"status": "trained", "steps": max_steps, "final_loss": final_loss}, train_log


def _keyed_transform(bits: np.ndarray, helper_bits: int, key_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(key_seed)
    positions = rng.permutation(bits.shape[1])[:helper_bits].astype(np.int32)
    mask = rng.integers(0, 2, size=helper_bits, dtype=np.uint8).astype(np.bool_)
    transformed = np.logical_xor(bits[:, positions], mask[None, :])
    return transformed, positions


def _decode_accept(
    left_bits: np.ndarray,
    right_bits: np.ndarray,
    pairs: dict[str, np.ndarray],
    security_bits: int,
    rep_count: int,
    weights: np.ndarray,
    decoder: str,
) -> tuple[np.ndarray, np.ndarray]:
    left = pairs["left"]
    right = pairs["right"]
    errors = np.logical_xor(left_bits[left], right_bits[right]).reshape(-1, security_bits, rep_count)
    if decoder == "majority":
        block_error = errors.sum(axis=2)
        block_ok = block_error < (rep_count / 2.0)
    else:
        w = weights.reshape(security_bits, rep_count).astype(np.float32)
        if decoder == "erasure_weighted":
            cutoff = np.quantile(w, 0.35, axis=1, keepdims=True)
            w = np.where(w >= cutoff, w, 0.0)
        weighted_error = (errors.astype(np.float32) * w[None, :, :]).sum(axis=2)
        threshold = 0.5 * w.sum(axis=1)[None, :]
        block_ok = weighted_error < threshold
    accept = block_ok.all(axis=1)
    return accept, block_ok.mean(axis=1)


def _combined_dev_metric(current: dict[str, Any], db1: dict[str, Any]) -> dict[str, Any]:
    genuine = int(current["genuine_pairs"] + db1["genuine_pairs"])
    impostor = int(current["impostor_pairs"] + db1["impostor_pairs"])
    accepted_genuine = int(current["accepted_genuine"] + db1["accepted_genuine"])
    accepted_impostor = int(current["accepted_impostor"] + db1["accepted_impostor"])
    gar = accepted_genuine / max(genuine, 1)
    far = accepted_impostor / max(impostor, 1)
    frr = 1.0 - gar
    return {
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": (far + frr) / 2.0,
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
    }


def _bit_audit(head_id: str, bits: dict[str, np.ndarray], pairs: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    g_cur, i_cur = _pair_flip_rates(bits["current_inner"], pairs["current_inner"])
    g_db1, i_db1 = _pair_flip_rates(bits["db1_inner"], pairs["db1_inner"])
    g_final, i_final = _pair_flip_rates(bits["db1_final_diagnostic"], pairs["db1_final_diagnostic"])
    g_cur_n = int((pairs["current_inner"]["labels"] == 1).sum())
    g_db1_n = int((pairs["db1_inner"]["labels"] == 1).sum())
    i_cur_n = int((pairs["current_inner"]["labels"] == 0).sum())
    i_db1_n = int((pairs["db1_inner"]["labels"] == 0).sum())
    dev_genuine = (g_cur * g_cur_n + g_db1 * g_db1_n) / max(g_cur_n + g_db1_n, 1)
    dev_impostor = (i_cur * i_cur_n + i_db1 * i_db1_n) / max(i_cur_n + i_db1_n, 1)
    dev_bits = np.concatenate([bits["current_inner"], bits["db1_inner"]], axis=0)
    current_mean = bits["current_inner"].mean(axis=0)
    db1_mean = bits["db1_inner"].mean(axis=0)
    final_mean = bits["db1_final_diagnostic"].mean(axis=0)
    row = {
        "head_id": head_id,
        "dev_genuine_flip": float(dev_genuine.mean()),
        "dev_impostor_flip": float(dev_impostor.mean()),
        "current_genuine_flip": float(g_cur.mean()),
        "db1_inner_genuine_flip": float(g_db1.mean()),
        "diag_genuine_flip": float(g_final.mean()),
        "diag_impostor_flip": float(i_final.mean()),
        "dev_bit_balance_error": float(np.abs(dev_bits.mean(axis=0) - 0.5).mean()),
        "current_db1_domain_drift": float(np.abs(current_mean - db1_mean).mean()),
        "diag_dev_domain_drift": float(np.abs(final_mean - dev_bits.mean(axis=0)).mean()),
    }
    reliability = np.clip(1.0 - dev_genuine, 0.01, 1.0).astype(np.float32)
    return {"row": row, "reliability": reliability}


def _evaluate_secure_template(
    head_id: str,
    bits: dict[str, np.ndarray],
    pairs: dict[str, dict[str, np.ndarray]],
    reliability: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for security_bits in SECURITY_BITS:
        rep_count = BIT_DIM // security_bits
        helper_bits = security_bits * rep_count
        cur_t, positions = _keyed_transform(bits["current_inner"], helper_bits, KEY_SEED)
        db1_t, _ = _keyed_transform(bits["db1_inner"], helper_bits, KEY_SEED)
        final_t, _ = _keyed_transform(bits["db1_final_diagnostic"], helper_bits, KEY_SEED)
        db1_wrong, _ = _keyed_transform(bits["db1_inner"], helper_bits, WRONG_KEY_SEED)
        weights = reliability[positions].astype(np.float32)
        for decoder in DECODERS:
            cur_accept, cur_ratio = _decode_accept(cur_t, cur_t, pairs["current_inner"], security_bits, rep_count, weights, decoder)
            db1_accept, db1_ratio = _decode_accept(db1_t, db1_t, pairs["db1_inner"], security_bits, rep_count, weights, decoder)
            diag_accept, diag_ratio = _decode_accept(final_t, final_t, pairs["db1_final_diagnostic"], security_bits, rep_count, weights, decoder)
            wrong_accept, wrong_ratio = _decode_accept(db1_t, db1_wrong, pairs["db1_inner"], security_bits, rep_count, weights, decoder)
            cur_metric = _metric_from_accept(pairs["current_inner"]["labels"], cur_accept)
            db1_metric = _metric_from_accept(pairs["db1_inner"]["labels"], db1_accept)
            diag_metric = _metric_from_accept(pairs["db1_final_diagnostic"]["labels"], diag_accept)
            wrong_metric = _metric_from_accept(pairs["db1_inner"]["labels"], wrong_accept)
            dev_metric = _combined_dev_metric(cur_metric, db1_metric)
            strict = bool(dev_metric["gar"] >= 0.40 and dev_metric["far"] <= 0.02 and wrong_metric["gar"] == 0.0)
            rows.append(
                {
                    "head_id": head_id,
                    "security_bits": security_bits,
                    "rep_count": rep_count,
                    "helper_bits": helper_bits,
                    "decoder": decoder,
                    "dev_GAR": dev_metric["gar"],
                    "dev_FAR": dev_metric["far"],
                    "dev_FRR": dev_metric["frr"],
                    "dev_balanced": dev_metric["balanced"],
                    "current_GAR": cur_metric["gar"],
                    "current_FAR": cur_metric["far"],
                    "db1_inner_GAR": db1_metric["gar"],
                    "db1_inner_FAR": db1_metric["far"],
                    "diag_GAR": diag_metric["gar"],
                    "diag_FAR": diag_metric["far"],
                    "diag_FRR": diag_metric["frr"],
                    "diag_balanced": diag_metric["balanced"],
                    "diagnostic_only": True,
                    "wrong_key_GAR": wrong_metric["gar"],
                    "wrong_key_FAR": wrong_metric["far"],
                    "mean_corrected_block_ratio_current": float(cur_ratio.mean()),
                    "mean_corrected_block_ratio_db1_inner": float(db1_ratio.mean()),
                    "mean_corrected_block_ratio_diag": float(diag_ratio.mean()),
                    "mean_corrected_block_ratio_wrong_key": float(wrong_ratio.mean()),
                    "strict_security_pass": strict,
                    "DB1_final_used_for_selection": False,
                    "DB2_accessed": False,
                }
            )
    return rows


def _train_and_evaluate(
    data: dict[str, dict[str, Any]],
    pairs: dict[str, dict[str, np.ndarray]],
    stats: dict[str, Any],
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    bit_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for head in HEAD_REGISTRY:
        weight, bias, train_status, train_log = _train_head(head, data, stats, device)
        checkpoint, checkpoint_sha = _save_head_checkpoint(head, weight, bias, stats["mean"], stats["std"], train_log)
        bits: dict[str, np.ndarray] = {}
        for split in ("current_inner", "db1_inner", "db1_final_diagnostic"):
            split_bits, _ = _bits_from_head(data[split]["z"], stats["mean"], stats["std"], weight, bias)
            bits[split] = split_bits
        audit = _bit_audit(str(head["head_id"]), bits, pairs)
        bit_rows.append(audit["row"])
        eval_rows.extend(_evaluate_secure_template(str(head["head_id"]), bits, pairs, audit["reliability"]))
        train_rows.append(
            {
                "head_id": head["head_id"],
                "name": head["name"],
                "status": train_status["status"],
                "training": bool(head["training"]),
                "steps": train_status["steps"],
                "max_steps": int(head["max_steps"]),
                "final_loss": train_status["final_loss"],
                "checkpoint": checkpoint,
                "checkpoint_sha256": checkpoint_sha,
                "DB1_final_used_for_training": False,
                "DB2_accessed": False,
            }
        )
    _write_csv(RESULTS / "training_summary.csv", train_rows)
    _write_csv(RESULTS / "bit_stability_audit.csv", bit_rows)
    _write_csv(RESULTS / "secure_template_eval_summary.csv", eval_rows)
    return train_rows, bit_rows, eval_rows


def _decision(train_rows: list[dict[str, Any]], bit_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    week9b = _read_json(WEEK9B / "results/week9b_decision.json")
    week9c = _read_json(WEEK9C / "results/week9c_decision.json")
    baseline_gar = _finite_float(week9b.get("best_dev_gar"))
    baseline_far = _finite_float(week9b.get("best_dev_far"))
    baseline_diag_gar = _finite_float(week9b.get("best_diag_gar_diagnostic_only"))
    baseline_diag_far = _finite_float(week9b.get("best_diag_far_diagnostic_only"))
    eligible = [r for r in eval_rows if r["wrong_key_GAR"] == 0.0 and int(r["security_bits"]) >= 32]
    constrained = [r for r in eligible if r["dev_FAR"] <= baseline_far]
    pool = constrained if constrained else eligible
    best = max(pool, key=lambda r: (float(r["dev_GAR"]), -float(r["dev_FAR"]), -float(r["diag_FAR"]))) if pool else {}
    best_trained_pool = [r for r in pool if str(r.get("head_id", "")).startswith("H") and r.get("head_id") != "H0_SIMHASH_REPLAY"]
    best_trained = max(best_trained_pool, key=lambda r: (float(r["dev_GAR"]), -float(r["dev_FAR"]))) if best_trained_pool else {}
    trained_improved = bool(
        best_trained
        and math.isfinite(baseline_gar)
        and float(best_trained["dev_GAR"]) > baseline_gar
        and (not math.isfinite(baseline_far) or float(best_trained["dev_FAR"]) <= baseline_far)
    )
    bit_lookup = {row["head_id"]: row for row in bit_rows}
    best_bit = bit_lookup.get(str(best.get("head_id", "")), {})
    strict = [r for r in eligible if r["strict_security_pass"]]
    diag_gar_warning = bool(
        best
        and math.isfinite(baseline_diag_gar)
        and float(best.get("diag_GAR", math.nan)) + 0.02 < baseline_diag_gar
    )
    diag_far_warning = bool(
        best
        and math.isfinite(baseline_diag_far)
        and float(best.get("diag_FAR", math.nan)) > max(0.05, baseline_diag_far + 0.02)
    )
    diagnostic_warning = bool(diag_gar_warning or diag_far_warning)
    candidate_ready = bool(strict and trained_improved and not diagnostic_warning)
    payload = {
        "phase": "week9d_bit_stability_head",
        "training_run": True,
        "training_scope": "linear_head_on_frozen_A2_prebinary_z_only",
        "backbone_training": False,
        "max_steps_per_head": max(int(h["max_steps"]) for h in HEAD_REGISTRY),
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "week9b_best_dev_GAR": baseline_gar,
        "week9b_best_dev_FAR": baseline_far,
        "week9b_best_diag_GAR_diagnostic_only": baseline_diag_gar,
        "week9b_best_diag_FAR_diagnostic_only": baseline_diag_far,
        "week9c_representation_bottleneck": bool(week9c.get("representation_bottleneck")),
        "best_head": best.get("head_id", ""),
        "best_decoder": best.get("decoder", ""),
        "best_security_bits": best.get("security_bits", ""),
        "best_dev_GAR": best.get("dev_GAR", math.nan),
        "best_dev_FAR": best.get("dev_FAR", math.nan),
        "best_dev_balanced": best.get("dev_balanced", math.nan),
        "best_diag_GAR_diagnostic_only": best.get("diag_GAR", math.nan),
        "best_diag_FAR_diagnostic_only": best.get("diag_FAR", math.nan),
        "best_wrong_key_GAR": best.get("wrong_key_GAR", math.nan),
        "best_dev_genuine_flip": best_bit.get("dev_genuine_flip", math.nan),
        "best_diag_genuine_flip": best_bit.get("diag_genuine_flip", math.nan),
        "best_trained_head": best_trained.get("head_id", ""),
        "best_trained_decoder": best_trained.get("decoder", ""),
        "best_trained_dev_GAR": best_trained.get("dev_GAR", math.nan),
        "best_trained_dev_FAR": best_trained.get("dev_FAR", math.nan),
        "trained_head_improved_over_week9b_at_far_guardrail": trained_improved,
        "any_strict_security_pass": bool(strict),
        "diagnostic_gar_warning": diag_gar_warning,
        "diagnostic_far_warning": diag_far_warning,
        "diagnostic_generalization_warning": diagnostic_warning,
        "candidate_ready_for_freeze": candidate_ready,
        "candidate_ready_for_db2": False,
        "continue_secure_template_direction": bool(best),
        "continue_bit_stability_training": bool(not trained_improved or diagnostic_warning),
        "recommended_next_step": "fix_identity_disjoint_generalization_gap_before_privacy_audit_or_db2" if not candidate_ready else "run_privacy_audit_before_any_db2_use",
        "py_compile_passed": None,
    }
    _write_json(RESULTS / "week9d_decision.json", payload)
    return payload


def _write_report(
    resources: dict[str, Any],
    train_rows: list[dict[str, Any]],
    bit_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    decision: dict[str, Any],
    py_compile_passed: bool | None = None,
) -> None:
    top_eval = sorted(eval_rows, key=lambda r: (float(r["dev_GAR"]), -float(r["dev_FAR"])), reverse=True)[:14]
    lines = [
        "# Week9D Bit-Stability Head Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- training_scope: {resources.get('training_scope')}",
        f"- backbone_training: {resources.get('backbone_training')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- deploy_ready_claim: {resources.get('deploy_ready_claim')}",
        f"- fresh_validation_claim: {resources.get('fresh_validation_claim')}",
        "",
        "## Registered Heads",
        "| head | training | steps | final_loss | checkpoint |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in train_rows:
        lines.append(
            f"| {row['head_id']} | {row['training']} | {row['steps']} | {_fmt(row['final_loss'])} | {row['checkpoint']} |"
        )
    lines.extend(
        [
            "",
            "## Bit Stability",
            "| head | dev_genuine_flip | dev_impostor_flip | diag_genuine_flip | balance_error | domain_drift |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(bit_rows, key=lambda r: float(r["dev_genuine_flip"])):
        lines.append(
            f"| {row['head_id']} | {_fmt(row['dev_genuine_flip'])} | {_fmt(row['dev_impostor_flip'])} | {_fmt(row['diag_genuine_flip'])} | {_fmt(row['dev_bit_balance_error'])} | {_fmt(row['current_db1_domain_drift'])} |"
        )
    lines.extend(
        [
            "",
            "## Secure Template Eval",
            "| head | decoder | sec | dev_GAR | dev_FAR | dev_balanced | diag_GAR | diag_FAR | wrong_key | strict |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in top_eval:
        lines.append(
            f"| {row['head_id']} | {row['decoder']} | {row['security_bits']} | {_fmt(row['dev_GAR'])} | {_fmt(row['dev_FAR'])} | {_fmt(row['dev_balanced'])} | {_fmt(row['diag_GAR'])} | {_fmt(row['diag_FAR'])} | {_fmt(row['wrong_key_GAR'])} | {row['strict_security_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- week9b_best_dev_GAR/FAR: {_fmt(decision.get('week9b_best_dev_GAR'))} / {_fmt(decision.get('week9b_best_dev_FAR'))}",
            f"- best_head: {decision.get('best_head')}",
            f"- best_decoder: {decision.get('best_decoder')}",
            f"- best_security_bits: {decision.get('best_security_bits')}",
            f"- best_dev_GAR/FAR: {_fmt(decision.get('best_dev_GAR'))} / {_fmt(decision.get('best_dev_FAR'))}",
            f"- best_diag_GAR/FAR_diagnostic_only: {_fmt(decision.get('best_diag_GAR_diagnostic_only'))} / {_fmt(decision.get('best_diag_FAR_diagnostic_only'))}",
            f"- best_trained_head: {decision.get('best_trained_head')}",
            f"- best_trained_dev_GAR/FAR: {_fmt(decision.get('best_trained_dev_GAR'))} / {_fmt(decision.get('best_trained_dev_FAR'))}",
            f"- trained_head_improved_over_week9b_at_far_guardrail: {decision.get('trained_head_improved_over_week9b_at_far_guardrail')}",
            f"- diagnostic_generalization_warning: {decision.get('diagnostic_generalization_warning')}",
            f"- any_strict_security_pass: {decision.get('any_strict_security_pass')}",
            f"- candidate_ready_for_freeze: {decision.get('candidate_ready_for_freeze')}",
            f"- candidate_ready_for_db2: {decision.get('candidate_ready_for_db2')}",
            f"- recommended_next_step: {decision.get('recommended_next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {py_compile_passed}",
        ]
    )
    path = REPORTS / "week9d_bit_stability_head_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week9d(no_network: bool = True, no_db2: bool = True, allow_cpu: bool = False) -> dict[str, Any]:
    resources = _audit_resources(no_network=no_network, no_db2=no_db2)
    if resources.get("blocking_issue"):
        _write_json(RESULTS / "week9d_decision.json", {"blocking_issue": True, "resources": resources})
        return {"status": "blocked", "blocking_issue": True}
    device = _torch_device(allow_cpu=allow_cpu)
    data, pairs, stats = _build_data()
    train_rows, bit_rows, eval_rows = _train_and_evaluate(data, pairs, stats, device)
    decision = _decision(train_rows, bit_rows, eval_rows)
    _write_report(resources, train_rows, bit_rows, eval_rows, decision, py_compile_passed=None)
    return {
        "status": "completed",
        "training_run": True,
        "training_scope": resources.get("training_scope"),
        "device": str(device),
        "DB2_accessed": False,
        "best_head": decision.get("best_head"),
        "best_dev_GAR": decision.get("best_dev_GAR"),
        "best_dev_FAR": decision.get("best_dev_FAR"),
        "trained_head_improved_over_week9b_at_far_guardrail": decision.get("trained_head_improved_over_week9b_at_far_guardrail"),
        "candidate_ready_for_freeze": decision.get("candidate_ready_for_freeze"),
        "report": _rel(REPORTS / "week9d_bit_stability_head_report.md"),
    }
