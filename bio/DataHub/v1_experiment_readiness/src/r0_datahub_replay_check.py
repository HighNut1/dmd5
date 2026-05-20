from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader, Dataset

from .load_datahub import CACHE_DIR, PROJECT_ROOT, RESULTS_DIR, read_csv_rows, to_int, write_json


CHECKPOINT = PROJECT_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining" / "checkpoints" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
FINAL_D4_CONFIG = PROJECT_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_config.json"
PROFILE_CACHE = PROJECT_ROOT / "CTM-chaotic" / "Deploy-Refine" / "cache" / "profile_cache.pkl"
REPLAY_CACHE = CACHE_DIR / "r0_datahub_replay"

ANCHORS = {
    "source_baseline_eer": 0.07289326765188835,
    "r0_replay_frozen_d4_eer": 0.0727224958949097,
    "full1024_eer": 0.07816091954022988,
    "allpairs_eer": 0.0927801724137931,
    "overlap_proxy": 0.056689453124999956,
}

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"


class TanhHashLayer(nn.Module):
    def __init__(self, in_features: int, hash_bit: int):
        super().__init__()
        self.fc = nn.Linear(in_features, hash_bit)

    def forward(self, x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        return torch.tanh(float(beta) * self.fc(x))


class FingerprintHashNet(nn.Module):
    def __init__(self, num_classes: int, hash_bit: int):
        super().__init__()
        resnet = models.resnet34(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.hash_layer = TanhHashLayer(resnet.fc.in_features, hash_bit)
        self.classifier = nn.Linear(hash_bit, num_classes)

    def forward(self, x: torch.Tensor, beta: float = 1.0):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        z_prebinary = self.hash_layer.fc(features)
        hash_code = torch.tanh(float(beta) * z_prebinary)
        logits = self.classifier(hash_code)
        return z_prebinary, hash_code, logits


class ManifestImageDataset(Dataset):
    def __init__(self, manifest_csv: Path):
        self.rows = [row for row in read_csv_rows(manifest_csv) if row.get("standard_image_path")]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        with Image.open(row["standard_image_path"]) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        return tensor, idx


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _infer_shape(sd: dict[str, torch.Tensor], key: str, fallback: int) -> int:
    value = sd.get(key)
    if value is None:
        return fallback
    return int(value.shape[0])


def _load_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    payload = _torch_load(checkpoint_path)
    sd = payload.get("model_state_dict", payload)
    hash_bit = _infer_shape(sd, "hash_layer.fc.weight", 1024)
    num_classes = _infer_shape(sd, "classifier.weight", 100)
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit)
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.to(device)
    return model, {
        "checkpoint_keys": list(payload.keys()) if isinstance(payload, dict) else [],
        "hash_bit": hash_bit,
        "num_classes": num_classes,
    }


def _format_finger(value: Any) -> str:
    parsed = to_int(value, -1)
    if parsed >= 0:
        return f"{parsed:03d}"
    text = str(value).strip()
    return text or "unknown"


def _variant(row: dict[str, str]) -> str:
    for field in ["original_image_path", "standard_image_path"]:
        name = Path(row.get(field, "")).name
        match = re.search(r"_(orig|aug\d+)_", name)
        if match:
            return match.group(1)
    return "orig"


def _extract_embeddings(
    manifest_csv: Path,
    output_npz: Path,
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    dataset = ManifestImageDataset(manifest_csv)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    embeddings = np.zeros((len(dataset), int(model.hash_layer.fc.out_features)), dtype=np.float32)
    with torch.inference_mode():
        for images, indices in loader:
            images = images.to(device, non_blocking=True)
            z_prebinary, _hash_code, _logits = model(images, beta=1.0)
            z_np = z_prebinary.detach().cpu().numpy().astype(np.float32, copy=False)
            embeddings[np.asarray(indices, dtype=np.int64)] = z_np

    rows = dataset.rows
    user_ids = np.asarray([_format_finger(row.get("local_finger_id") or row.get("subject_id")) for row in rows], dtype="<U32")
    impression_ids = np.asarray([max(1, to_int(row.get("impression_id"), 1)) for row in rows], dtype=np.int64)
    unique_users = {user: idx for idx, user in enumerate(sorted(set(user_ids.tolist())))}
    labels = np.asarray([unique_users[str(user)] for user in user_ids], dtype=np.int64)
    norm = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        embeddings=embeddings,
        norm_embeddings=norm.astype(np.float32, copy=False),
        labels=labels,
        user_ids=user_ids,
        impression_ids=impression_ids,
        variants=np.asarray([_variant(row) for row in rows], dtype="<U32"),
        image_paths=np.asarray([row.get("standard_image_path", "") for row in rows], dtype="<U512"),
        original_image_paths=np.asarray([row.get("original_image_path", "") for row in rows], dtype="<U512"),
    )
    return {
        "manifest": str(manifest_csv),
        "output_npz": str(output_npz),
        "image_count": len(dataset),
        "unique_users": len(unique_users),
        "embedding_dim": int(embeddings.shape[1]),
        "embedding_mean": float(np.mean(embeddings)),
        "embedding_std": float(np.std(embeddings)),
    }


def _load_npz(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _roc_metrics(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, Any]:
    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)
    if genuine.size == 0 or impostor.size == 0:
        return {"EER": None, "AUC": None, "threshold": None}
    y_true = np.concatenate([np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)])
    y_score = -np.concatenate([genuine, impostor]).astype(np.float32)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"EER": float(fpr[idx]), "AUC": float(auc(fpr, tpr)), "threshold": float(-thresholds[idx])}


def _summarize(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"mean": None, "p5": None, "p10": None, "p90": None, "p95": None, "num": 0}
    return {
        "mean": float(np.mean(values)),
        "p5": float(np.percentile(values, 5)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "num": int(values.size),
    }


def _group_by_user(user_ids: np.ndarray, impression_ids: np.ndarray) -> dict[str, list[int]]:
    by_user: dict[str, list[int]] = defaultdict(list)
    for idx, user in enumerate(user_ids):
        by_user[str(user)].append(idx)
    return {user: sorted(indices, key=lambda i: (int(impression_ids[i]), i)) for user, indices in sorted(by_user.items())}


def _protocol_distances(bits: np.ndarray, user_ids: np.ndarray, impression_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    by_user = _group_by_user(user_ids, impression_ids)
    genuine: list[float] = []
    impostor: list[float] = []
    for target_user, indices in by_user.items():
        if len(indices) < 2:
            continue
        enroll = indices[0]
        for probe in indices[1:]:
            genuine.append(float(np.mean(bits[enroll] != bits[probe])))
        for attacker_user, attacker_indices in by_user.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_indices[1:]:
                impostor.append(float(np.mean(bits[enroll] != bits[probe])))
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def _allpair_distances(bits: np.ndarray, user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    genuine: list[float] = []
    impostor: list[float] = []
    for i in range(bits.shape[0]):
        for j in range(i + 1, bits.shape[0]):
            dist = float(np.mean(bits[i] != bits[j]))
            if str(user_ids[i]) == str(user_ids[j]):
                genuine.append(dist)
            else:
                impostor.append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def _write_single_row_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "null"
    return value


def _evaluate_full1024(embeddings_npz: Path, output_csv: Path) -> dict[str, Any]:
    data = _load_npz(embeddings_npz)
    embeddings = data["embeddings"].astype(np.float32, copy=False)
    user_ids = data["user_ids"].astype(str)
    impression_ids = data["impression_ids"].astype(np.int64)
    bits = embeddings >= 0.0
    genuine, impostor = _protocol_distances(bits, user_ids, impression_ids)
    all_genuine, all_impostor = _allpair_distances(bits, user_ids)
    roc = _roc_metrics(genuine, impostor)
    all_roc = _roc_metrics(all_genuine, all_impostor)
    gen_summary = _summarize(genuine)
    imp_summary = _summarize(impostor)
    all_gen_summary = _summarize(all_genuine)
    all_imp_summary = _summarize(all_impostor)
    overlap_proxy = None
    if all_gen_summary["p95"] is not None and all_imp_summary["p5"] is not None:
        overlap_proxy = float(all_gen_summary["p95"] - all_imp_summary["p5"])
    row = {
        "source": str(embeddings_npz),
        "checkpoint": str(CHECKPOINT),
        "genuine_mean": gen_summary["mean"],
        "impostor_mean": imp_summary["mean"],
        "gap": None if gen_summary["mean"] is None or imp_summary["mean"] is None else float(imp_summary["mean"] - gen_summary["mean"]),
        "EER": roc["EER"],
        "AUC": roc["AUC"],
        "threshold": roc["threshold"],
        "genuine_p90": gen_summary["p90"],
        "genuine_p95": gen_summary["p95"],
        "impostor_p5": imp_summary["p5"],
        "impostor_p10": imp_summary["p10"],
        "num_genuine": gen_summary["num"],
        "num_impostor": imp_summary["num"],
        "allpairs_eer": all_roc["EER"],
        "allpairs_auc": all_roc["AUC"],
        "allpairs_genuine_p95": all_gen_summary["p95"],
        "allpairs_impostor_p5": all_imp_summary["p5"],
        "overlap_proxy": overlap_proxy,
    }
    _write_single_row_csv(output_csv, row)
    return row


def _stable_hash_to_float_seed(*items: Any) -> float:
    payload = "||".join(json.dumps(item, sort_keys=True, separators=(",", ":"), default=str) for item in items)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return float(np.clip((value + 0.5) / float(1 << 128), 1e-6, 1.0 - 1e-6))


def _chebyshev_sequence(seed: float, length: int, order: int, burn_in: int) -> np.ndarray:
    x = 2.0 * float(np.clip(seed, 1e-6, 1.0 - 1e-6)) - 1.0
    x = float(np.clip(x, -1.0 + 1e-6, 1.0 - 1e-6))
    out = np.empty(int(length), dtype=np.float64)
    for step in range(int(burn_in) + int(length)):
        x = float(np.cos(int(order) * np.arccos(np.clip(x, -1.0, 1.0))))
        x = float(np.clip(x, -1.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = 0.5 * (x + 1.0)
    return out.astype(np.float32, copy=False)


def _chaos_sequence(user_id: str, ctm_seed: str, dim: int, order: int, burn_in: int) -> np.ndarray:
    params = {"order": int(order), "burn_in": int(burn_in)}
    seed = _stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", params)
    return _chebyshev_sequence(seed, int(dim), order=order, burn_in=burn_in)


def _rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[order] = np.arange(arr.size, dtype=np.float64)
    return ranks / float(arr.size - 1)


def _normalize_score(values: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-6:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


def _average_rank_desc(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and abs(float(sorted_arr[end]) - float(sorted_arr[start])) <= 1e-12:
            end += 1
        ranks[order[start:end]] = 0.5 * float(start + end - 1)
        start = end
    return ranks


def _rank_desc_current(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def _select_confidence_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    g_count: int,
    reliability: np.ndarray,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    rel = _normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = _chaos_sequence(user_id, ctm_seed, int(dim), order=order, burn_in=burn_in)
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)
    rank_reliability = _average_rank_desc(rel)
    rank_chaos = _rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(g_count)].astype(np.int64, copy=False)


def _ctm_master_key(seed_index: int, seed_prefix: str) -> str:
    return f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"


def _build_reliability_from_profile(profile_cache: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with profile_cache.open("rb") as handle:
        payload = pickle.load(handle)
    rows = list(payload["profile_rows"])
    conf = np.asarray([float(row["train_confidence_mean"]) for row in rows], dtype=np.float64)
    stability = np.asarray([float(row["train_genuine_stability"]) for row in rows], dtype=np.float64)
    formula = 0.3 * _rank_percentile(conf) + 0.7 * _rank_percentile(stability)
    selector_reliability = _rank_percentile(formula).astype(np.float32)
    return selector_reliability, {"source": str(profile_cache), "num_profile_rows": int(len(rows))}


def _selected_weighted_distance(
    bits: np.ndarray,
    confidence: np.ndarray,
    i: int,
    j: int,
    indices: np.ndarray,
) -> float:
    ci = confidence[i, indices].astype(np.float32, copy=False)
    cj = confidence[j, indices].astype(np.float32, copy=False)
    ci = ci / float(np.mean(ci) + 1e-6)
    cj = cj / float(np.mean(cj) + 1e-6)
    weights = np.minimum(ci, cj)
    mismatch = (bits[i, indices] != bits[j, indices]).astype(np.float32, copy=False)
    return float(np.sum(mismatch * weights) / float(np.sum(weights) + 1e-6))


def _eval_one_seed(
    embeddings: np.ndarray,
    user_ids: np.ndarray,
    impression_ids: np.ndarray,
    reliability: np.ndarray,
    seed_index: int,
    seed_prefix: str,
    g_count: int,
    eta: float,
    order: int,
    burn_in: int,
) -> dict[str, Any]:
    bits = embeddings >= 0.0
    confidence = np.abs(embeddings).astype(np.float32, copy=False) ** 2.0
    by_user = {user: indices for user, indices in _group_by_user(user_ids, impression_ids).items() if len(indices) >= 2}
    positive: list[float] = []
    negative: list[float] = []
    ctm_seed = f"{_ctm_master_key(seed_index, seed_prefix)}::{VERSION_ID}"
    for target_user, indices_for_user in by_user.items():
        selected = _select_confidence_chaos_bits(
            target_user,
            ctm_seed,
            int(embeddings.shape[1]),
            int(g_count),
            reliability,
            eta=float(eta),
            order=int(order),
            burn_in=int(burn_in),
        )
        enroll = indices_for_user[0]
        for probe in indices_for_user[1:]:
            positive.append(_selected_weighted_distance(bits, confidence, enroll, probe, selected))
        for attacker_user, attacker_indices in by_user.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_indices[1:]:
                negative.append(_selected_weighted_distance(bits, confidence, enroll, probe, selected))
    pos = np.asarray(positive, dtype=np.float32)
    neg = np.asarray(negative, dtype=np.float32)
    metrics = _roc_metrics(pos, neg)
    return {
        "seed_index": int(seed_index),
        "EER": metrics["EER"],
        "AUC": metrics["AUC"],
        "threshold": metrics["threshold"],
        "genuine_mean": float(np.mean(pos)) if pos.size else None,
        "impostor_mean": float(np.mean(neg)) if neg.size else None,
    }


def _evaluate_frozen_d4(embeddings_npz: Path, output_csv: Path) -> dict[str, Any]:
    if FINAL_D4_CONFIG.exists():
        config = json.loads(FINAL_D4_CONFIG.read_text(encoding="utf-8"))
    else:
        config = {"final_d4": {}}
    final_cfg = config.get("final_d4", {})
    g_count = int(final_cfg.get("G", 768))
    eta = float(final_cfg.get("eta", 0.04))
    order = int(final_cfg.get("order", 6))
    burn_in = int(final_cfg.get("burn_in", 100))
    seed_prefix = str(final_cfg.get("seed_prefix", "stability"))
    num_seeds = int(final_cfg.get("r0_replay_num_seeds", 100))
    profile_cache = PROFILE_CACHE
    reliability, reliability_info = _build_reliability_from_profile(profile_cache)
    data = _load_npz(embeddings_npz)
    embeddings = data["embeddings"].astype(np.float32, copy=False)
    user_ids = data["user_ids"].astype(str)
    impression_ids = data["impression_ids"].astype(np.int64)
    seed_rows = [
        _eval_one_seed(embeddings, user_ids, impression_ids, reliability, seed, seed_prefix, g_count, eta, order, burn_in)
        for seed in range(num_seeds)
    ]
    eers = np.asarray([row["EER"] for row in seed_rows if row["EER"] is not None], dtype=np.float64)
    aucs = np.asarray([row["AUC"] for row in seed_rows if row["AUC"] is not None], dtype=np.float64)
    thresholds = np.asarray([row["threshold"] for row in seed_rows if row["threshold"] is not None], dtype=np.float64)
    genuine_means = np.asarray([row["genuine_mean"] for row in seed_rows if row["genuine_mean"] is not None], dtype=np.float64)
    impostor_means = np.asarray([row["impostor_mean"] for row in seed_rows if row["impostor_mean"] is not None], dtype=np.float64)
    row = {
        "source": str(embeddings_npz),
        "checkpoint": str(CHECKPOINT),
        "selected_mask_source": reliability_info["source"],
        "stolen_key_eer": float(np.mean(eers)) if eers.size else None,
        "threshold": float(np.mean(thresholds)) if thresholds.size else None,
        "AUC": float(np.mean(aucs)) if aucs.size else None,
        "genuine_mean": float(np.mean(genuine_means)) if genuine_means.size else None,
        "impostor_mean": float(np.mean(impostor_means)) if impostor_means.size else None,
        "gap": None if not genuine_means.size or not impostor_means.size else float(np.mean(impostor_means) - np.mean(genuine_means)),
        "num_replay_seeds": num_seeds,
        "seed_prefix": seed_prefix,
        "G": g_count,
        "eta": eta,
        "order": order,
        "burn_in": burn_in,
        "source_baseline_eer": ANCHORS["source_baseline_eer"],
    }
    _write_single_row_csv(output_csv, row)
    return row


def _within(value: float | None, target: float, tolerance: float) -> bool:
    return value is not None and abs(float(value) - float(target)) <= float(tolerance)


def run_r0_datahub_replay(manifests: dict[str, Path]) -> dict[str, Any]:
    REPLAY_CACHE.mkdir(parents=True, exist_ok=True)
    train_npz = REPLAY_CACHE / "train_embeddings.npz"
    test_npz = REPLAY_CACHE / "test_embeddings.npz"
    full_csv = RESULTS_DIR / "r0_datahub_replay_full1024.csv"
    d4_csv = RESULTS_DIR / "r0_datahub_replay_frozen_d4.csv"
    eval_json = RESULTS_DIR / "r0_datahub_replay_eval.json"

    try:
        if not CHECKPOINT.exists():
            raise FileNotFoundError(str(CHECKPOINT))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, model_info = _load_model(CHECKPOINT, device)
        train_info = _extract_embeddings(manifests["fvc2004_current_finetune_train"], train_npz, model, device)
        test_info = _extract_embeddings(manifests["fvc2004_current_final_test"], test_npz, model, device)
        full_row = _evaluate_full1024(test_npz, full_csv)
        d4_row = _evaluate_frozen_d4(test_npz, d4_csv)

        frozen_eer = d4_row.get("stolen_key_eer")
        full_eer = full_row.get("EER")
        allpairs_eer = full_row.get("allpairs_eer")
        overlap_proxy = full_row.get("overlap_proxy")
        frozen_pass = _within(frozen_eer, ANCHORS["r0_replay_frozen_d4_eer"], 0.002)
        full_pass = _within(full_eer, ANCHORS["full1024_eer"], 0.01)
        allpairs_pass = _within(allpairs_eer, ANCHORS["allpairs_eer"], 0.02)
        overlap_pass = _within(overlap_proxy, ANCHORS["overlap_proxy"], 0.03)
        replay_pass = bool(frozen_pass and full_pass and allpairs_pass and overlap_pass)
        payload = {
            "r0_datahub_replay_attempted": True,
            "r0_datahub_replay_passed": replay_pass,
            "ofg_training_blocked": not replay_pass,
            "block_reason": None if replay_pass else "DataHub standard image pipeline changes baseline too much.",
            "device": str(device),
            "checkpoint": str(CHECKPOINT),
            "model_info": model_info,
            "train_embeddings_npz": str(train_npz),
            "test_embeddings_npz": str(test_npz),
            "train_embedding_info": train_info,
            "test_embedding_info": test_info,
            "datahub_r0_frozen_d4_eer": frozen_eer,
            "datahub_r0_full1024_eer": full_eer,
            "datahub_r0_allpairs_eer": allpairs_eer,
            "datahub_r0_overlap_proxy": overlap_proxy,
            "anchor_metrics": ANCHORS,
            "metric_pass": {
                "frozen_d4_eer_within_0_002": frozen_pass,
                "full1024_eer_within_0_01": full_pass,
                "allpairs_eer_within_0_02": allpairs_pass,
                "overlap_proxy_within_0_03": overlap_pass,
            },
            "metric_deltas": {
                "frozen_d4_eer_delta": None if frozen_eer is None else float(frozen_eer - ANCHORS["r0_replay_frozen_d4_eer"]),
                "full1024_eer_delta": None if full_eer is None else float(full_eer - ANCHORS["full1024_eer"]),
                "allpairs_eer_delta": None if allpairs_eer is None else float(allpairs_eer - ANCHORS["allpairs_eer"]),
                "overlap_proxy_delta": None if overlap_proxy is None else float(overlap_proxy - ANCHORS["overlap_proxy"]),
            },
        }
    except Exception as exc:
        empty = {"source": str(test_npz), "checkpoint": str(CHECKPOINT), "EER": None, "error": repr(exc)}
        _write_single_row_csv(full_csv, empty)
        _write_single_row_csv(d4_csv, {"source": str(test_npz), "checkpoint": str(CHECKPOINT), "stolen_key_eer": None, "error": repr(exc)})
        payload = {
            "r0_datahub_replay_attempted": True,
            "r0_datahub_replay_passed": False,
            "ofg_training_blocked": True,
            "block_reason": f"R0 replay failed: {repr(exc)}",
            "checkpoint": str(CHECKPOINT),
            "train_embeddings_npz": str(train_npz),
            "test_embeddings_npz": str(test_npz),
            "datahub_r0_frozen_d4_eer": None,
            "datahub_r0_full1024_eer": None,
            "datahub_r0_allpairs_eer": None,
            "datahub_r0_overlap_proxy": None,
            "anchor_metrics": ANCHORS,
        }
    write_json(eval_json, payload)
    return payload

