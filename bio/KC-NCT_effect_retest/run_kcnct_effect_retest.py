from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch
from sklearn.metrics import auc, roc_curve


ROOT = Path(__file__).resolve().parent
BIO_ROOT = ROOT.parent
REPO_ROOT = BIO_ROOT.parent
NCT_ALIGN_ROOT = BIO_ROOT / "KC-NCT-v5.3-improve" / "KC-NCT+CTMvsRaw+CTM" / "NCT-confidence-alignment"

if str(NCT_ALIGN_ROOT) not in sys.path:
    sys.path.insert(0, str(NCT_ALIGN_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from chaos_nn.key_encoder import HashKeyGenerator
from config import EvalConfig
from data.protocol import (
    compare_distance_sets,
    evaluate_cross_version_linkability,
    evaluate_same_version_matching,
    evaluate_stolen_key_attack,
    evaluate_unknown_key_attack,
    group_records_by_user,
    load_embedding_records,
)
from eval.common import _record_embedding, build_model_from_checkpoint
from eval.ctm_hybrid import confidence_hamming_distance, generate_ctm_key_indices, hamming_distance


CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
REPORT_DIR = ROOT / "reports"
SUMMARY_CSV = RESULT_DIR / "kcnct_effect_retest_summary.csv"
SUMMARY_JSON = RESULT_DIR / "kcnct_effect_retest_summary.json"

RAW_EMBEDDING = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)
RAW_ALIGNMENT_JSON = (
    BIO_ROOT
    / "KC-NCT-v5.3-improve"
    / "RawCTM_protocol_alignment"
    / "results"
    / "raw_ctm_protocol_alignment_summary.json"
)

KCNCT_V53_CHECKPOINTS = {
    42: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v52_best_s42_e10_n1024_stage1_best.pth",
    43: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s43_e10_n1024_stage1_best.pth",
    44: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s44_e10_n1024_stage1_best.pth",
}
ORIGINAL_KCNCT = BIO_ROOT / "chaotic_system_cui_3_v1" / "checkpoints" / "kc_nct_ctm1024_binstrong_stage1_best.pth"

KNOWN_RAW = {
    "full1024_eer": 0.076355,
    "ctm_unweighted_eer": 0.080000,
    "ctm_weighted_eer": 0.078670,
    "stolen_key_eer": 0.078670,
    "unknown_key_eer": 0.000131,
}
KNOWN_KCNCT_STOLEN = {42: 0.151461, 43: 0.159540, 44: 0.146617}
KNOWN_KCNCT_MEAN = {
    "full1024_eer": 0.155720,
    "stolen_key_eer": 0.152540,
    "unknown_key_eer": 0.0,
    "revocation_unlinkability": 0.46279,
}

EPS = 1e-6


@dataclass(frozen=True)
class SourceSpec:
    source: str
    binary_source: str
    confidence_source: str
    uses_nct_key: bool
    uses_ctm_key: bool = True
    main_kcnct: bool = False
    notes: str = ""


class KCNCTRuntime:
    def __init__(
        self,
        checkpoint: Path,
        device: torch.device | None,
        records: list[Any],
        raw_paths: list[str],
        raw_user_ids: list[str],
        raw_impression_ids: list[int],
        cache_name: str,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.model, self.payload, self.device = build_model_from_checkpoint(self.checkpoint, device=device)
        self.embedding_cfg = self.payload.get("embedding_config", {})
        self.use_normalized_embedding = bool(self.embedding_cfg.get("use_normalized_embedding", True))
        self.key_dim = int(self.payload["model_config"]["key_dim"])
        self.records = records
        self.cache: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}
        self.sample_alignment = self._write_own_output_cache(cache_name, raw_paths, raw_user_ids, raw_impression_ids)

    def _forward(self, record, user_id: str, version_id: str, chaos_master_key: str) -> dict[str, np.ndarray]:
        key = (str(record.image_path), str(user_id), str(version_id), str(chaos_master_key))
        if key not in self.cache:
            keygen = HashKeyGenerator(key_dim=self.key_dim, master_key=chaos_master_key)
            z_np = _record_embedding(record, self.use_normalized_embedding)
            key_np = keygen.key(user_id, version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(self.device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(z, key_vec, return_trajectory=False)
            quant_logits = outputs["quant_logits"].squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
            protected = outputs["protected_embedding"].squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
            if "binary_template" in outputs:
                binary_template = outputs["binary_template"].squeeze(0).detach().cpu().numpy()
                binary_template = (binary_template >= 0.0).astype(np.uint8, copy=False)
            else:
                binary_template = (quant_logits >= 0.0).astype(np.uint8, copy=False)
            self.cache[key] = {
                "quant_logits": quant_logits,
                "protected_embedding": protected,
                "quant_binary": (quant_logits >= 0.0).astype(np.uint8, copy=False),
                "protected_binary": (protected >= 0.0).astype(np.uint8, copy=False),
                "binary_template": binary_template,
            }
        return self.cache[key]

    def _write_own_output_cache(
        self,
        cache_name: str,
        raw_paths: list[str],
        raw_user_ids: list[str],
        raw_impression_ids: list[int],
    ) -> dict[str, Any]:
        cache_path = CACHE_DIR / f"{cache_name}_own_outputs.npz"
        assert_inside_root(cache_path)
        paths: list[str] = []
        users: list[str] = []
        impressions: list[int] = []
        quant_logits: list[np.ndarray] = []
        protected: list[np.ndarray] = []
        binary: list[np.ndarray] = []
        for record in self.records:
            out = self._forward(record, record.user_id, DEFAULTS.version_id, DEFAULTS.master_key)
            paths.append(str(record.image_path))
            users.append(str(record.user_id))
            impressions.append(int(record.impression_id))
            quant_logits.append(out["quant_logits"])
            protected.append(out["protected_embedding"])
            binary.append(out["quant_binary"])
        np.savez_compressed(
            cache_path,
            paths=np.asarray(paths, dtype=np.str_),
            user_ids=np.asarray(users, dtype=np.str_),
            impression_ids=np.asarray(impressions, dtype=np.int32),
            quant_logits=np.stack(quant_logits, axis=0).astype(np.float32),
            protected_embedding=np.stack(protected, axis=0).astype(np.float32),
            quant_binary=np.stack(binary, axis=0).astype(np.uint8),
        )
        return {
            "cache_path": str(cache_path),
            "num_records_kcnct": int(len(paths)),
            "num_common_paths": int(len(set(paths) & set(raw_paths))),
            "path_order_identical": bool(paths == raw_paths),
            "label_order_identical": bool(users == raw_user_ids),
            "impression_order_identical": bool(impressions == raw_impression_ids),
            "status": "ok" if paths == raw_paths and users == raw_user_ids and impressions == raw_impression_ids else "mismatch",
        }


class SourceBuilder:
    def __init__(
        self,
        records: list[Any],
        raw_binary_map: dict[str, np.ndarray],
        raw_conf_map: dict[str, np.ndarray],
        source_spec: SourceSpec,
        runtime: KCNCTRuntime | None,
        ctm_master_key: str,
        G: int,
        confidence_power: float,
        distance_mode: str,
        chaos_master_key: str,
        selector_mode: str,
    ) -> None:
        self.records = records
        self.raw_binary_map = raw_binary_map
        self.raw_conf_map = raw_conf_map
        self.spec = source_spec
        self.runtime = runtime
        self.ctm_master_key = str(ctm_master_key)
        self.select_bits = int(G)
        self.confidence_power = float(confidence_power)
        self.distance_mode = str(distance_mode)
        self.chaos_master_key = str(chaos_master_key)
        self.sort_indices = True
        self.selector_mode = str(selector_mode)
        self.selector_scores = None
        self.selector_pool_factor = 2.0

    def _nct_out(self, record, user_id: str, version_id: str, chaos_master_key: str) -> dict[str, np.ndarray]:
        if self.runtime is None:
            raise RuntimeError(f"{self.spec.source} requires KC-NCT runtime")
        return self.runtime._forward(record, user_id, version_id, chaos_master_key)

    def _base_binary(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        path = str(record.image_path)
        if self.spec.binary_source == "raw_binary":
            return self.raw_binary_map[path]
        out = self._nct_out(record, user_id, version_id, chaos_master_key)
        if self.spec.binary_source == "nct_quant_binary":
            return out["quant_binary"]
        if self.spec.binary_source == "nct_binary_template":
            return out["binary_template"]
        if self.spec.binary_source == "nct_protected_sign":
            return out["protected_binary"]
        raise ValueError(f"unknown binary_source={self.spec.binary_source}")

    def _base_confidence(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        path = str(record.image_path)
        if self.spec.confidence_source == "unit":
            return np.ones_like(self._base_binary(record, user_id, version_id, chaos_master_key), dtype=np.float32)
        if self.spec.confidence_source == "raw_abs":
            return self.raw_conf_map[path]
        out = self._nct_out(record, user_id, version_id, chaos_master_key)
        if self.spec.confidence_source == "quant_abs":
            return sanitize_confidence(out["quant_logits"], norm="mean")
        if self.spec.confidence_source == "protected_abs":
            return sanitize_confidence(out["protected_embedding"], norm="mean")
        raise ValueError(f"unknown confidence_source={self.spec.confidence_source}")

    def __call__(self, record, user_id: str, version_id: str, master_key: str):
        del master_key
        binary = self._base_binary(record, user_id, version_id, self.chaos_master_key)
        indices = generate_ctm_key_indices(
            user_id=user_id,
            version_id=version_id,
            total_bits=int(binary.shape[0]),
            select_bits=int(self.select_bits),
            master_key=self.ctm_master_key,
            sort_indices=True,
            selector_mode=self.selector_mode,
            selector_scores=None,
            selector_pool_factor=2.0,
        )
        selected_bits = binary[indices]
        if self.distance_mode == "hamming":
            return selected_bits
        confidence = self._base_confidence(record, user_id, version_id, self.chaos_master_key)
        if int(confidence.shape[0]) != int(binary.shape[0]):
            raise ValueError(f"confidence length {confidence.shape[0]} != binary length {binary.shape[0]}")
        selected_conf = confidence[indices]
        if self.confidence_power != 1.0:
            selected_conf = np.power(np.clip(selected_conf, a_min=EPS, a_max=None), self.confidence_power)
        return {"bits": selected_bits, "confidence": selected_conf.astype(np.float32, copy=False)}

    def with_keys(self, chaos_master_key: str, ctm_master_key: str):
        return SourceBuilder(
            records=self.records,
            raw_binary_map=self.raw_binary_map,
            raw_conf_map=self.raw_conf_map,
            source_spec=self.spec,
            runtime=self.runtime,
            ctm_master_key=ctm_master_key,
            G=self.select_bits,
            confidence_power=self.confidence_power,
            distance_mode=self.distance_mode,
            chaos_master_key=chaos_master_key,
            selector_mode=self.selector_mode,
        )


DEFAULTS = EvalConfig()


def assert_inside_root(path: Path) -> None:
    path = Path(path).resolve()
    root = ROOT.resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"refusing to write outside {ROOT}: {path}")


def ensure_dirs() -> None:
    for path in (CACHE_DIR, RESULT_DIR, REPORT_DIR):
        assert_inside_root(path)
        path.mkdir(parents=True, exist_ok=True)


def save_json(obj: Any, path: Path) -> None:
    assert_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(obj), handle, indent=2, ensure_ascii=False)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    assert_inside_root(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_raw_embedding_path() -> Path:
    if RAW_EMBEDDING.exists():
        return RAW_EMBEDDING
    if RAW_ALIGNMENT_JSON.exists():
        with open(RAW_ALIGNMENT_JSON, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        candidate = data.get("config", {}).get("current_raw_embeddings") or data.get("detected_paths", {}).get("current_raw_embeddings")
        if candidate and Path(candidate).exists():
            return Path(candidate)
    raise FileNotFoundError(f"current raw embedding not found: {RAW_EMBEDDING}")


def sanitize_confidence(confidence: np.ndarray, norm: str = "mean") -> np.ndarray:
    confidence = np.abs(np.asarray(confidence, dtype=np.float32))
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, a_min=EPS, a_max=None)
    if norm == "mean":
        confidence = confidence / (np.mean(confidence) + EPS)
    elif norm not in {"none", "unit"}:
        raise ValueError(f"unknown confidence norm: {norm}")
    return np.clip(confidence, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def compute_roc_eer_threshold(positive_distances: np.ndarray, negative_distances: np.ndarray) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": float("nan"), "auc": float("nan"), "eer_threshold": float("nan")}
    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"eer": float(fpr[idx]), "auc": float(auc(fpr, tpr)), "eer_threshold": float(-thresholds[idx])}


def load_raw_records(path: Path) -> tuple[list[Any], dict[str, list[Any]], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    records = load_embedding_records(Path(path), max_records=0)
    records = sorted(records, key=lambda item: (str(item.user_id), int(item.impression_id), str(item.image_path)))
    grouped = group_records_by_user(records)
    raw_binary_map = {str(record.image_path): (np.asarray(record.embedding, dtype=np.float32) >= 0.0).astype(np.uint8) for record in records}
    raw_conf_map = {str(record.image_path): sanitize_confidence(np.asarray(record.embedding, dtype=np.float32), norm="mean") for record in records}
    meta = {
        "num_records_raw": int(len(records)),
        "num_users_raw": int(len(grouped)),
        "paths": [str(record.image_path) for record in records],
        "user_ids": [str(record.user_id) for record in records],
        "impression_ids": [int(record.impression_id) for record in records],
    }
    return records, grouped, raw_binary_map, raw_conf_map, meta


def summarize_per_bit_flip(mismatch_count: np.ndarray, pair_count: int) -> dict[str, float]:
    if int(pair_count) <= 0 or mismatch_count.size == 0:
        return {
            "per_bit_flip_mean": float("nan"),
            "per_bit_flip_std": float("nan"),
            "per_bit_flip_top10_percent_mean": float("nan"),
        }
    rates = (np.asarray(mismatch_count, dtype=np.float64) / float(pair_count)).astype(np.float32)
    top_count = max(1, int(np.ceil(0.10 * int(rates.size))))
    return {
        "per_bit_flip_mean": float(np.mean(rates)),
        "per_bit_flip_std": float(np.std(rates)),
        "per_bit_flip_top10_percent_mean": float(np.mean(np.sort(rates)[-top_count:])),
    }


def full1024_metrics(grouped: dict[str, list[Any]], bits_for) -> dict[str, float | int]:
    genuine: list[float] = []
    impostor: list[float] = []
    mismatch_count: np.ndarray | None = None
    pair_count = 0
    own_bits: list[np.ndarray] = []
    for target_user, items in grouped.items():
        enroll_bits = bits_for(items[0], target_user, DEFAULTS.version_id, DEFAULTS.master_key)
        own_bits.append(enroll_bits)
        if mismatch_count is None:
            mismatch_count = np.zeros(int(enroll_bits.shape[0]), dtype=np.float64)
        for probe in items[1:]:
            probe_bits = bits_for(probe, target_user, DEFAULTS.version_id, DEFAULTS.master_key)
            mismatch = enroll_bits != probe_bits
            genuine.append(float(np.mean(mismatch)))
            mismatch_count += mismatch.astype(np.float64)
            pair_count += 1
        for attacker_user, attacker_items in grouped.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_items[1:]:
                probe_bits = bits_for(probe, target_user, DEFAULTS.version_id, DEFAULTS.master_key)
                impostor.append(float(np.mean(enroll_bits != probe_bits)))
    genuine_np = np.asarray(genuine, dtype=np.float32)
    impostor_np = np.asarray(impostor, dtype=np.float32)
    roc = compute_roc_eer_threshold(genuine_np, impostor_np)
    all_record_bits = []
    for items in grouped.values():
        for record in items:
            all_record_bits.append(bits_for(record, record.user_id, DEFAULTS.version_id, DEFAULTS.master_key))
    bits = np.stack(all_record_bits, axis=0).astype(np.uint8)
    signed = bits.astype(np.float32) * 2.0 - 1.0
    per_bit_mean = np.mean(signed, axis=0)
    return {
        "full1024_genuine_mean": float(np.mean(genuine_np)),
        "full1024_impostor_mean": float(np.mean(impostor_np)),
        "full1024_gap": float(np.mean(impostor_np) - np.mean(genuine_np)),
        "full1024_eer": float(roc["eer"]),
        "genuine_p90": float(np.percentile(genuine_np, 90)),
        "genuine_p95": float(np.percentile(genuine_np, 95)),
        "genuine_max": float(np.max(genuine_np)),
        "impostor_p1": float(np.percentile(impostor_np, 1)),
        "impostor_p5": float(np.percentile(impostor_np, 5)),
        "impostor_p10": float(np.percentile(impostor_np, 10)),
        "eer_threshold": float(roc["eer_threshold"]),
        "bit_positive_ratio": float(np.mean(bits)),
        "per_bit_variance_mean": float(np.mean(np.var(signed, axis=0))),
        "bit_balance": float(np.mean(1.0 - np.abs(per_bit_mean))),
        **summarize_per_bit_flip(mismatch_count if mismatch_count is not None else np.asarray([]), pair_count),
        "num_genuine_pairs": int(genuine_np.size),
        "num_impostor_pairs": int(impostor_np.size),
    }


def confidence_stats(grouped: dict[str, list[Any]], builder: SourceBuilder, G: int) -> dict[str, float]:
    full_values: list[np.ndarray] = []
    selected_values: list[np.ndarray] = []
    for user_id, items in grouped.items():
        indices_cache: np.ndarray | None = None
        for record in items:
            conf = builder._base_confidence(record, user_id, DEFAULTS.version_id, builder.chaos_master_key)
            binary = builder._base_binary(record, user_id, DEFAULTS.version_id, builder.chaos_master_key)
            if indices_cache is None:
                indices_cache = generate_ctm_key_indices(
                    user_id=user_id,
                    version_id=DEFAULTS.version_id,
                    total_bits=int(binary.shape[0]),
                    select_bits=int(G),
                    master_key=builder.ctm_master_key,
                    sort_indices=True,
                    selector_mode=builder.selector_mode,
                )
            selected = conf[indices_cache]
            if builder.confidence_power != 1.0:
                selected = np.power(np.clip(selected, a_min=EPS, a_max=None), builder.confidence_power)
            full_values.append(conf.astype(np.float32, copy=False))
            selected_values.append(selected.astype(np.float32, copy=False))
    full = np.concatenate(full_values, axis=0)
    selected = np.concatenate(selected_values, axis=0)
    return {
        "confidence_mean": float(np.mean(full)),
        "confidence_std": float(np.std(full)),
        "confidence_min": float(np.min(full)),
        "confidence_max": float(np.max(full)),
        "selected_confidence_mean": float(np.mean(selected)),
        "selected_confidence_std": float(np.std(selected)),
    }


def evaluate_ctm(
    grouped: dict[str, list[Any]],
    source_spec: SourceSpec,
    runtime: KCNCTRuntime | None,
    raw_binary_map: dict[str, np.ndarray],
    raw_conf_map: dict[str, np.ndarray],
    G: int,
    confidence_power: float,
    num_ctm_seeds: int,
    seed_prefix: str,
    selector_mode: str,
) -> dict[str, float | int]:
    unweighted: list[dict[str, float]] = []
    weighted: list[dict[str, float]] = []
    selected_conf_stats: list[dict[str, float]] = []
    for seed_index in range(int(num_ctm_seeds)):
        ctm_key = f"{DEFAULTS.master_key}::ctm::{seed_prefix}_{seed_index:03d}"
        for mode, rows in (("hamming", unweighted), ("confidence_hamming", weighted)):
            builder = SourceBuilder(
                records=[record for items in grouped.values() for record in items],
                raw_binary_map=raw_binary_map,
                raw_conf_map=raw_conf_map,
                source_spec=source_spec,
                runtime=runtime,
                ctm_master_key=ctm_key,
                G=G,
                confidence_power=confidence_power,
                distance_mode=mode,
                chaos_master_key=DEFAULTS.master_key,
                selector_mode=selector_mode,
            )
            distance_fn = confidence_hamming_distance if mode == "confidence_hamming" else hamming_distance
            genuine, impostor = evaluate_same_version_matching(
                grouped=grouped,
                template_builder=builder,
                distance_fn=distance_fn,
                version_id=DEFAULTS.version_id,
                master_key=DEFAULTS.master_key,
            )
            unknown = evaluate_unknown_key_attack(
                grouped=grouped,
                template_builder=builder.with_keys(
                    chaos_master_key=f"{builder.chaos_master_key}::unknown",
                    ctm_master_key=f"{builder.ctm_master_key}::unknown",
                ),
                distance_fn=distance_fn,
                version_id=DEFAULTS.version_id,
                master_key=DEFAULTS.master_key,
            )
            stolen = evaluate_stolen_key_attack(
                grouped=grouped,
                template_builder=builder,
                distance_fn=distance_fn,
                version_id=DEFAULTS.version_id,
                master_key=DEFAULTS.master_key,
            )
            revocation = evaluate_cross_version_linkability(
                grouped=grouped,
                template_builder=builder,
                distance_fn=distance_fn,
                version_a=DEFAULTS.version_id,
                version_b=DEFAULTS.revocation_version_id,
                master_key=DEFAULTS.master_key,
            )
            same_metric = compare_distance_sets(genuine, impostor, negative_name="impostor")
            unknown_metric = compare_distance_sets(genuine, unknown, negative_name="attack")
            stolen_metric = compare_distance_sets(genuine, stolen, negative_name="attack")
            rows.append(
                {
                    "genuine_mean": float(same_metric["positive"]["mean"]),
                    "impostor_mean": float(same_metric["impostor"]["mean"]),
                    "gap": float(same_metric["margin"]),
                    "eer": float(same_metric["eer"]),
                    "unknown_key_eer": float(unknown_metric["eer"]),
                    "unknown_key_auc": float(unknown_metric["auc"]),
                    "stolen_key_eer": float(stolen_metric["eer"]),
                    "stolen_key_auc": float(stolen_metric["auc"]),
                    "revocation_unlinkability": float(revocation["unlinkability_score"]),
                }
            )
            if mode == "confidence_hamming":
                selected_conf_stats.append(confidence_stats(grouped, builder, G))

    def avg(rows: list[dict[str, float]], key: str) -> float:
        return float(mean([row[key] for row in rows]))

    def avg_conf(key: str) -> float:
        return float(mean([row[key] for row in selected_conf_stats]))

    return {
        "ctm_unweighted_genuine_mean": avg(unweighted, "genuine_mean"),
        "ctm_unweighted_impostor_mean": avg(unweighted, "impostor_mean"),
        "ctm_unweighted_gap": avg(unweighted, "gap"),
        "ctm_unweighted_eer": avg(unweighted, "eer"),
        "ctm_weighted_genuine_mean": avg(weighted, "genuine_mean"),
        "ctm_weighted_impostor_mean": avg(weighted, "impostor_mean"),
        "ctm_weighted_gap": avg(weighted, "gap"),
        "ctm_weighted_eer": avg(weighted, "eer"),
        "unknown_key_eer": avg(weighted, "unknown_key_eer"),
        "unknown_key_auc": avg(weighted, "unknown_key_auc"),
        "stolen_key_eer": avg(weighted, "stolen_key_eer"),
        "stolen_key_auc": avg(weighted, "stolen_key_auc"),
        "revocation_unlinkability": avg(weighted, "revocation_unlinkability"),
        "confidence_mean": avg_conf("confidence_mean"),
        "confidence_std": avg_conf("confidence_std"),
        "confidence_min": avg_conf("confidence_min"),
        "confidence_max": avg_conf("confidence_max"),
        "selected_confidence_mean": avg_conf("selected_confidence_mean"),
        "selected_confidence_std": avg_conf("selected_confidence_std"),
        "num_ctm_seeds": int(num_ctm_seeds),
    }


def source_bits_for(spec: SourceSpec, runtime: KCNCTRuntime | None, raw_binary_map: dict[str, np.ndarray]):
    def fn(record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        if spec.binary_source == "raw_binary":
            return raw_binary_map[str(record.image_path)]
        if runtime is None:
            raise RuntimeError(f"{spec.source} requires KC-NCT runtime")
        out = runtime._forward(record, user_id, version_id, chaos_master_key)
        if spec.binary_source == "nct_quant_binary":
            return out["quant_binary"]
        if spec.binary_source == "nct_binary_template":
            return out["binary_template"]
        if spec.binary_source == "nct_protected_sign":
            return out["protected_binary"]
        raise ValueError(f"unknown binary_source={spec.binary_source}")

    return fn


def make_row(
    spec: SourceSpec,
    seed: int,
    checkpoint_path: str,
    G: int,
    confidence_power: float,
    num_records: int,
    num_users: int,
    full: dict[str, float | int],
    ctm: dict[str, float | int],
) -> dict[str, Any]:
    return {
        "source": spec.source,
        "seed": int(seed),
        "checkpoint_path": checkpoint_path,
        "binary_source": spec.binary_source,
        "confidence_source": spec.confidence_source,
        "uses_nct_key": bool(spec.uses_nct_key),
        "uses_ctm_key": bool(spec.uses_ctm_key),
        "G": int(G),
        "confidence_power": float(confidence_power),
        "num_ctm_seeds": int(ctm["num_ctm_seeds"]),
        "num_records": int(num_records),
        "num_users": int(num_users),
        "num_genuine_pairs": int(full["num_genuine_pairs"]),
        "num_impostor_pairs": int(full["num_impostor_pairs"]),
        **{key: full[key] for key in (
            "full1024_genuine_mean",
            "full1024_impostor_mean",
            "full1024_gap",
            "full1024_eer",
            "genuine_p90",
            "genuine_p95",
            "genuine_max",
            "impostor_p1",
            "impostor_p5",
            "impostor_p10",
            "eer_threshold",
            "bit_positive_ratio",
            "per_bit_variance_mean",
            "bit_balance",
            "per_bit_flip_mean",
            "per_bit_flip_std",
            "per_bit_flip_top10_percent_mean",
        )},
        **{key: ctm[key] for key in (
            "ctm_unweighted_genuine_mean",
            "ctm_unweighted_impostor_mean",
            "ctm_unweighted_gap",
            "ctm_unweighted_eer",
            "ctm_weighted_genuine_mean",
            "ctm_weighted_impostor_mean",
            "ctm_weighted_gap",
            "ctm_weighted_eer",
            "unknown_key_eer",
            "unknown_key_auc",
            "stolen_key_eer",
            "stolen_key_auc",
            "revocation_unlinkability",
            "confidence_mean",
            "confidence_std",
            "confidence_min",
            "confidence_max",
            "selected_confidence_mean",
            "selected_confidence_std",
        )},
        "delta_full1024_eer_vs_raw": float("nan"),
        "delta_ctm_weighted_eer_vs_raw": float("nan"),
        "delta_stolen_eer_vs_raw": float("nan"),
        "delta_unknown_eer_vs_raw": float("nan"),
        "delta_revocation_vs_raw": float("nan"),
        "status": "ok",
        "notes": spec.notes,
    }


def aggregate(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, float]]:
    source_rows = [row for row in rows if row["source"] == source and row["status"] == "ok"]
    metrics = [
        "full1024_eer",
        "ctm_unweighted_eer",
        "ctm_weighted_eer",
        "unknown_key_eer",
        "stolen_key_eer",
        "revocation_unlinkability",
        "ctm_weighted_gap",
        "confidence_mean",
        "selected_confidence_mean",
    ]
    out: dict[str, dict[str, float]] = {}
    for metric in metrics:
        vals = [float(row[metric]) for row in source_rows if math.isfinite(float(row[metric]))]
        if vals:
            out[metric] = {
                "mean": float(mean(vals)),
                "std": float(pstdev(vals)) if len(vals) > 1 else 0.0,
                "min": float(min(vals)),
                "max": float(max(vals)),
            }
    return out


def fill_deltas(rows: list[dict[str, Any]], raw_by_seed: dict[int, dict[str, Any]]) -> None:
    for row in rows:
        if row["source"] == "raw_identity":
            row["delta_full1024_eer_vs_raw"] = 0.0
            row["delta_ctm_weighted_eer_vs_raw"] = 0.0
            row["delta_stolen_eer_vs_raw"] = 0.0
            row["delta_unknown_eer_vs_raw"] = 0.0
            row["delta_revocation_vs_raw"] = 0.0
            continue
        raw = raw_by_seed.get(int(row["seed"])) or next(iter(raw_by_seed.values()))
        row["delta_full1024_eer_vs_raw"] = float(row["full1024_eer"]) - float(raw["full1024_eer"])
        row["delta_ctm_weighted_eer_vs_raw"] = float(row["ctm_weighted_eer"]) - float(raw["ctm_weighted_eer"])
        row["delta_stolen_eer_vs_raw"] = float(row["stolen_key_eer"]) - float(raw["stolen_key_eer"])
        row["delta_unknown_eer_vs_raw"] = float(row["unknown_key_eer"]) - float(raw["unknown_key_eer"])
        row["delta_revocation_vs_raw"] = float(row["revocation_unlinkability"]) - float(raw["revocation_unlinkability"])


def check_close(actual: float, expected: float, tol: float) -> bool:
    return math.isfinite(actual) and abs(float(actual) - float(expected)) <= float(tol)


def build_comparison(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    comparison: dict[str, dict[str, float]] = {}
    raw_rows = [row for row in rows if row["source"] == "raw_identity"]
    raw_by_seed = {int(row["seed"]): row for row in raw_rows}
    fallback_raw = raw_rows[0] if raw_rows else None
    for source in sorted(set(row["source"] for row in rows)):
        if source == "raw_identity":
            continue
        source_rows = [row for row in rows if row["source"] == source and row["status"] == "ok"]
        if not source_rows or fallback_raw is None:
            continue
        paired = [(row, raw_by_seed.get(int(row["seed"]), fallback_raw)) for row in source_rows]
        comparison[source] = {
            "delta_full1024_eer_vs_raw": float(mean([float(row["delta_full1024_eer_vs_raw"]) for row in source_rows])),
            "delta_ctm_unweighted_eer_vs_raw": float(
                mean([
                    float(row["ctm_unweighted_eer"]) - float(raw["ctm_unweighted_eer"])
                    for row, raw in paired
                ])
            ),
            "delta_ctm_weighted_eer_vs_raw": float(mean([float(row["delta_ctm_weighted_eer_vs_raw"]) for row in source_rows])),
            "delta_stolen_eer_vs_raw": float(mean([float(row["delta_stolen_eer_vs_raw"]) for row in source_rows])),
            "delta_unknown_eer_vs_raw": float(mean([float(row["delta_unknown_eer_vs_raw"]) for row in source_rows])),
            "delta_revocation_vs_raw": float(mean([float(row["delta_revocation_vs_raw"]) for row in source_rows])),
        }
    return comparison


def main_sources() -> list[SourceSpec]:
    return [
        SourceSpec(
            source="raw_identity",
            binary_source="raw_binary",
            confidence_source="raw_abs",
            uses_nct_key=False,
            notes="Current raw embedding only; binary=embedding>=0, confidence=mean-normalized abs(raw_embedding).",
        ),
        SourceSpec(
            source="kcnct_v53_unit_conf",
            binary_source="nct_quant_binary",
            confidence_source="unit",
            uses_nct_key=True,
            notes="KC-NCT quant binary with unit confidence.",
        ),
        SourceSpec(
            source="kcnct_v53_quant_conf",
            binary_source="nct_quant_binary",
            confidence_source="quant_abs",
            uses_nct_key=True,
            main_kcnct=True,
            notes="KC-NCT quant binary with mean-normalized abs(quant_logits).",
        ),
        SourceSpec(
            source="kcnct_v53_protected_sign",
            binary_source="nct_protected_sign",
            confidence_source="protected_abs",
            uses_nct_key=True,
            notes="KC-NCT protected_embedding sign with mean-normalized abs(protected_embedding).",
        ),
        SourceSpec(
            source="kcnct_v53_binary_with_raw_conf",
            binary_source="nct_quant_binary",
            confidence_source="raw_abs",
            uses_nct_key=True,
            notes="KC-NCT quant binary with raw embedding confidence; tests whether confidence source caused degradation.",
        ),
        SourceSpec(
            source="raw_binary_with_nct_quant_conf",
            binary_source="raw_binary",
            confidence_source="quant_abs",
            uses_nct_key=True,
            notes="Raw binary with KC-NCT quant confidence; tests whether NCT confidence alone is beneficial.",
        ),
    ]


def decision_flags(raw_agg: dict[str, dict[str, float]], kcnct_agg: dict[str, dict[str, float]]) -> dict[str, bool]:
    stolen_delta = kcnct_agg["stolen_key_eer"]["mean"] - raw_agg["stolen_key_eer"]["mean"]
    weighted_delta = kcnct_agg["ctm_weighted_eer"]["mean"] - raw_agg["ctm_weighted_eer"]["mean"]
    rev_delta = kcnct_agg["revocation_unlinkability"]["mean"] - raw_agg["revocation_unlinkability"]["mean"]
    unknown_delta = kcnct_agg["unknown_key_eer"]["mean"] - raw_agg["unknown_key_eer"]["mean"]
    acceptable = bool(
        stolen_delta <= 0.01
        and weighted_delta <= 0.01
        and rev_delta >= 0.03
        and unknown_delta <= 0.0
    )
    return {
        "kcnct_improves_full1024": bool(kcnct_agg["full1024_eer"]["mean"] < raw_agg["full1024_eer"]["mean"]),
        "kcnct_improves_ctm_weighted": bool(kcnct_agg["ctm_weighted_eer"]["mean"] < raw_agg["ctm_weighted_eer"]["mean"]),
        "kcnct_improves_stolen": bool(kcnct_agg["stolen_key_eer"]["mean"] < raw_agg["stolen_key_eer"]["mean"]),
        "kcnct_improves_unknown": bool(kcnct_agg["unknown_key_eer"]["mean"] < raw_agg["unknown_key_eer"]["mean"]),
        "kcnct_improves_revocation": bool(kcnct_agg["revocation_unlinkability"]["mean"] > raw_agg["revocation_unlinkability"]["mean"]),
        "kcnct_has_acceptable_tradeoff": acceptable,
        "keep_kcnct_recommended": bool(
            acceptable
            or kcnct_agg["stolen_key_eer"]["mean"] < raw_agg["stolen_key_eer"]["mean"]
            or kcnct_agg["ctm_weighted_eer"]["mean"] < raw_agg["ctm_weighted_eer"]["mean"]
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict KC-NCT effect retest.")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--G", type=int, default=768)
    parser.add_argument("--num-ctm-seeds", type=int, default=10)
    parser.add_argument("--confidence-power", type=float, default=2.0)
    parser.add_argument("--seed-prefix", type=str, default="stability")
    parser.add_argument("--selector-mode", type=str, default="random")
    parser.add_argument("--include-original", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    print(
        "KC-NCT EFFECT RETEST: read-only inputs; outputs only under /root/autodl-tmp/cui/bio/KC-NCT_effect_retest",
        flush=True,
    )
    args = parse_args()
    ensure_dirs()
    raw_path = resolve_raw_embedding_path()
    records, grouped, raw_binary_map, raw_conf_map, raw_meta = load_raw_records(raw_path)
    num_records = int(raw_meta["num_records_raw"])
    num_users = int(raw_meta["num_users_raw"])
    device = torch.device(args.device) if args.device else None

    detected_paths = {
        "raw_embedding": str(raw_path),
        "raw_alignment_json": str(RAW_ALIGNMENT_JSON),
        "kcnct_v53_checkpoints": {str(seed): str(path) for seed, path in KCNCT_V53_CHECKPOINTS.items()},
        "original_kcnct": str(ORIGINAL_KCNCT) if ORIGINAL_KCNCT.exists() else None,
    }

    rows: list[dict[str, Any]] = []
    sample_alignment: dict[str, Any] = {
        "sample_alignment_status": "ok",
        "num_records_raw": num_records,
        "num_users_raw": num_users,
        "checkpoints": {},
    }

    raw_full_cache: dict[str, dict[str, float | int]] = {}
    raw_ctm_cache: dict[str, dict[str, float | int]] = {}
    raw_spec = main_sources()[0]

    def evaluate_raw_for_seed(seed: int, checkpoint_label: str) -> dict[str, Any]:
        if "full" not in raw_full_cache:
            raw_full_cache["full"] = full1024_metrics(grouped, source_bits_for(raw_spec, None, raw_binary_map))
        if "ctm" not in raw_ctm_cache:
            raw_ctm_cache["ctm"] = evaluate_ctm(
                grouped=grouped,
                source_spec=raw_spec,
                runtime=None,
                raw_binary_map=raw_binary_map,
                raw_conf_map=raw_conf_map,
                G=int(args.G),
                confidence_power=float(args.confidence_power),
                num_ctm_seeds=int(args.num_ctm_seeds),
                seed_prefix=str(args.seed_prefix),
                selector_mode=str(args.selector_mode),
            )
        return make_row(
            spec=raw_spec,
            seed=seed,
            checkpoint_path=checkpoint_label,
            G=int(args.G),
            confidence_power=float(args.confidence_power),
            num_records=num_records,
            num_users=num_users,
            full=raw_full_cache["full"],
            ctm=raw_ctm_cache["ctm"],
        )

    for seed, checkpoint in KCNCT_V53_CHECKPOINTS.items():
        if not checkpoint.exists():
            sample_alignment["sample_alignment_status"] = "mismatch"
            sample_alignment["checkpoints"][str(seed)] = {"status": "missing", "checkpoint_path": str(checkpoint)}
            continue
        runtime = KCNCTRuntime(
            checkpoint=checkpoint,
            device=device,
            records=records,
            raw_paths=raw_meta["paths"],
            raw_user_ids=raw_meta["user_ids"],
            raw_impression_ids=raw_meta["impression_ids"],
            cache_name=f"kcnct_v53_seed{seed}",
        )
        sample_alignment["checkpoints"][str(seed)] = {
            "checkpoint_path": str(checkpoint),
            **runtime.sample_alignment,
            "num_records_raw": num_records,
            "num_records_kcnct": runtime.sample_alignment["num_records_kcnct"],
            "num_common_paths": runtime.sample_alignment["num_common_paths"],
            "path_order_identical": runtime.sample_alignment["path_order_identical"],
            "label_order_identical": runtime.sample_alignment["label_order_identical"],
        }
        if runtime.sample_alignment["status"] != "ok":
            sample_alignment["sample_alignment_status"] = "mismatch"
            continue

        rows.append(evaluate_raw_for_seed(seed, str(raw_path)))
        for spec in main_sources()[1:]:
            print(f"evaluate seed={seed} source={spec.source}", flush=True)
            full = full1024_metrics(grouped, source_bits_for(spec, runtime, raw_binary_map))
            ctm = evaluate_ctm(
                grouped=grouped,
                source_spec=spec,
                runtime=runtime,
                raw_binary_map=raw_binary_map,
                raw_conf_map=raw_conf_map,
                G=int(args.G),
                confidence_power=float(args.confidence_power),
                num_ctm_seeds=int(args.num_ctm_seeds),
                seed_prefix=str(args.seed_prefix),
                selector_mode=str(args.selector_mode),
            )
            rows.append(
                make_row(
                    spec=spec,
                    seed=seed,
                    checkpoint_path=str(checkpoint),
                    G=int(args.G),
                    confidence_power=float(args.confidence_power),
                    num_records=num_records,
                    num_users=num_users,
                    full=full,
                    ctm=ctm,
                )
            )

    if args.include_original and ORIGINAL_KCNCT.exists():
        original_spec = SourceSpec(
            source="original_kcnct",
            binary_source="nct_quant_binary",
            confidence_source="quant_abs",
            uses_nct_key=True,
            notes="Historical original KC-NCT checkpoint, reference only; excluded from main decision flags.",
        )
        runtime = KCNCTRuntime(
            checkpoint=ORIGINAL_KCNCT,
            device=device,
            records=records,
            raw_paths=raw_meta["paths"],
            raw_user_ids=raw_meta["user_ids"],
            raw_impression_ids=raw_meta["impression_ids"],
            cache_name="original_kcnct",
        )
        sample_alignment["checkpoints"]["original_kcnct"] = {
            "checkpoint_path": str(ORIGINAL_KCNCT),
            **runtime.sample_alignment,
            "num_records_raw": num_records,
            "num_records_kcnct": runtime.sample_alignment["num_records_kcnct"],
            "num_common_paths": runtime.sample_alignment["num_common_paths"],
            "path_order_identical": runtime.sample_alignment["path_order_identical"],
            "label_order_identical": runtime.sample_alignment["label_order_identical"],
        }
        if runtime.sample_alignment["status"] == "ok":
            print("evaluate source=original_kcnct", flush=True)
            full = full1024_metrics(grouped, source_bits_for(original_spec, runtime, raw_binary_map))
            ctm = evaluate_ctm(
                grouped=grouped,
                source_spec=original_spec,
                runtime=runtime,
                raw_binary_map=raw_binary_map,
                raw_conf_map=raw_conf_map,
                G=int(args.G),
                confidence_power=float(args.confidence_power),
                num_ctm_seeds=int(args.num_ctm_seeds),
                seed_prefix=str(args.seed_prefix),
                selector_mode=str(args.selector_mode),
            )
            rows.append(
                make_row(
                    spec=original_spec,
                    seed=0,
                    checkpoint_path=str(ORIGINAL_KCNCT),
                    G=int(args.G),
                    confidence_power=float(args.confidence_power),
                    num_records=num_records,
                    num_users=num_users,
                    full=full,
                    ctm=ctm,
                )
            )

    raw_by_seed = {int(row["seed"]): row for row in rows if row["source"] == "raw_identity"}
    fill_deltas(rows, raw_by_seed)

    aggregate_by_source = {source: aggregate(rows, source) for source in sorted(set(row["source"] for row in rows))}
    comparison_vs_raw = build_comparison(rows)
    raw_agg = aggregate_by_source["raw_identity"]
    kcnct_agg = aggregate_by_source.get("kcnct_v53_quant_conf", {})
    flags = decision_flags(raw_agg, kcnct_agg) if kcnct_agg else {}

    raw_reproduction = {
        "full1024_eer": check_close(raw_agg["full1024_eer"]["mean"], KNOWN_RAW["full1024_eer"], 0.003),
        "ctm_unweighted_eer": check_close(raw_agg["ctm_unweighted_eer"]["mean"], KNOWN_RAW["ctm_unweighted_eer"], 0.003),
        "ctm_weighted_eer": check_close(raw_agg["ctm_weighted_eer"]["mean"], KNOWN_RAW["ctm_weighted_eer"], 0.003),
        "stolen_key_eer": check_close(raw_agg["stolen_key_eer"]["mean"], KNOWN_RAW["stolen_key_eer"], 0.003),
        "unknown_key_eer": check_close(raw_agg["unknown_key_eer"]["mean"], KNOWN_RAW["unknown_key_eer"], 0.001),
    }
    raw_reproduction_success = bool(all(raw_reproduction.values()))

    kcnct_seed_rows = [row for row in rows if row["source"] == "kcnct_v53_quant_conf"]
    kcnct_reproduction = {
        f"seed{int(row['seed'])}_stolen_key_eer": check_close(
            float(row["stolen_key_eer"]),
            KNOWN_KCNCT_STOLEN[int(row["seed"])],
            0.003,
        )
        for row in kcnct_seed_rows
    }
    if kcnct_agg:
        kcnct_reproduction.update(
            {
                "mean_full1024_eer": check_close(kcnct_agg["full1024_eer"]["mean"], KNOWN_KCNCT_MEAN["full1024_eer"], 0.006),
                "mean_stolen_key_eer": check_close(kcnct_agg["stolen_key_eer"]["mean"], KNOWN_KCNCT_MEAN["stolen_key_eer"], 0.003),
                "mean_unknown_key_eer": check_close(kcnct_agg["unknown_key_eer"]["mean"], KNOWN_KCNCT_MEAN["unknown_key_eer"], 0.001),
                "mean_revocation_unlinkability": check_close(
                    kcnct_agg["revocation_unlinkability"]["mean"],
                    KNOWN_KCNCT_MEAN["revocation_unlinkability"],
                    0.01,
                ),
            }
        )
    kcnct_reproduction_success = bool(kcnct_reproduction and all(kcnct_reproduction.values()))

    if sample_alignment["sample_alignment_status"] != "ok" or not raw_reproduction_success or not kcnct_reproduction_success:
        flags["conclusion_status"] = "mismatch_do_not_overclaim"
    else:
        flags["conclusion_status"] = "ok"

    key_findings = {
        "1_kcnct_improves_full1024": flags.get("kcnct_improves_full1024"),
        "2_kcnct_improves_ctm_unweighted": (
            kcnct_agg["ctm_unweighted_eer"]["mean"] < raw_agg["ctm_unweighted_eer"]["mean"] if kcnct_agg else None
        ),
        "3_kcnct_improves_ctm_weighted": flags.get("kcnct_improves_ctm_weighted"),
        "4_kcnct_improves_stolen": flags.get("kcnct_improves_stolen"),
        "5_kcnct_improves_unknown": flags.get("kcnct_improves_unknown"),
        "6_kcnct_improves_revocation": flags.get("kcnct_improves_revocation"),
        "7_revocation_only_advantage": bool(flags.get("kcnct_improves_revocation") and not flags.get("kcnct_improves_stolen")),
        "8_authentication_advantage": bool(flags.get("kcnct_improves_full1024") or flags.get("kcnct_improves_ctm_weighted") or flags.get("kcnct_improves_stolen")),
        "9_binary_vs_confidence": "If NCT binary + raw confidence remains far worse than raw, binary degradation dominates.",
        "10_kcnct_binary_with_raw_conf_delta": comparison_vs_raw.get("kcnct_v53_binary_with_raw_conf"),
        "11_raw_binary_with_nct_quant_conf_delta": comparison_vs_raw.get("raw_binary_with_nct_quant_conf"),
        "12_main_problem": "binary_source" if comparison_vs_raw.get("kcnct_v53_binary_with_raw_conf", {}).get("delta_stolen_eer_vs_raw", 0.0) > 0.01 else "inconclusive",
        "13_keep_kcnct_as_main_scheme": flags.get("keep_kcnct_recommended"),
        "14_kcnct_as_unlinkability_branch": bool(flags.get("kcnct_improves_revocation")),
    }

    recommendation = {
        "primary_scheme": "current_raw_embedding + new_CTM_weighted",
        "secondary_scheme": "KC-NCT as unlinkability/revocation exploration branch" if key_findings["14_kcnct_as_unlinkability_branch"] else "none",
        "keep_kcnct_recommended": bool(flags.get("keep_kcnct_recommended")),
        "reason": (
            "KC-NCT improves revocation/unlinkability but does not have an acceptable EER tradeoff."
            if key_findings["14_kcnct_as_unlinkability_branch"] and not flags.get("keep_kcnct_recommended")
            else "Decision follows strict tradeoff flags."
        ),
    }

    output = {
        "config": {
            "root": str(ROOT),
            "G": int(args.G),
            "confidence_power": float(args.confidence_power),
            "confidence_norm": "mean",
            "num_ctm_seeds": int(args.num_ctm_seeds),
            "seed_prefix": str(args.seed_prefix),
            "selector_mode": str(args.selector_mode),
            "chaos_master_key": DEFAULTS.master_key,
            "ctm_master_key_base": f"{DEFAULTS.master_key}::ctm",
            "version_id": DEFAULTS.version_id,
            "revocation_version_id": DEFAULTS.revocation_version_id,
            "no_training": True,
            "read_only_inputs": True,
        },
        "detected_paths": detected_paths,
        "sample_alignment": sample_alignment,
        "reproduction_checks": {
            "raw_identity": raw_reproduction,
            "raw_identity_success": raw_reproduction_success,
            "kcnct_v53_quant_conf": kcnct_reproduction,
            "kcnct_v53_quant_conf_success": kcnct_reproduction_success,
        },
        "rows": rows,
        "aggregate_by_source": aggregate_by_source,
        "comparison_vs_raw": comparison_vs_raw,
        "decision_flags": flags,
        "key_findings": key_findings,
        "recommendation": recommendation,
    }

    write_csv(rows, SUMMARY_CSV)
    save_json(output, SUMMARY_JSON)

    print("\nKC-NCT EFFECT RETEST SUMMARY", flush=True)
    print(f"new files: {SUMMARY_CSV}, {SUMMARY_JSON}, {CACHE_DIR}/*_own_outputs.npz", flush=True)
    print(f"raw_identity reproduction success: {raw_reproduction_success}", flush=True)
    print(f"kcnct_v53_quant_conf reproduction success: {kcnct_reproduction_success}", flush=True)
    if kcnct_agg:
        print(f"full1024 EER raw={raw_agg['full1024_eer']['mean']:.6f} kcnct={kcnct_agg['full1024_eer']['mean']:.6f}", flush=True)
        print(f"CTM weighted EER raw={raw_agg['ctm_weighted_eer']['mean']:.6f} kcnct={kcnct_agg['ctm_weighted_eer']['mean']:.6f}", flush=True)
        print(f"stolen-key EER raw={raw_agg['stolen_key_eer']['mean']:.6f} kcnct={kcnct_agg['stolen_key_eer']['mean']:.6f}", flush=True)
        print(f"unknown-key EER raw={raw_agg['unknown_key_eer']['mean']:.6f} kcnct={kcnct_agg['unknown_key_eer']['mean']:.6f}", flush=True)
        print(
            "revocation unlinkability "
            f"raw={raw_agg['revocation_unlinkability']['mean']:.6f} "
            f"kcnct={kcnct_agg['revocation_unlinkability']['mean']:.6f}",
            flush=True,
        )
    print(f"keep KC-NCT recommended: {flags.get('keep_kcnct_recommended')}", flush=True)
    print("one-line conclusion: KC-NCT is not recommended as the main authentication path unless the retest flags change.", flush=True)


if __name__ == "__main__":
    main()
