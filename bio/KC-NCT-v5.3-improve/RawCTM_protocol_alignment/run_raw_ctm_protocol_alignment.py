from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


EXPERIMENT_ROOT = Path(__file__).resolve().parent
BIO_ROOT = EXPERIMENT_ROOT.parents[1]
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.append(str(EXPERIMENT_ROOT))

KCNCT_COMPARE_DIR = BIO_ROOT / "KC-NCT-v5.3-improve" / "KC-NCT+CTMvsRaw+CTM"
if str(KCNCT_COMPARE_DIR) not in sys.path:
    sys.path.append(str(KCNCT_COMPARE_DIR))

from data.protocol import group_records_by_user, load_embedding_records
from eval.common import _record_embedding, build_model_from_checkpoint


OLD_EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"
NEW_DIR = BIO_ROOT / "new"
OLD_TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"

RESULTS_ROOT = EXPERIMENT_ROOT / "results"
REPORT_CSV = RESULTS_ROOT / "raw_ctm_protocol_alignment_summary.csv"
REPORT_JSON = RESULTS_ROOT / "raw_ctm_protocol_alignment_summary.json"

CURRENT_RAW_EMBEDDINGS = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)

OLD_CHECKPOINT_CANDIDATES = [
    BIO_ROOT / "checkpoints" / "best_hashing_model.pth",
    BIO_ROOT / "checkpoints" / "intra_consistency" / "intra_consistency_v1_best.pth",
    BIO_ROOT / "checkpoints" / "stage_margin_decorr" / "stage_margin_decorr_v2_best.pth",
]
KCNCT_CHECKPOINTS = {
    42: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v52_best_s42_e10_n1024_stage1_best.pth",
    43: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s43_e10_n1024_stage1_best.pth",
    44: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s44_e10_n1024_stage1_best.pth",
}
NCT_ALIGNMENT_CSV = (
    BIO_ROOT
    / "KC-NCT-v5.3-improve"
    / "KC-NCT+CTMvsRaw+CTM"
    / "NCT-confidence-alignment"
    / "nct_confidence_alignment_summary.csv"
)

TEST_FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)
CHAOS_MASTER_KEY = "chaotic_system_cui_3_v1_kc_nct_v1"
CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
CONFIDENCE_POWER = 2.0
NUM_CTM_SEEDS = 10
SEED_PREFIX = "stability"
CTM_SELECTOR_MODE = "random"
EPS = 1e-6


def import_from_path(module_name: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ea_pipeline = import_from_path("raw_align_ea_ctm_pipeline", OLD_EA_CTM_DIR / "ctm_pipeline.py")
ea_matcher = import_from_path("raw_align_ea_ctm_matcher", OLD_EA_CTM_DIR / "ctm_matcher.py")
rbs_mod = import_from_path("raw_align_random_bit_selection", BIO_ROOT / "models" / "random_bit_selection.py")
ctm_hybrid = import_from_path("raw_align_ctm_hybrid", KCNCT_COMPARE_DIR / "eval" / "ctm_hybrid.py")


@dataclass
class SourceData:
    source_model: str
    source_template: str
    source_path: str
    records: list[Any]
    grouped: dict[str, list[Any]]
    binary_map: dict[str, np.ndarray]
    confidence_map: dict[str, np.ndarray]
    notes: str = ""
    seed: int | None = None
    checkpoint_path: str | None = None


def compute_stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def sanitize_confidence(confidence: np.ndarray, norm: str = "mean") -> np.ndarray:
    confidence = np.abs(np.asarray(confidence, dtype=np.float32))
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, a_min=EPS, a_max=None)
    if norm == "mean":
        confidence = confidence / (np.mean(confidence, axis=-1, keepdims=False) + EPS)
    elif norm != "none":
        raise ValueError(f"unknown confidence norm {norm}")
    confidence = np.nan_to_num(confidence, nan=1.0, posinf=1.0, neginf=1.0)
    return np.clip(confidence, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def to_row_records(paths: np.ndarray | list[str], labels: np.ndarray | list[str]) -> list[Any]:
    records: list[Any] = []
    for path, label in zip(paths, labels):
        match = TEST_FILENAME_PATTERN.match(Path(str(path)).name)
        if match is None:
            continue
        records.append(
            SimpleNamespace(
                image_path=Path(str(path)),
                user_id=str(label),
                impression_id=int(match.group(2)),
            )
        )
    records.sort(key=lambda item: (item.user_id, int(item.impression_id), str(item.image_path)))
    return records


def summarize_flat(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def signed_bit_stats(bits: np.ndarray) -> dict[str, float]:
    bits = np.asarray(bits, dtype=np.uint8)
    signed = bits.astype(np.float32) * 2.0 - 1.0
    per_bit_mean = np.mean(signed, axis=0)
    return {
        "bit_positive_ratio": float(np.mean(bits)),
        "per_bit_variance_mean": float(np.mean(np.var(signed, axis=0))),
        "bit_balance": float(np.mean(1.0 - np.abs(per_bit_mean))),
    }


def summarize_per_bit_flip(rates: np.ndarray) -> dict[str, float]:
    rates = np.asarray(rates, dtype=np.float32)
    return {
        "per_bit_flip_mean": float(np.mean(rates)),
        "per_bit_flip_std": float(np.std(rates)),
    }


def collect_full1024_metrics(source: SourceData) -> dict[str, float]:
    genuine: list[float] = []
    impostor: list[float] = []
    mismatch_count: np.ndarray | None = None
    pair_count = 0
    enrollment = {uid: source.binary_map[str(items[0].image_path)] for uid, items in source.grouped.items()}
    for target_uid, items in source.grouped.items():
        enroll_bits = enrollment[target_uid]
        if mismatch_count is None:
            mismatch_count = np.zeros(int(enroll_bits.shape[0]), dtype=np.float64)
        for probe in items[1:]:
            probe_bits = source.binary_map[str(probe.image_path)]
            mismatch = enroll_bits != probe_bits
            genuine.append(float(np.mean(mismatch)))
            mismatch_count += mismatch.astype(np.float64)
            pair_count += 1
        for attacker_uid, attacker_items in source.grouped.items():
            if attacker_uid == target_uid:
                continue
            for probe in attacker_items[1:]:
                probe_bits = source.binary_map[str(probe.image_path)]
                impostor.append(float(np.mean(enroll_bits != probe_bits)))
    roc = ea_matcher.compute_roc_eer_threshold(np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32))
    bits = np.stack([source.binary_map[str(record.image_path)] for record in source.records], axis=0)
    flips = (mismatch_count / float(max(pair_count, 1))).astype(np.float32) if mismatch_count is not None else np.asarray([], dtype=np.float32)
    full = {
        "full1024_genuine_mean": float(np.mean(genuine)),
        "full1024_impostor_mean": float(np.mean(impostor)),
        "full1024_gap": float(np.mean(impostor) - np.mean(genuine)),
        "full1024_eer": float(roc["eer"]),
        **signed_bit_stats(bits),
        **summarize_per_bit_flip(flips),
    }
    return full


def build_old_model_source(checkpoint_path: Path, cache_dir: Path) -> SourceData:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{checkpoint_path.stem}_test_cache.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        records = to_row_records(data["paths"], data["labels"])
        grouped = group_records_by_user(records)
        binary_map = {
            str(record.image_path): data["codes"][idx].astype(np.uint8, copy=False)
            for idx, record in enumerate(records)
        }
        confidence_map = {
            str(record.image_path): data["conf"][idx].astype(np.float32, copy=False)
            for idx, record in enumerate(records)
        }
        return SourceData(
            source_model=f"old_models_raw::{checkpoint_path.stem}",
            source_template="old_raw_binary",
            source_path=str(checkpoint_path),
            records=records,
            grouped=grouped,
            binary_map=binary_map,
            confidence_map=confidence_map,
            notes="loaded from read-only wrapper cache",
            checkpoint_path=str(checkpoint_path),
        )

    model, device = ea_pipeline.load_ctm_model(model_weights=str(checkpoint_path))
    transform = ea_pipeline.build_transform()
    test_dir = OLD_TEST_DIR
    records: list[Any] = []
    codes: list[np.ndarray] = []
    confs: list[np.ndarray] = []
    for path in sorted(test_dir.glob("*.bmp")):
        match = TEST_FILENAME_PATTERN.match(path.name)
        if match is None:
            continue
        tensor = ea_pipeline.load_image_as_tensor(str(path), transform=transform, device=device)
        with torch.no_grad():
            continuous_h, _ = model(tensor, beta=ea_pipeline.BETA_EVAL)
            binary_h = torch.sign(continuous_h)
            binary_h[binary_h == 0] = 1
        code = (binary_h.squeeze(0).detach().cpu().numpy() > 0).astype(np.uint8, copy=False)
        conf = np.abs(continuous_h.squeeze(0).detach().cpu().numpy()).astype(np.float32, copy=False)
        records.append(SimpleNamespace(image_path=path, user_id=match.group(1), impression_id=int(match.group(2))))
        codes.append(code)
        confs.append(conf)
    records.sort(key=lambda item: (item.user_id, int(item.impression_id), str(item.image_path)))
    path_to_idx = {str(record.image_path): idx for idx, record in enumerate(records)}
    sorted_codes = np.stack([codes[path_to_idx[str(record.image_path)]] for record in records], axis=0)
    sorted_conf = np.stack([confs[path_to_idx[str(record.image_path)]] for record in records], axis=0)
    np.savez_compressed(
        cache_path,
        paths=np.asarray([str(record.image_path) for record in records], dtype=np.str_),
        labels=np.asarray([record.user_id for record in records], dtype=np.str_),
        codes=sorted_codes.astype(np.uint8),
        conf=sorted_conf.astype(np.float32),
    )
    grouped = group_records_by_user(records)
    binary_map = {str(record.image_path): sorted_codes[idx] for idx, record in enumerate(records)}
    confidence_map = {str(record.image_path): sanitize_confidence(sorted_conf[idx], norm="mean") for idx, record in enumerate(records)}
    return SourceData(
        source_model=f"old_models_raw::{checkpoint_path.stem}",
        source_template="old_raw_binary",
        source_path=str(checkpoint_path),
        records=records,
        grouped=grouped,
        binary_map=binary_map,
        confidence_map=confidence_map,
        notes="extracted via read-only wrapper from old checkpoint",
        checkpoint_path=str(checkpoint_path),
    )


def build_new_confidence_source(cache_dir: Path) -> SourceData:
    cache = np.load(NEW_DIR / "local_expansion_v2_cache.npz", allow_pickle=True)
    records = to_row_records(cache["test_paths"], cache["test_labels"])
    grouped = group_records_by_user(records)
    binary_map = {str(record.image_path): cache["test_codes"][idx].astype(np.uint8, copy=False) for idx, record in enumerate(records)}
    confidence_map = {
        str(record.image_path): sanitize_confidence(cache["test_conf_h"][idx].astype(np.float32, copy=False), norm="mean")
        for idx, record in enumerate(records)
    }
    return SourceData(
        source_model="new_confidence_raw",
        source_template="new_confidence_binary",
        source_path=str(NEW_DIR / "local_expansion_v2_cache.npz"),
        records=records,
        grouped=grouped,
        binary_map=binary_map,
        confidence_map=confidence_map,
        notes="loaded from /bio/new local_expansion_v2_cache.npz",
    )


def build_current_raw_source(cache_dir: Path) -> SourceData:
    records = load_embedding_records(CURRENT_RAW_EMBEDDINGS, max_records=0)
    grouped = group_records_by_user(records)
    binary_map = {str(record.image_path): (np.asarray(record.embedding, dtype=np.float32) >= 0.0).astype(np.uint8) for record in records}
    confidence_map = {str(record.image_path): sanitize_confidence(np.asarray(record.embedding, dtype=np.float32), norm="mean") for record in records}
    return SourceData(
        source_model="current_raw_embedding",
        source_template="raw_embedding_sign",
        source_path=str(CURRENT_RAW_EMBEDDINGS),
        records=records,
        grouped=grouped,
        binary_map=binary_map,
        confidence_map=confidence_map,
        notes="binary=embedding>=0 confidence=abs(raw embedding)",
    )


def build_kcnct_source(seed: int, checkpoint_path: Path, cache_dir: Path) -> SourceData:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"kcnct_seed{seed}_quant_cache.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        records = to_row_records(data["paths"], data["labels"])
        grouped = group_records_by_user(records)
        binary_map = {str(record.image_path): data["codes"][idx].astype(np.uint8, copy=False) for idx, record in enumerate(records)}
        confidence_map = {
            str(record.image_path): data["conf"][idx].astype(np.float32, copy=False) for idx, record in enumerate(records)
        }
        return SourceData(
            source_model="kcnct_v53",
            source_template="quant_binary",
            source_path=str(checkpoint_path),
            records=records,
            grouped=grouped,
            binary_map=binary_map,
            confidence_map=confidence_map,
            notes="v5.3 stable best candidate; confidence=abs(quant_logits)",
            seed=seed,
            checkpoint_path=str(checkpoint_path),
        )

    model, payload, device = build_model_from_checkpoint(checkpoint_path)
    records = load_embedding_records(CURRENT_RAW_EMBEDDINGS, max_records=0)
    embedding_cfg = payload.get("embedding_config", {})
    use_norm = bool(embedding_cfg.get("use_normalized_embedding", True))
    key_dim = int(payload["model_config"]["key_dim"])
    keygen = ctm_hybrid.HashKeyGenerator(key_dim=key_dim, master_key=CHAOS_MASTER_KEY)
    codes: list[np.ndarray] = []
    confs: list[np.ndarray] = []
    for record in records:
        z_np = _record_embedding(record, use_norm)
        key_np = keygen.key(record.user_id, VERSION_ID)
        z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(device)
        key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(z, key_vec, return_trajectory=False)
        quant_logits = outputs["quant_logits"].squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        codes.append((quant_logits >= 0.0).astype(np.uint8, copy=False))
        confs.append(sanitize_confidence(quant_logits, norm="mean"))
    codes_np = np.stack(codes, axis=0)
    conf_np = np.stack(confs, axis=0)
    np.savez_compressed(
        cache_path,
        paths=np.asarray([str(record.image_path) for record in records], dtype=np.str_),
        labels=np.asarray([record.user_id for record in records], dtype=np.str_),
        codes=codes_np,
        conf=conf_np,
    )
    grouped = group_records_by_user(records)
    binary_map = {str(record.image_path): codes_np[idx] for idx, record in enumerate(records)}
    confidence_map = {str(record.image_path): conf_np[idx] for idx, record in enumerate(records)}
    return SourceData(
        source_model="kcnct_v53",
        source_template="quant_binary",
        source_path=str(checkpoint_path),
        records=records,
        grouped=grouped,
        binary_map=binary_map,
        confidence_map=confidence_map,
        notes="v5.3 stable best candidate; confidence=abs(quant_logits)",
        seed=seed,
        checkpoint_path=str(checkpoint_path),
    )


def evaluate_old_protocol(source: SourceData, g: int) -> dict[str, float]:
    user_ids = sorted(source.grouped.keys())
    user_keys = {uid: rbs_mod.generate_user_key(uid, total_bits=1024, select_bits=g, master_seed=42, sort_indices=True).astype(np.int64) for uid in user_ids}

    def template_for(record, user_id: str, key_indices: np.ndarray) -> np.ndarray:
        code = source.binary_map[str(record.image_path)].astype(np.int32)
        return rbs_mod.apply_key_to_code(code, key_indices).astype(np.int32, copy=False)

    genuine: list[float] = []
    stolen: list[float] = []
    unknown: list[float] = []

    for target_uid, items in source.grouped.items():
        enroll_template = template_for(items[0], target_uid, user_keys[target_uid])
        for probe in items[1:]:
            probe_template = template_for(probe, target_uid, user_keys[target_uid])
            genuine.append(float(ea_matcher.normalized_hamming_distance(enroll_template, probe_template)))
        for attacker_uid, attacker_items in source.grouped.items():
            if attacker_uid == target_uid:
                continue
            for probe in attacker_items[1:]:
                probe_template = template_for(probe, target_uid, user_keys[target_uid])
                stolen.append(float(ea_matcher.normalized_hamming_distance(enroll_template, probe_template)))
                fake_uid = f"UNKNOWNKEY::{target_uid}::{attacker_uid}::{int(probe.impression_id)}"
                fake_key = rbs_mod.generate_user_key(fake_uid, total_bits=1024, select_bits=g, master_seed=42, sort_indices=True).astype(np.int64)
                unknown_template = template_for(probe, target_uid, fake_key)
                unknown.append(float(ea_matcher.normalized_hamming_distance(enroll_template, unknown_template)))

    genuine_np = np.asarray(genuine, dtype=np.float32)
    stolen_np = np.asarray(stolen, dtype=np.float32)
    unknown_np = np.asarray(unknown, dtype=np.float32)
    roc_stolen = ea_matcher.compute_roc_eer_threshold(genuine_np, stolen_np)
    roc_unknown = ea_matcher.compute_roc_eer_threshold(genuine_np, unknown_np)
    return {
        "ctm_genuine_mean": float(np.mean(genuine_np)),
        "ctm_impostor_mean": float(np.mean(stolen_np)),
        "ctm_gap": float(np.mean(stolen_np) - np.mean(genuine_np)),
        "ctm_eer": float(roc_stolen["eer"]),
        "unknown_key_eer": float(roc_unknown["eer"]),
        "unknown_key_auc": float(roc_unknown["roc_auc"]),
        "stolen_key_eer": float(roc_stolen["eer"]),
        "stolen_key_auc": float(roc_stolen["roc_auc"]),
        "revocation_unlinkability": float("nan"),
        "num_genuine_pairs": int(genuine_np.size),
        "num_impostor_pairs": int(stolen_np.size),
        "num_ctm_seeds": 1,
    }


class GenericArrayCTMBuilder:
    def __init__(
        self,
        source: SourceData,
        ctm_master_key: str,
        version_id: str,
        select_bits: int,
        distance_mode: str,
        confidence_power: float,
    ) -> None:
        self.source = source
        self.chaos_master_key = CHAOS_MASTER_KEY
        self.ctm_master_key = ctm_master_key
        self.version_id = version_id
        self.select_bits = int(select_bits)
        self.distance_mode = str(distance_mode)
        self.confidence_power = float(confidence_power)
        self.sort_indices = True
        self.selector_mode = CTM_SELECTOR_MODE
        self.selector_scores = None
        self.selector_pool_factor = 2.0

    def _base_binary(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        del user_id, version_id, chaos_master_key
        return self.source.binary_map[str(record.image_path)]

    def _base_confidence(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        del user_id, version_id, chaos_master_key
        return self.source.confidence_map[str(record.image_path)]

    def __call__(self, record, user_id: str, version_id: str, master_key: str):
        del master_key
        binary = self._base_binary(record, user_id, version_id, self.chaos_master_key)
        indices = ctm_hybrid.generate_ctm_key_indices(
            user_id=user_id,
            version_id=version_id,
            total_bits=int(binary.shape[0]),
            select_bits=self.select_bits,
            master_key=self.ctm_master_key,
            sort_indices=True,
            selector_mode=self.selector_mode,
            selector_scores=self.selector_scores,
            selector_pool_factor=self.selector_pool_factor,
        )
        selected_bits = binary[indices]
        if self.distance_mode == "hamming":
            return selected_bits
        confidence = self._base_confidence(record, user_id, version_id, self.chaos_master_key)[indices]
        if self.confidence_power != 1.0:
            confidence = np.power(np.clip(confidence, a_min=EPS, a_max=None), self.confidence_power)
        return {"bits": selected_bits, "confidence": confidence.astype(np.float32, copy=False)}

    def with_keys(self, chaos_master_key: str, ctm_master_key: str):
        del chaos_master_key
        return GenericArrayCTMBuilder(
            source=self.source,
            ctm_master_key=ctm_master_key,
            version_id=self.version_id,
            select_bits=self.select_bits,
            distance_mode=self.distance_mode,
            confidence_power=self.confidence_power,
        )


def evaluate_new_ctm(source: SourceData, g: int, weighted: bool) -> dict[str, float]:
    rows: list[dict[str, float]] = []
    for seed_index in range(NUM_CTM_SEEDS):
        ctm_master_key = f"{CTM_MASTER_KEY_BASE}::{SEED_PREFIX}_{seed_index:03d}"
        builder = GenericArrayCTMBuilder(
            source=source,
            ctm_master_key=ctm_master_key,
            version_id=VERSION_ID,
            select_bits=g,
            distance_mode="confidence_hamming" if weighted else "hamming",
            confidence_power=CONFIDENCE_POWER if weighted else 1.0,
        )
        ctm = ctm_hybrid.evaluate_ctm_one_space(
            grouped=source.grouped,
            builder=builder,
            version_id=VERSION_ID,
            revocation_version_id=REVOCATION_VERSION_ID,
            master_key=CHAOS_MASTER_KEY,
        )
        same = ctm["same_key"]
        unknown = ctm["unknown_key"]
        stolen = ctm["stolen_key"]
        revocation = ctm["revocation"]
        rows.append(
            {
                "ctm_genuine_mean": float(same["positive"]["mean"]),
                "ctm_impostor_mean": float(same["impostor"]["mean"]),
                "ctm_gap": float(same["impostor"]["mean"] - same["positive"]["mean"]),
                "ctm_eer": float(same["eer"]),
                "unknown_key_eer": float(unknown["eer"]),
                "unknown_key_auc": float(unknown["auc"]),
                "stolen_key_eer": float(stolen["eer"]),
                "stolen_key_auc": float(stolen["auc"]),
                "revocation_unlinkability": float(revocation["unlinkability_score"]),
            }
        )
    def avg(key: str) -> float:
        return float(mean([row[key] for row in rows]))
    num_genuine = sum(max(0, len(items) - 1) for items in source.grouped.values())
    num_impostor = sum((len(source.grouped) - 1) * max(0, len(items) - 1) for items in source.grouped.values())
    return {
        "ctm_genuine_mean": avg("ctm_genuine_mean"),
        "ctm_impostor_mean": avg("ctm_impostor_mean"),
        "ctm_gap": avg("ctm_gap"),
        "ctm_eer": avg("ctm_eer"),
        "unknown_key_eer": avg("unknown_key_eer"),
        "unknown_key_auc": avg("unknown_key_auc"),
        "stolen_key_eer": avg("stolen_key_eer"),
        "stolen_key_auc": avg("stolen_key_auc"),
        "revocation_unlinkability": avg("revocation_unlinkability"),
        "num_genuine_pairs": int(num_genuine),
        "num_impostor_pairs": int(num_impostor),
        "num_ctm_seeds": int(NUM_CTM_SEEDS),
    }


def confidence_stats(source: SourceData) -> dict[str, float]:
    conf = np.stack([source.confidence_map[str(record.image_path)] for record in source.records], axis=0)
    stats = summarize_flat(conf)
    return {
        "confidence_mean": stats["mean"],
        "confidence_std": stats["std"],
        "confidence_min": stats["min"],
        "confidence_max": stats["max"],
    }


def failed_row(source_model: str, source_template: str, source_path: str, evaluator: str, protocol_name: str, confidence_source: str, confidence_power: float, g: int, notes: str) -> dict[str, object]:
    row = {
        "source_model": source_model,
        "source_template": source_template,
        "source_path": source_path,
        "evaluator": evaluator,
        "protocol_name": protocol_name,
        "confidence_source": confidence_source,
        "confidence_power": float(confidence_power),
        "G": int(g),
        "num_ctm_seeds": 0,
        "num_users": 0,
        "num_records": 0,
        "num_genuine_pairs": 0,
        "num_impostor_pairs": 0,
        "full1024_genuine_mean": float("nan"),
        "full1024_impostor_mean": float("nan"),
        "full1024_gap": float("nan"),
        "full1024_eer": float("nan"),
        "ctm_genuine_mean": float("nan"),
        "ctm_impostor_mean": float("nan"),
        "ctm_gap": float("nan"),
        "ctm_eer": float("nan"),
        "unknown_key_eer": float("nan"),
        "unknown_key_auc": float("nan"),
        "stolen_key_eer": float("nan"),
        "stolen_key_auc": float("nan"),
        "revocation_unlinkability": float("nan"),
        "bit_positive_ratio": float("nan"),
        "per_bit_variance_mean": float("nan"),
        "bit_balance": float("nan"),
        "per_bit_flip_mean": float("nan"),
        "per_bit_flip_std": float("nan"),
        "confidence_mean": float("nan"),
        "confidence_std": float("nan"),
        "confidence_min": float("nan"),
        "confidence_max": float("nan"),
        "status": "failed",
        "notes": notes,
    }
    return row


def make_row(source: SourceData, evaluator: str, protocol_name: str, confidence_source: str, confidence_power: float, g: int, full: dict[str, float], ctm: dict[str, float], notes: str) -> dict[str, object]:
    return {
        "source_model": source.source_model,
        "source_template": source.source_template,
        "source_path": source.source_path,
        "evaluator": evaluator,
        "protocol_name": protocol_name,
        "confidence_source": confidence_source,
        "confidence_power": float(confidence_power),
        "G": int(g),
        "num_ctm_seeds": int(ctm["num_ctm_seeds"]),
        "num_users": int(len(source.grouped)),
        "num_records": int(len(source.records)),
        "num_genuine_pairs": int(ctm["num_genuine_pairs"]),
        "num_impostor_pairs": int(ctm["num_impostor_pairs"]),
        "full1024_genuine_mean": full["full1024_genuine_mean"],
        "full1024_impostor_mean": full["full1024_impostor_mean"],
        "full1024_gap": full["full1024_gap"],
        "full1024_eer": full["full1024_eer"],
        "ctm_genuine_mean": ctm["ctm_genuine_mean"],
        "ctm_impostor_mean": ctm["ctm_impostor_mean"],
        "ctm_gap": ctm["ctm_gap"],
        "ctm_eer": ctm["ctm_eer"],
        "unknown_key_eer": ctm["unknown_key_eer"],
        "unknown_key_auc": ctm["unknown_key_auc"],
        "stolen_key_eer": ctm["stolen_key_eer"],
        "stolen_key_auc": ctm["stolen_key_auc"],
        "revocation_unlinkability": ctm["revocation_unlinkability"],
        "bit_positive_ratio": full["bit_positive_ratio"],
        "per_bit_variance_mean": full["per_bit_variance_mean"],
        "bit_balance": full["bit_balance"],
        "per_bit_flip_mean": full["per_bit_flip_mean"],
        "per_bit_flip_std": full["per_bit_flip_std"],
        **confidence_stats(source),
        "status": "ok",
        "notes": notes,
    }


def load_kcnct_rows_from_verified_alignment() -> list[dict[str, object]]:
    import csv

    rows: list[dict[str, object]] = []
    with open(NCT_ALIGNMENT_CSV, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["source"] != "kcnct_v53_quant_conf":
                continue
            rows.append(
                {
                    "source_model": "kcnct_v53",
                    "source_template": "quant_binary",
                    "source_path": row["checkpoint_path"],
                    "evaluator": "new_CTM_weighted",
                    "protocol_name": "new_CTM",
                    "confidence_source": "abs(quant_logits)",
                    "confidence_power": CONFIDENCE_POWER,
                    "G": 768,
                    "num_ctm_seeds": int(row["num_ctm_seeds"]),
                    "num_users": int(row["num_users"]),
                    "num_records": int(row["num_records"]),
                    "num_genuine_pairs": int(row["num_genuine_pairs"]),
                    "num_impostor_pairs": int(row["num_impostor_pairs"]),
                    "full1024_genuine_mean": float(row["full1024_genuine_mean"]),
                    "full1024_impostor_mean": float(row["full1024_impostor_mean"]),
                    "full1024_gap": float(row["full1024_gap"]),
                    "full1024_eer": float(row["full1024_eer"]),
                    "ctm_genuine_mean": float(row["ctm_selected_weighted_genuine_mean"]),
                    "ctm_impostor_mean": float(row["ctm_selected_weighted_impostor_mean"]),
                    "ctm_gap": float(row["ctm_selected_weighted_gap"]),
                    "ctm_eer": float(row["ctm_selected_weighted_eer"]),
                    "unknown_key_eer": float(row["unknown_key_eer"]),
                    "unknown_key_auc": float(row["unknown_key_auc"]),
                    "stolen_key_eer": float(row["stolen_key_eer"]),
                    "stolen_key_auc": float(row["stolen_key_auc"]),
                    "revocation_unlinkability": float(row["revocation_unlinkability"]),
                    "bit_positive_ratio": float(row["bit_positive_ratio"]),
                    "per_bit_variance_mean": float(row["per_bit_variance_mean"]),
                    "bit_balance": float(row["bit_balance"]),
                    "per_bit_flip_mean": float(row["per_bit_flip_mean"]),
                    "per_bit_flip_std": float(row["per_bit_flip_std"]),
                    "confidence_mean": float(row["confidence_mean"]),
                    "confidence_std": float(row["confidence_std"]),
                    "confidence_min": float(row["confidence_min"]),
                    "confidence_max": float(row["confidence_max"]),
                    "status": "ok",
                    "notes": "Loaded from previously verified NCT confidence alignment (quant_conf) to avoid key-conditioned source mismatch in the generic wrapper.",
                }
            )
    return rows


def aggregate_rows(rows: list[dict[str, object]], group_key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        if row["status"] != "ok":
            continue
        groups.setdefault(str(row[group_key]), []).append(row)
    metrics = [
        "full1024_eer",
        "ctm_eer",
        "unknown_key_eer",
        "stolen_key_eer",
        "revocation_unlinkability",
    ]
    out: dict[str, Any] = {}
    for key, group_rows in groups.items():
        out[key] = {}
        for metric in metrics:
            vals = [float(r[metric]) for r in group_rows if math.isfinite(float(r[metric]))]
            if vals:
                out[key][metric] = compute_stats(vals)
    return out


def main() -> None:
    detected_paths: dict[str, Any] = {
        "old_checkpoints_requested": [str(p) for p in OLD_CHECKPOINT_CANDIDATES],
        "old_checkpoints_found": [str(p) for p in OLD_CHECKPOINT_CANDIDATES if p.exists()],
        "kcnct_checkpoints": {str(k): str(v) for k, v in KCNCT_CHECKPOINTS.items()},
        "new_cache": str(NEW_DIR / "local_expansion_v2_cache.npz"),
        "current_raw_embeddings": str(CURRENT_RAW_EMBEDDINGS),
        "existing_ea_ctm_results_dir": str(BIO_ROOT / "results" / "EA_CTM"),
    }

    rows: list[dict[str, object]] = []
    key_findings: list[str] = []
    decision_notes: list[str] = []

    old_sources = [build_old_model_source(p, RESULTS_ROOT / "old_models_raw_cache") for p in OLD_CHECKPOINT_CANDIDATES if p.exists()]
    new_conf_source = build_new_confidence_source(RESULTS_ROOT / "new_confidence_raw_cache")
    current_raw_source = build_current_raw_source(RESULTS_ROOT / "current_raw_cache")
    all_sources = old_sources + [new_conf_source, current_raw_source]

    for source in all_sources:
        full = collect_full1024_metrics(source)
        try:
            if source.source_model.startswith("old_models_raw"):
                for g in (512, 768):
                    old_ctm = evaluate_old_protocol(source, g=g)
                    rows.append(make_row(source, "old_EA_CTM", "old_EA_CTM", "unit_or_logit_abs", 1.0, g, full, old_ctm, source.notes))
                ctm_un = evaluate_new_ctm(source, g=768, weighted=False)
                rows.append(make_row(source, "new_CTM_unweighted", "new_CTM", "none", 1.0, 768, full, ctm_un, source.notes))
                ctm_w = evaluate_new_ctm(source, g=768, weighted=True)
                rows.append(make_row(source, "new_CTM_weighted", "new_CTM", "abs(old_hash_logits)", CONFIDENCE_POWER, 768, full, ctm_w, source.notes))
            elif source.source_model == "new_confidence_raw":
                for g in (512, 768):
                    old_ctm = evaluate_old_protocol(source, g=g)
                    rows.append(make_row(source, "old_EA_CTM", "old_EA_CTM_compatible", "test_conf_h_unused_old", 1.0, g, full, old_ctm, source.notes))
                ctm_un = evaluate_new_ctm(source, g=768, weighted=False)
                rows.append(make_row(source, "new_CTM_unweighted", "new_CTM", "none", 1.0, 768, full, ctm_un, source.notes))
                ctm_w = evaluate_new_ctm(source, g=768, weighted=True)
                rows.append(make_row(source, "new_CTM_weighted", "new_CTM", "test_conf_h", CONFIDENCE_POWER, 768, full, ctm_w, source.notes))
            elif source.source_model == "current_raw_embedding":
                old_ctm = evaluate_old_protocol(source, g=768)
                rows.append(make_row(source, "old_EA_CTM", "old_EA_CTM_compatible", "none", 1.0, 768, full, old_ctm, source.notes))
                ctm_un = evaluate_new_ctm(source, g=768, weighted=False)
                rows.append(make_row(source, "new_CTM_unweighted", "new_CTM", "none", 1.0, 768, full, ctm_un, source.notes))
                ctm_w = evaluate_new_ctm(source, g=768, weighted=True)
                rows.append(make_row(source, "new_CTM_weighted", "new_CTM", "abs(raw_embedding)", CONFIDENCE_POWER, 768, full, ctm_w, source.notes))
        except Exception as exc:
            rows.append(failed_row(source.source_model, source.source_template, source.source_path, "mixed", "mixed", "mixed", CONFIDENCE_POWER, 768, f"{type(exc).__name__}: {exc}"))

    rows.extend(load_kcnct_rows_from_verified_alignment())

    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    import csv

    with open(REPORT_CSV, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    aggregate_by_source = aggregate_rows(rows, "source_model")
    aggregate_by_protocol = aggregate_rows(rows, "evaluator")

    def find_row(source_model: str, evaluator: str, g: int | None = None) -> dict[str, object] | None:
        for row in rows:
            if row["status"] != "ok":
                continue
            if row["source_model"] == source_model and row["evaluator"] == evaluator:
                if g is None or int(row["G"]) == int(g):
                    return row
        return None

    old_best_512 = find_row("old_models_raw::best_hashing_model", "old_EA_CTM", 512)
    old_best_768 = find_row("old_models_raw::best_hashing_model", "old_EA_CTM", 768)
    new_conf_old_512 = find_row("new_confidence_raw", "old_EA_CTM", 512)
    new_conf_old_768 = find_row("new_confidence_raw", "old_EA_CTM", 768)
    old_best_new_weighted = find_row("old_models_raw::best_hashing_model", "new_CTM_weighted", 768)
    new_conf_new_weighted = find_row("new_confidence_raw", "new_CTM_weighted", 768)
    current_raw_new_weighted = find_row("current_raw_embedding", "new_CTM_weighted", 768)

    kcnct_weighted_rows = [row for row in rows if row["source_model"] == "kcnct_v53" and row["evaluator"] == "new_CTM_weighted" and row["status"] == "ok"]
    kcnct_agg = compute_stats([float(r["ctm_eer"]) for r in kcnct_weighted_rows]) if kcnct_weighted_rows else None

    if old_best_512:
        key_findings.append(f"old_models_raw + old_EA_CTM G512 stolen-key EER = {float(old_best_512['stolen_key_eer']):.6f}")
    if old_best_768:
        key_findings.append(f"old_models_raw + old_EA_CTM G768 stolen-key EER = {float(old_best_768['stolen_key_eer']):.6f}")
    if new_conf_old_512:
        key_findings.append(f"new_confidence_raw + old_EA_CTM G512 stolen-key EER = {float(new_conf_old_512['stolen_key_eer']):.6f}")
    if new_conf_old_768:
        key_findings.append(f"new_confidence_raw + old_EA_CTM G768 stolen-key EER = {float(new_conf_old_768['stolen_key_eer']):.6f}")
    if old_best_new_weighted:
        key_findings.append(f"old_models_raw + new_CTM_weighted G768 stolen-key EER = {float(old_best_new_weighted['stolen_key_eer']):.6f}")
    if new_conf_new_weighted:
        key_findings.append(f"new_confidence_raw + new_CTM_weighted G768 stolen-key EER = {float(new_conf_new_weighted['stolen_key_eer']):.6f}")
    if current_raw_new_weighted:
        key_findings.append(
            f"current_raw_embedding + new_CTM_weighted G768 = full1024 EER {float(current_raw_new_weighted['full1024_eer']):.6f}, "
            f"ctm/stolen EER {float(current_raw_new_weighted['stolen_key_eer']):.6f}, "
            f"unknown-key EER {float(current_raw_new_weighted['unknown_key_eer']):.6f}"
        )
    if kcnct_agg:
        key_findings.append(f"kcnct_v53 + new_CTM_weighted G768 mean stolen-key EER = {kcnct_agg['mean']:.6f}")

    if current_raw_new_weighted and 0.0766 <= float(current_raw_new_weighted["stolen_key_eer"]) <= 0.0787:
        decision_notes.append("current_raw_embedding + new_CTM_weighted successfully reproduces the current raw+CTM range around 0.0766~0.0787.")
    else:
        decision_notes.append("current_raw_embedding + new_CTM_weighted did not cleanly reproduce the expected 0.0766~0.0787 range; inspect protocol/normalization details.")

    if old_best_768 and new_conf_new_weighted and float(new_conf_new_weighted["stolen_key_eer"]) > float(old_best_768["stolen_key_eer"]):
        decision_notes.append("new_confidence_raw under the new weighted evaluator is not better than the historical old_models_raw under old_EA_CTM; protocol effects matter.")
    if current_raw_new_weighted and old_best_768 and float(current_raw_new_weighted["stolen_key_eer"]) < float(old_best_768["stolen_key_eer"]):
        decision_notes.append("The large stolen-key gain is more likely tied to current raw embeddings plus the new weighted evaluator than to KC-NCT.")
    if kcnct_agg and current_raw_new_weighted and kcnct_agg["mean"] > float(current_raw_new_weighted["stolen_key_eer"]):
        decision_notes.append("kcnct_v53 + quant_conf still lags behind current_raw_embedding under the new weighted CTM evaluator.")

    output = {
        "config": {
            "read_only_mode": True,
            "results_root": str(RESULTS_ROOT),
            "current_raw_embeddings": str(CURRENT_RAW_EMBEDDINGS),
            "chaos_master_key": CHAOS_MASTER_KEY,
            "ctm_master_key_base": CTM_MASTER_KEY_BASE,
            "version_id": VERSION_ID,
            "revocation_version_id": REVOCATION_VERSION_ID,
            "confidence_power": CONFIDENCE_POWER,
            "num_ctm_seeds": NUM_CTM_SEEDS,
            "seed_prefix": SEED_PREFIX,
            "selector_mode": CTM_SELECTOR_MODE,
            "notes": "Only wrapper scripts and caches inside RawCTM_protocol_alignment were written. Existing source/model/checkpoint directories were not modified.",
        },
        "detected_paths": detected_paths,
        "rows": rows,
        "aggregate_by_source": aggregate_by_source,
        "aggregate_by_protocol": aggregate_by_protocol,
        "key_findings": key_findings,
        "decision_notes": decision_notes,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    print(f"csv : {REPORT_CSV}")
    print(f"json: {REPORT_JSON}")
    for line in key_findings:
        print(line)
    for line in decision_notes:
        print(line)


if __name__ == "__main__":
    print("READ-ONLY MODE: existing model/checkpoint/source directories will not be modified.")
    main()
