from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch


EXPERIMENT_ROOT = Path(__file__).resolve().parent
PARENT_ROOT = EXPERIMENT_ROOT.parent
BIO_ROOT = EXPERIMENT_ROOT.parents[2]
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.append(str(EXPERIMENT_ROOT))

from chaos_nn.key_encoder import HashKeyGenerator
from config import EvalConfig
from data.protocol import group_records_by_user, load_embedding_records
from eval.common import _record_embedding, build_model_from_checkpoint
from eval.ctm_hybrid import (
    confidence_hamming_distance,
    evaluate_ctm_one_space,
    generate_ctm_key_indices,
    hamming_distance,
)
from pipeline.eval_candidate_ctm_stability import collect_same_key_binary_metrics
from pipeline.eval_tail_distribution import (
    SourceEvaluator,
    collect_same_key_distances,
    raw_bits_for_records,
    tail_summary,
)


DEFAULT_TEST_EMBEDDINGS = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)
REPORT_CSV = EXPERIMENT_ROOT / "nct_confidence_alignment_summary.csv"
REPORT_JSON = EXPERIMENT_ROOT / "nct_confidence_alignment_summary.json"

CHECKPOINTS = {
    42: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v52_best_s42_e10_n1024_stage1_best.pth",
    43: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s43_e10_n1024_stage1_best.pth",
    44: BIO_ROOT / "chaotic_system_cui_3_v4_from_original" / "checkpoints" / "v53_best_s44_e10_n1024_stage1_best.pth",
}

KNOWN_RAW = {
    "full1024_eer": 0.07635467980295567,
    "ctm_selected_weighted_eer": 0.07663382594417077,
    "stolen_key_eer": 0.07663382594417077,
    "unknown_key_eer": 6.568144499178982e-05,
    "revocation_unlinkability": 0.3967529386281967,
}
KNOWN_UNIT = {
    "full1024_eer": 0.15571975916803504,
    "ctm_selected_weighted_eer": 0.15499178981937603,
    "stolen_key_eer": 0.15499178981937603,
    "unknown_key_eer": 0.0004597701149425287,
    "revocation_unlinkability": 0.33447710076967874,
}

EPS = 1e-6


def compute_stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def aggregate_metric(rows: list[dict[str, object]], key: str) -> dict[str, float]:
    return compute_stats([float(row[key]) for row in rows])


def check_close(name: str, actual: float, expected: float, tol: float) -> str | None:
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        return f"{name}: expected {expected:.6f}, got {actual:.6f}"
    return None


def sanitize_confidence(confidence: np.ndarray, norm: str) -> np.ndarray:
    confidence = np.abs(np.asarray(confidence, dtype=np.float32))
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, a_min=EPS, a_max=None)
    if norm == "mean":
        confidence = confidence / (np.mean(confidence, axis=-1, keepdims=False) + EPS)
    elif norm in {"none", "unit"}:
        pass
    else:
        raise ValueError(f"unknown confidence_norm={norm}")
    confidence = np.nan_to_num(confidence, nan=1.0, posinf=1.0, neginf=1.0)
    return np.clip(confidence, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def summarize_flat(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "top10_percent_mean": float("nan"),
        }
    top_count = max(1, int(np.ceil(0.10 * int(values.size))))
    sorted_values = np.sort(values)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "top10_percent_mean": float(np.mean(sorted_values[-top_count:])),
    }


def build_full1024_metrics_raw(embeddings_path: Path, max_records: int) -> tuple[dict[str, object], dict[str, float | int]]:
    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)
    raw_cache = raw_bits_for_records(records)

    def raw_bits_for(record, user_id: str) -> np.ndarray:
        del user_id
        return raw_cache[str(record.image_path)]

    genuine, impostor = collect_same_key_distances(grouped, raw_bits_for)
    raw_bits = np.stack([raw_bits_for(record, record.user_id) for record in records], axis=0)
    tail = tail_summary("raw", "", "raw_full1024", genuine, impostor, raw_bits)
    _, per_bit = collect_same_key_binary_metrics(grouped, raw_bits_for)
    return tail, per_bit


def build_full1024_metrics_kcnct(
    checkpoint: Path,
    embeddings_path: Path,
    master_key: str,
    version_id: str,
    device: torch.device | None,
    max_records: int,
) -> tuple[dict[str, object], dict[str, float | int]]:
    evaluator = SourceEvaluator(
        checkpoint=checkpoint,
        embeddings_path=embeddings_path,
        master_key=master_key,
        version_id=version_id,
        device=device,
        max_records=max_records,
    )
    genuine, impostor = collect_same_key_distances(evaluator.grouped, evaluator.bits_for("quant_binary"))
    own_bits = evaluator.own_user_bits("quant_binary")
    tail = tail_summary(str(checkpoint.stem), str(checkpoint), "quant_binary", genuine, impostor, own_bits)
    _, per_bit = collect_same_key_binary_metrics(evaluator.grouped, evaluator.bits_for("quant_binary"))
    return tail, per_bit


class ConfidenceAlignedCTMTemplateBuilder:
    def __init__(
        self,
        model,
        device: torch.device,
        key_dim: int,
        chaos_master_key: str,
        ctm_master_key: str,
        version_id: str,
        select_bits: int,
        use_normalized_embedding: bool = True,
        sort_indices: bool = True,
        template_source: str = "nct_binary",
        confidence_source: str = "unit",
        confidence_norm: str = "mean",
        confidence_power: float = 1.0,
        shared_cache: dict[tuple[str, str, str, str, str], object] | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.key_dim = int(key_dim)
        self.chaos_master_key = str(chaos_master_key)
        self.ctm_master_key = str(ctm_master_key)
        self.version_id = str(version_id)
        self.select_bits = int(select_bits)
        self.use_normalized_embedding = bool(use_normalized_embedding)
        self.sort_indices = bool(sort_indices)
        self.template_source = str(template_source)
        self.confidence_source = str(confidence_source)
        self.confidence_norm = str(confidence_norm)
        self.confidence_power = float(confidence_power)
        self.distance_mode = "hamming"
        self.selector_mode = "random"
        self.selector_scores = None
        self.selector_pool_factor = 2.0
        self.cache: dict[tuple[str, str, str, str, str], object] = shared_cache if shared_cache is not None else {}

    def _raw_binary(self, record) -> np.ndarray:
        cache_key = (str(record.image_path), "", "", "", "raw_binary")
        if cache_key not in self.cache:
            z_np = np.asarray(_record_embedding(record, self.use_normalized_embedding), dtype=np.float32)
            self.cache[cache_key] = (z_np >= 0.0).astype(np.uint8, copy=False)
        return self.cache[cache_key]

    def _raw_confidence(self, record) -> np.ndarray:
        cache_key = (str(record.image_path), "", "", "", "raw_confidence")
        if cache_key not in self.cache:
            z_np = np.asarray(record.embedding, dtype=np.float32)
            self.cache[cache_key] = sanitize_confidence(z_np, norm=self.confidence_norm)
        return self.cache[cache_key]

    def _nct_outputs(self, record, user_id: str, version_id: str, chaos_master_key: str) -> dict[str, np.ndarray]:
        cache_key = (str(record.image_path), str(user_id), str(version_id), str(chaos_master_key), "nct_outputs")
        if cache_key not in self.cache:
            chaos_keygen = HashKeyGenerator(key_dim=self.key_dim, master_key=chaos_master_key)
            z_np = _record_embedding(record, self.use_normalized_embedding)
            key_np = chaos_keygen.key(user_id, version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(self.device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(z, key_vec, return_trajectory=False)
            quant_logits = outputs["quant_logits"].squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
            protected_embedding = outputs["protected_embedding"].squeeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
            binary = (quant_logits >= 0.0).astype(np.uint8, copy=False)
            self.cache[cache_key] = {
                "quant_logits": quant_logits,
                "protected_embedding": protected_embedding,
                "binary_template": binary,
            }
        return self.cache[cache_key]  # type: ignore[return-value]

    def _base_binary(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        if self.template_source == "raw_binary":
            return self._raw_binary(record)
        if self.template_source == "nct_binary":
            return self._nct_outputs(record, user_id, version_id, chaos_master_key)["binary_template"]
        raise ValueError(f"unknown template_source={self.template_source}")

    def _base_confidence(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        binary = self._base_binary(record, user_id, version_id, chaos_master_key)
        if self.confidence_source == "unit":
            return np.ones_like(binary, dtype=np.float32)
        if self.confidence_source == "raw_abs":
            confidence = self._raw_confidence(record)
        else:
            outputs = self._nct_outputs(record, user_id, version_id, chaos_master_key)
            if self.confidence_source == "quant_abs":
                confidence = sanitize_confidence(outputs["quant_logits"], norm=self.confidence_norm)
            elif self.confidence_source == "protected_abs":
                confidence = sanitize_confidence(outputs["protected_embedding"], norm=self.confidence_norm)
            else:
                raise ValueError(f"unknown confidence_source={self.confidence_source}")
        if int(confidence.shape[0]) != int(binary.shape[0]):
            raise ValueError(
                f"confidence length {confidence.shape[0]} does not match binary length {binary.shape[0]}"
            )
        return confidence.astype(np.float32, copy=False)

    def __call__(self, record, user_id: str, version_id: str, master_key: str):
        del master_key
        binary = self._base_binary(record, user_id, version_id, self.chaos_master_key)
        indices = generate_ctm_key_indices(
            user_id=user_id,
            version_id=version_id,
            total_bits=int(binary.shape[0]),
            select_bits=self.select_bits,
            master_key=self.ctm_master_key,
            sort_indices=self.sort_indices,
            selector_mode=self.selector_mode,
            selector_scores=self.selector_scores,
            selector_pool_factor=self.selector_pool_factor,
        )
        selected_bits = binary[indices]
        if self.distance_mode == "hamming":
            return selected_bits
        if self.distance_mode == "confidence_hamming":
            confidence = self._base_confidence(record, user_id, version_id, self.chaos_master_key)
            selected_confidence = confidence[indices]
            if self.confidence_power != 1.0:
                selected_confidence = np.power(
                    np.clip(selected_confidence, a_min=EPS, a_max=None),
                    self.confidence_power,
                ).astype(np.float32, copy=False)
            return {
                "bits": selected_bits,
                "confidence": selected_confidence.astype(np.float32, copy=False),
            }
        raise ValueError(f"unknown distance_mode={self.distance_mode}")

    def with_keys(self, chaos_master_key: str, ctm_master_key: str):
        clone = ConfidenceAlignedCTMTemplateBuilder(
            model=self.model,
            device=self.device,
            key_dim=self.key_dim,
            chaos_master_key=chaos_master_key,
            ctm_master_key=ctm_master_key,
            version_id=self.version_id,
            select_bits=self.select_bits,
            use_normalized_embedding=self.use_normalized_embedding,
            sort_indices=self.sort_indices,
            template_source=self.template_source,
            confidence_source=self.confidence_source,
            confidence_norm=self.confidence_norm,
            confidence_power=self.confidence_power,
        )
        clone.distance_mode = self.distance_mode
        clone.cache = self.cache
        return clone


def collect_confidence_stats(
    builder: ConfidenceAlignedCTMTemplateBuilder,
    grouped,
    version_id: str,
) -> dict[str, float]:
    full_confidences: list[np.ndarray] = []
    selected_confidences: list[np.ndarray] = []
    for user_id, items in grouped.items():
        for record in items:
            confidence = builder._base_confidence(record, user_id, version_id, builder.chaos_master_key)
            binary = builder._base_binary(record, user_id, version_id, builder.chaos_master_key)
            indices = generate_ctm_key_indices(
                user_id=user_id,
                version_id=version_id,
                total_bits=int(binary.shape[0]),
                select_bits=builder.select_bits,
                master_key=builder.ctm_master_key,
                sort_indices=builder.sort_indices,
                selector_mode=builder.selector_mode,
                selector_scores=builder.selector_scores,
                selector_pool_factor=builder.selector_pool_factor,
            )
            full_confidences.append(confidence.astype(np.float32, copy=False))
            selected = confidence[indices]
            if builder.confidence_power != 1.0:
                selected = np.power(np.clip(selected, a_min=EPS, a_max=None), builder.confidence_power)
            selected_confidences.append(selected.astype(np.float32, copy=False))
    full_values = np.concatenate(full_confidences, axis=0) if full_confidences else np.asarray([], dtype=np.float32)
    selected_values = (
        np.concatenate(selected_confidences, axis=0) if selected_confidences else np.asarray([], dtype=np.float32)
    )
    full_summary = summarize_flat(full_values)
    selected_summary = summarize_flat(selected_values)
    return {
        "confidence_mean": full_summary["mean"],
        "confidence_std": full_summary["std"],
        "confidence_min": full_summary["min"],
        "confidence_max": full_summary["max"],
        "selected_confidence_mean": selected_summary["mean"],
        "selected_confidence_std": selected_summary["std"],
        "selected_confidence_top10_percent_mean": selected_summary["top10_percent_mean"],
    }


def evaluate_ctm_source(
    checkpoint: Path,
    model,
    payload: dict[str, object],
    runtime_device: torch.device,
    records,
    grouped,
    shared_cache: dict[tuple[str, str, str, str, str], object],
    template_source: str,
    confidence_source: str,
    confidence_norm: str,
    select_bits: int,
    confidence_power: float,
    num_ctm_seeds: int,
    seed_prefix: str,
    chaos_master_key: str,
    ctm_master_key_base: str,
    version_id: str,
    revocation_version_id: str,
) -> dict[str, float]:
    print(
        f"evaluate_ctm_source template_source={template_source} confidence_source={confidence_source} "
        f"checkpoint={checkpoint.name} G={select_bits} power={confidence_power} norm={confidence_norm}",
        flush=True,
    )
    embedding_cfg = payload.get("embedding_config", {})
    key_dim = int(payload["model_config"]["key_dim"])

    weighted_rows: list[dict[str, float]] = []
    unweighted_rows: list[dict[str, float]] = []
    selected_confidence_rows: list[dict[str, float]] = []

    for seed_index in range(int(num_ctm_seeds)):
        ctm_master_key = f"{ctm_master_key_base}::{seed_prefix}_{seed_index:03d}"
        for distance_mode, collector in (("hamming", unweighted_rows), ("confidence_hamming", weighted_rows)):
            builder = ConfidenceAlignedCTMTemplateBuilder(
                model=model,
                device=runtime_device,
                key_dim=key_dim,
                chaos_master_key=chaos_master_key,
                ctm_master_key=ctm_master_key,
                version_id=version_id,
                select_bits=select_bits,
                use_normalized_embedding=bool(embedding_cfg.get("use_normalized_embedding", True)),
                template_source=template_source,
                confidence_source=confidence_source,
                confidence_norm=confidence_norm,
                confidence_power=confidence_power,
                shared_cache=shared_cache,
            )
            builder.distance_mode = distance_mode
            ctm = evaluate_ctm_one_space(
                grouped=grouped,
                builder=builder,
                version_id=version_id,
                revocation_version_id=revocation_version_id,
                master_key=chaos_master_key,
            )
            same = ctm["same_key"]
            unknown = ctm["unknown_key"]
            stolen = ctm["stolen_key"]
            revocation = ctm["revocation"]
            collector.append(
                {
                    "genuine_mean": float(same["positive"]["mean"]),
                    "impostor_mean": float(same["impostor"]["mean"]),
                    "gap": float(same["impostor"]["mean"] - same["positive"]["mean"]),
                    "eer": float(same["eer"]),
                    "unknown_key_eer": float(unknown["eer"]),
                    "unknown_key_auc": float(unknown["auc"]),
                    "stolen_key_eer": float(stolen["eer"]),
                    "stolen_key_auc": float(stolen["auc"]),
                    "revocation_unlinkability": float(revocation["unlinkability_score"]),
                }
            )
            if distance_mode == "confidence_hamming":
                selected_confidence_rows.append(collect_confidence_stats(builder, grouped, version_id))

    def avg(key: str, rows: list[dict[str, float]]) -> float:
        return float(mean([row[key] for row in rows]))

    def avg_conf(key: str) -> float:
        return float(mean([row[key] for row in selected_confidence_rows]))

    return {
        "ctm_selected_unweighted_genuine_mean": avg("genuine_mean", unweighted_rows),
        "ctm_selected_unweighted_impostor_mean": avg("impostor_mean", unweighted_rows),
        "ctm_selected_unweighted_gap": avg("gap", unweighted_rows),
        "ctm_selected_unweighted_eer": avg("eer", unweighted_rows),
        "ctm_selected_weighted_genuine_mean": avg("genuine_mean", weighted_rows),
        "ctm_selected_weighted_impostor_mean": avg("impostor_mean", weighted_rows),
        "ctm_selected_weighted_gap": avg("gap", weighted_rows),
        "ctm_selected_weighted_eer": avg("eer", weighted_rows),
        "unknown_key_eer": avg("unknown_key_eer", weighted_rows),
        "unknown_key_auc": avg("unknown_key_auc", weighted_rows),
        "stolen_key_eer": avg("stolen_key_eer", weighted_rows),
        "stolen_key_auc": avg("stolen_key_auc", weighted_rows),
        "revocation_unlinkability": avg("revocation_unlinkability", weighted_rows),
        "confidence_mean": avg_conf("confidence_mean"),
        "confidence_std": avg_conf("confidence_std"),
        "confidence_min": avg_conf("confidence_min"),
        "confidence_max": avg_conf("confidence_max"),
        "selected_confidence_mean": avg_conf("selected_confidence_mean"),
        "selected_confidence_std": avg_conf("selected_confidence_std"),
        "selected_confidence_top10_percent_mean": avg_conf("selected_confidence_top10_percent_mean"),
    }


def make_row(
    source: str,
    seed: int,
    checkpoint_path: Path,
    template_source: str,
    confidence_source: str,
    confidence_norm: str,
    G: int,
    confidence_power: float,
    num_ctm_seeds: int,
    num_users: int,
    num_records: int,
    num_genuine_pairs: int,
    num_impostor_pairs: int,
    full_metrics: dict[str, object],
    per_bit: dict[str, float | int],
    ctm_metrics: dict[str, float],
    notes: str,
) -> dict[str, object]:
    return {
        "source": source,
        "seed": int(seed),
        "checkpoint_path": str(checkpoint_path),
        "template_source": template_source,
        "confidence_source": confidence_source,
        "confidence_norm": confidence_norm,
        "G": int(G),
        "confidence_power": float(confidence_power),
        "num_ctm_seeds": int(num_ctm_seeds),
        "num_users": int(num_users),
        "num_records": int(num_records),
        "num_genuine_pairs": int(num_genuine_pairs),
        "num_impostor_pairs": int(num_impostor_pairs),
        "full1024_genuine_mean": float(full_metrics["genuine_mean"]),
        "full1024_impostor_mean": float(full_metrics["impostor_mean"]),
        "full1024_gap": float(full_metrics["gap_mean"]),
        "full1024_eer": float(full_metrics["eer"]),
        "genuine_p90": float(full_metrics["genuine_p90"]),
        "genuine_p95": float(full_metrics["genuine_p95"]),
        "genuine_max": float(full_metrics["genuine_max"]),
        "impostor_p1": float(full_metrics["impostor_p1"]),
        "impostor_p5": float(full_metrics["impostor_p5"]),
        "impostor_p10": float(full_metrics["impostor_p10"]),
        "eer_threshold": float(full_metrics["eer_threshold"]),
        "ctm_selected_unweighted_genuine_mean": float(ctm_metrics["ctm_selected_unweighted_genuine_mean"]),
        "ctm_selected_unweighted_impostor_mean": float(ctm_metrics["ctm_selected_unweighted_impostor_mean"]),
        "ctm_selected_unweighted_gap": float(ctm_metrics["ctm_selected_unweighted_gap"]),
        "ctm_selected_unweighted_eer": float(ctm_metrics["ctm_selected_unweighted_eer"]),
        "ctm_selected_weighted_genuine_mean": float(ctm_metrics["ctm_selected_weighted_genuine_mean"]),
        "ctm_selected_weighted_impostor_mean": float(ctm_metrics["ctm_selected_weighted_impostor_mean"]),
        "ctm_selected_weighted_gap": float(ctm_metrics["ctm_selected_weighted_gap"]),
        "ctm_selected_weighted_eer": float(ctm_metrics["ctm_selected_weighted_eer"]),
        "unknown_key_eer": float(ctm_metrics["unknown_key_eer"]),
        "unknown_key_auc": float(ctm_metrics["unknown_key_auc"]),
        "stolen_key_eer": float(ctm_metrics["stolen_key_eer"]),
        "stolen_key_auc": float(ctm_metrics["stolen_key_auc"]),
        "revocation_unlinkability": float(ctm_metrics["revocation_unlinkability"]),
        "confidence_mean": float(ctm_metrics["confidence_mean"]),
        "confidence_std": float(ctm_metrics["confidence_std"]),
        "confidence_min": float(ctm_metrics["confidence_min"]),
        "confidence_max": float(ctm_metrics["confidence_max"]),
        "selected_confidence_mean": float(ctm_metrics["selected_confidence_mean"]),
        "selected_confidence_std": float(ctm_metrics["selected_confidence_std"]),
        "selected_confidence_top10_percent_mean": float(ctm_metrics["selected_confidence_top10_percent_mean"]),
        "bit_positive_ratio": float(full_metrics["pos_ratio"]),
        "per_bit_variance_mean": float(full_metrics["per_bit_var"]),
        "bit_balance": float(full_metrics["bit_balance"]),
        "per_bit_flip_mean": float(per_bit["mean"]),
        "per_bit_flip_std": float(per_bit["std"]),
        "per_bit_flip_top10_percent_mean": float(per_bit["top10_percent_mean"]),
        "status": "ok",
        "notes": notes,
    }


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def comparison_delta(a: dict[str, float], b: dict[str, float]) -> float:
    return float(b["mean"] - a["mean"])


def source_decision_flags(
    source_agg: dict[str, dict[str, float]],
    raw_agg: dict[str, dict[str, float]],
    unit_agg: dict[str, dict[str, float]],
) -> dict[str, bool]:
    return {
        "better_than_unit_ctm_weighted": bool(
            source_agg["ctm_selected_weighted_eer"]["mean"] < unit_agg["ctm_selected_weighted_eer"]["mean"]
        ),
        "better_than_unit_stolen": bool(
            source_agg["stolen_key_eer"]["mean"] < unit_agg["stolen_key_eer"]["mean"]
        ),
        "better_than_unit_unknown": bool(
            source_agg["unknown_key_eer"]["mean"] <= unit_agg["unknown_key_eer"]["mean"]
        ),
        "better_than_unit_revocation": bool(
            source_agg["revocation_unlinkability"]["mean"] > unit_agg["revocation_unlinkability"]["mean"]
        ),
        "close_to_raw_ctm_weighted": bool(
            source_agg["ctm_selected_weighted_eer"]["mean"] <= raw_agg["ctm_selected_weighted_eer"]["mean"] + 0.01
        ),
        "close_to_raw_stolen": bool(
            source_agg["stolen_key_eer"]["mean"] <= raw_agg["stolen_key_eer"]["mean"] + 0.01
        ),
        "close_to_raw_unknown": bool(
            source_agg["unknown_key_eer"]["mean"] <= raw_agg["unknown_key_eer"]["mean"] + 0.001
        ),
        "close_to_raw_revocation": bool(
            source_agg["revocation_unlinkability"]["mean"] >= raw_agg["revocation_unlinkability"]["mean"] - 0.02
        ),
    }


def main() -> None:
    defaults = EvalConfig()
    G = 768
    confidence_power = 2.0
    num_ctm_seeds = 10
    seed_prefix = "stability"
    chaos_master_key = defaults.master_key
    ctm_master_key_base = f"{defaults.master_key}::ctm"
    version_id = defaults.version_id
    revocation_version_id = defaults.revocation_version_id
    max_records = defaults.max_records
    confidence_norm = "mean"
    device = None
    embeddings_path = DEFAULT_TEST_EMBEDDINGS

    sources = [
        ("raw_ctm_raw_conf", "raw_binary", "raw_abs"),
        ("kcnct_v53_unit_conf", "nct_binary", "unit"),
        ("kcnct_v53_quant_conf", "nct_binary", "quant_abs"),
        ("kcnct_v53_protected_conf", "nct_binary", "protected_abs"),
    ]

    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)
    num_records = int(len(records))
    num_users = int(len(grouped))

    raw_tail, raw_per_bit = build_full1024_metrics_raw(embeddings_path, max_records=max_records)
    raw_checkpoint = CHECKPOINTS[sorted(CHECKPOINTS)[0]]
    kcnct_full_cache: dict[int, tuple[dict[str, object], dict[str, float | int]]] = {}
    for seed, checkpoint in CHECKPOINTS.items():
        if not checkpoint.exists():
            raise FileNotFoundError(f"missing checkpoint for seed {seed}: {checkpoint}")
        kcnct_full_cache[seed] = build_full1024_metrics_kcnct(
            checkpoint=checkpoint,
            embeddings_path=embeddings_path,
            master_key=chaos_master_key,
            version_id=version_id,
            device=device,
            max_records=max_records,
        )

    rows: list[dict[str, object]] = []
    mismatch_notes: list[str] = []

    raw_model, raw_payload, raw_runtime_device = build_model_from_checkpoint(raw_checkpoint, device=device)
    raw_shared_metrics = evaluate_ctm_source(
        checkpoint=raw_checkpoint,
        model=raw_model,
        payload=raw_payload,
        runtime_device=raw_runtime_device,
        records=records,
        grouped=grouped,
        shared_cache={},
        template_source="raw_binary",
        confidence_source="raw_abs",
        confidence_norm=confidence_norm,
        select_bits=G,
        confidence_power=confidence_power,
        num_ctm_seeds=num_ctm_seeds,
        seed_prefix=seed_prefix,
        chaos_master_key=chaos_master_key,
        ctm_master_key_base=ctm_master_key_base,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
    )

    for seed, checkpoint in CHECKPOINTS.items():
        kcnct_tail, kcnct_per_bit = kcnct_full_cache[seed]
        model, payload, runtime_device = build_model_from_checkpoint(checkpoint, device=device)
        shared_cache: dict[tuple[str, str, str, str, str], object] = {}
        for source, template_source, confidence_source in sources:
            full_metrics = raw_tail if template_source == "raw_binary" else kcnct_tail
            per_bit = raw_per_bit if template_source == "raw_binary" else kcnct_per_bit
            notes = ""
            if source == "raw_ctm_raw_conf":
                ctm_metrics = raw_shared_metrics
                notes = "raw_binary template with abs(raw embedding) confidence."
            else:
                ctm_metrics = evaluate_ctm_source(
                    checkpoint=checkpoint,
                    model=model,
                    payload=payload,
                    runtime_device=runtime_device,
                    records=records,
                    grouped=grouped,
                    shared_cache=shared_cache,
                    template_source=template_source,
                    confidence_source=confidence_source,
                    confidence_norm=confidence_norm,
                    select_bits=G,
                    confidence_power=confidence_power,
                    num_ctm_seeds=num_ctm_seeds,
                    seed_prefix=seed_prefix,
                    chaos_master_key=chaos_master_key,
                    ctm_master_key_base=ctm_master_key_base,
                    version_id=version_id,
                    revocation_version_id=revocation_version_id,
                )
                notes = (
                    "v5.3 quant binary template with "
                    + {
                        "unit": "unit confidence.",
                        "quant_abs": "abs(quant_logits) confidence.",
                        "protected_abs": "abs(protected_embedding) confidence.",
                    }[confidence_source]
                )
            rows.append(
                make_row(
                    source=source,
                    seed=seed,
                    checkpoint_path=checkpoint,
                    template_source=template_source,
                    confidence_source=confidence_source,
                    confidence_norm=confidence_norm,
                    G=G,
                    confidence_power=confidence_power,
                    num_ctm_seeds=num_ctm_seeds,
                    num_users=num_users,
                    num_records=num_records,
                    num_genuine_pairs=int(full_metrics["num_genuine_pairs"]),
                    num_impostor_pairs=int(full_metrics["num_impostor_pairs"]),
                    full_metrics=full_metrics,
                    per_bit=per_bit,
                    ctm_metrics=ctm_metrics,
                    notes=notes,
                )
            )

    write_csv(rows, REPORT_CSV)

    by_source: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_source.setdefault(str(row["source"]), []).append(row)

    for name, expected in KNOWN_RAW.items():
        actual = aggregate_metric(by_source["raw_ctm_raw_conf"], name)["mean"]
        note = check_close(f"raw_ctm_raw_conf::{name}", actual, expected, tol=0.01)
        if note:
            mismatch_notes.append(note)

    for name, expected in KNOWN_UNIT.items():
        actual = aggregate_metric(by_source["kcnct_v53_unit_conf"], name)["mean"]
        note = check_close(f"kcnct_v53_unit_conf::{name}", actual, expected, tol=0.01)
        if note:
            mismatch_notes.append(note)

    unit_rows = by_source["kcnct_v53_unit_conf"]
    for row in unit_rows:
        if abs(float(row["ctm_selected_unweighted_eer"]) - float(row["ctm_selected_weighted_eer"])) > 1e-6:
            mismatch_notes.append(
                f"unit_conf weighted/unweighted mismatch at seed {row['seed']}: "
                f"{row['ctm_selected_unweighted_eer']} vs {row['ctm_selected_weighted_eer']}"
            )
    for source_name in ("kcnct_v53_quant_conf", "kcnct_v53_protected_conf"):
        changed = False
        for row in by_source[source_name]:
            if abs(float(row["ctm_selected_unweighted_eer"]) - float(row["ctm_selected_weighted_eer"])) > 1e-6:
                changed = True
        if not changed:
            mismatch_notes.append(f"{source_name} weighted metrics did not differ from unweighted; confidence may not be connected")

    aggregates: dict[str, dict[str, object]] = {}
    for source_name, source_rows in by_source.items():
        aggregates[source_name] = {
            "rows": source_rows,
            "aggregate": {
                "full1024_eer": aggregate_metric(source_rows, "full1024_eer"),
                "ctm_selected_weighted_eer": aggregate_metric(source_rows, "ctm_selected_weighted_eer"),
                "unknown_key_eer": aggregate_metric(source_rows, "unknown_key_eer"),
                "stolen_key_eer": aggregate_metric(source_rows, "stolen_key_eer"),
                "revocation_unlinkability": aggregate_metric(source_rows, "revocation_unlinkability"),
                "ctm_selected_weighted_gap": aggregate_metric(source_rows, "ctm_selected_weighted_gap"),
                "confidence_mean": aggregate_metric(source_rows, "confidence_mean"),
                "confidence_std": aggregate_metric(source_rows, "confidence_std"),
            },
        }

    raw_agg = aggregates["raw_ctm_raw_conf"]["aggregate"]
    unit_agg = aggregates["kcnct_v53_unit_conf"]["aggregate"]
    comparison: dict[str, dict[str, float]] = {}
    decision_flags: dict[str, object] = {}
    keep_kcnct_recommended = False

    for source_name in ("kcnct_v53_quant_conf", "kcnct_v53_protected_conf"):
        agg = aggregates[source_name]["aggregate"]
        comparison[source_name] = {
            "delta_ctm_weighted_eer_vs_raw": comparison_delta(raw_agg["ctm_selected_weighted_eer"], agg["ctm_selected_weighted_eer"]),
            "delta_stolen_key_eer_vs_raw": comparison_delta(raw_agg["stolen_key_eer"], agg["stolen_key_eer"]),
            "delta_unknown_key_eer_vs_raw": comparison_delta(raw_agg["unknown_key_eer"], agg["unknown_key_eer"]),
            "delta_revocation_unlinkability_vs_raw": float(
                agg["revocation_unlinkability"]["mean"] - raw_agg["revocation_unlinkability"]["mean"]
            ),
            "improvement_vs_unit_ctm_weighted_eer": float(
                unit_agg["ctm_selected_weighted_eer"]["mean"] - agg["ctm_selected_weighted_eer"]["mean"]
            ),
            "improvement_vs_unit_stolen_key_eer": float(
                unit_agg["stolen_key_eer"]["mean"] - agg["stolen_key_eer"]["mean"]
            ),
            "improvement_vs_unit_unknown_key_eer": float(
                unit_agg["unknown_key_eer"]["mean"] - agg["unknown_key_eer"]["mean"]
            ),
            "improvement_vs_unit_revocation_unlinkability": float(
                agg["revocation_unlinkability"]["mean"] - unit_agg["revocation_unlinkability"]["mean"]
            ),
        }
        flags = source_decision_flags(agg, raw_agg, unit_agg)
        decision_flags[source_name] = flags
        if (
            (flags["better_than_unit_ctm_weighted"] or flags["better_than_unit_stolen"])
            and (flags["close_to_raw_ctm_weighted"] or flags["close_to_raw_stolen"])
            and flags["close_to_raw_unknown"]
            and flags["close_to_raw_revocation"]
        ):
            keep_kcnct_recommended = True

    decision_flags["keep_kcnct_recommended"] = bool(keep_kcnct_recommended and not mismatch_notes)

    output = {
        "config": {
            "embeddings_path": str(embeddings_path),
            "G": G,
            "confidence_power": confidence_power,
            "confidence_norm": confidence_norm,
            "num_ctm_seeds": num_ctm_seeds,
            "seed_prefix": seed_prefix,
            "chaos_master_key": chaos_master_key,
            "ctm_master_key_base": ctm_master_key_base,
            "version_id": version_id,
            "revocation_version_id": revocation_version_id,
            "checkpoints": {str(seed): str(path) for seed, path in CHECKPOINTS.items()},
            "protocol_consistency_note": "All sources use identical grouped records, CTM seed sweep, G, confidence power, version IDs, selected-bit protocol, and unknown/stolen/revocation evaluator. Only template/confidence source differs.",
            "soft_conf_note": "Optional tanh soft confidence was not added in this first alignment pass.",
        },
        "sources": aggregates,
        "comparison": comparison,
        "decision_flags": decision_flags,
        "mismatch_notes": mismatch_notes,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    print(f"csv : {REPORT_CSV}")
    print(f"json: {REPORT_JSON}")
    if mismatch_notes:
        print("mismatch diagnostics:")
        for note in mismatch_notes:
            print(f"  - {note}")
    else:
        print("reproduction and confidence checks passed")


if __name__ == "__main__":
    main()
