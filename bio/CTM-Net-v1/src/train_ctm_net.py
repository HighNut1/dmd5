"""Training and checkpoint evaluation for CTM-Net-v1 E1/E2/E3.

All writes from this module are restricted to CTM-Net-v1's configured
``write_root``. Old project directories are used as read-only sources.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

from .ctm_losses import CTMNativeLoss
from .ctm_native_head import build_hash_head
from .ctm_selector import build_selector, load_selected_bits_from_audit
from .eval_frozen_d4 import (
    VERSION_ID,
    build_reliability_from_profile,
    ctm_master_key,
    group_by_user,
    profile_cache_from_config,
    select_confidence_chaos_bits,
    selected_weighted_distance,
)
from .eval_full1024 import allpair_distances, protocol_distances, roc_metrics, summarize
from .model_loader import (
    R0FingerprintDataset,
    _load_old_resnet34_module,
    build_r0_datasets,
    checkpoint_from_audit_or_config,
    infer_hash_bit,
    infer_num_classes,
    resolve_path,
    sha256_file,
)
from .pair_sampler import CTMPairSampler
from .rab_hardpair_loader import discover_and_load_hardpair_bank
from .reporting import ensure_within_write_root, utc_now_iso, write_csv_rows, write_json_report


EXPERIMENT_R0 = "R0_replay"
EXPERIMENT_E1 = "E1_head_only_fixed_selector"
EXPERIMENT_E2 = "E2_layer4_head_fixed_selector"
EXPERIMENT_E3_10 = "E3_rab_hardpairs_10"
EXPERIMENT_E3_20 = "E3_rab_hardpairs_20"
ALLOWED_EXPERIMENTS = {EXPERIMENT_R0, EXPERIMENT_E1, EXPERIMENT_E2, EXPERIMENT_E3_10, EXPERIMENT_E3_20}

SECURITY_MODE_REUSED = "reused_final_d4_anchor"
SECURITY_MODE_UNAVAILABLE = "unavailable"

FULL1024_FIELDS = [
    "experiment",
    "profile",
    "source",
    "checkpoint",
    "genuine_mean",
    "impostor_mean",
    "gap",
    "EER",
    "AUC",
    "threshold",
    "genuine_p90",
    "genuine_p95",
    "impostor_p5",
    "impostor_p10",
    "num_genuine",
    "num_impostor",
    "allpairs_eer",
    "allpairs_auc",
    "allpairs_genuine_p95",
    "allpairs_impostor_p5",
    "overlap_proxy",
]

FROZEN_FIELDS = [
    "experiment",
    "profile",
    "source",
    "checkpoint",
    "selected_mask_source",
    "threshold_source",
    "stolen_key_eer",
    "threshold",
    "AUC",
    "genuine_mean",
    "impostor_mean",
    "gap",
    "FA_count",
    "FR_count",
    "corrected_FA_count",
    "corrected_FR_count",
    "new_FA_count",
    "new_FR_count",
    "correction_fields_source",
    "num_replay_seeds",
    "seed_prefix",
    "G",
    "eta",
    "order",
    "burn_in",
    "source_baseline_eer",
    "source_baseline_file",
]

SECURITY_FIELDS = [
    "experiment",
    "profile",
    "source",
    "checkpoint",
    "security_eval_available",
    "security_eval_mode",
    "unknown_key_eer",
    "revocation",
    "cross_version_distance",
    "deploy_candidate_allowed_by_security",
    "note",
]

DRIFT_FIELDS = [
    "experiment",
    "profile",
    "source",
    "checkpoint",
    "bit_balance",
    "selected_bit_balance",
    "selected_bit_balance_source",
    "near_zero_ratio",
    "near_zero_threshold",
    "full1024_distance_baseline",
    "full1024_impostor_distance_baseline",
    "selected_distance_baseline",
    "selected_impostor_distance_baseline",
    "full1024_distance_drift",
    "selected_distance_drift",
    "bit_flip_vs_R0",
    "selected_bit_flip_vs_R0",
]

TRACE_FIELDS = [
    "experiment",
    "profile",
    "checkpoint",
    "step",
    "epoch",
    "frozen_d4_eer",
    "full1024_eer",
    "allpairs_eer",
    "overlap_proxy",
    "unknown_key_eer",
    "revocation",
    "security_eval_available",
    "security_eval_mode",
    "bit_flip_vs_R0",
    "selected_bit_flip_vs_R0",
    "new_FA_count",
    "corrected_FA_count",
    "guarded_score",
    "diagnostic_guarded_score",
    "minimum_pass",
    "deploy_candidate",
    "diagnostic_candidate",
    "invalid_candidate",
    "unavailable_metrics",
    "source",
]

TRAINING_FIELDS = [
    "experiment",
    "profile",
    "epoch",
    "step",
    "checkpoint",
    "loss_total",
    "loss_cls",
    "loss_binary",
    "loss_balance",
    "loss_selected_genuine",
    "loss_selected_impostor",
    "loss_soft_hamming",
    "loss_full_guard",
    "loss_bank_decor",
    "lr_head",
    "lr_layer4",
    "source",
]

FA_FR_FIELDS = [
    "experiment",
    "profile",
    "checkpoint",
    "pair_type",
    "corrected_FA_count",
    "new_FA_count",
    "corrected_FR_count",
    "new_FR_count",
    "net_error_change",
    "source",
]

RAB_EFFECT_FIELDS = [
    "experiment",
    "profile",
    "checkpoint",
    "hardpair_type",
    "pair_count",
    "baseline_distance_mean",
    "new_distance_mean",
    "movement_mean",
    "desired_direction",
    "improved_count",
    "worsened_count",
    "available",
    "source",
]

SUMMARY_FIELDS = [
    "experiment",
    "profile",
    "checkpoint",
    "status",
    "actually_trained",
    "actually_evaluated",
    "frozen_d4_eer",
    "full1024_eer",
    "allpairs_eer",
    "overlap_proxy",
    "unknown_key_eer",
    "revocation",
    "security_eval_mode",
    "bit_flip_vs_R0",
    "selected_bit_flip_vs_R0",
    "minimum_pass",
    "deploy_candidate",
    "diagnostic_candidate",
    "invalid_candidate",
    "guarded_score",
    "source",
]


class CTMNetModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, images: torch.Tensor, beta: float = 31.0) -> Dict[str, Any]:
        features = self.backbone(images)
        features = features.view(features.size(0), -1)
        return self.head(features, beta=beta)


class IndexedDataset(Dataset):
    def __init__(self, base: R0FingerprintDataset, indices: Optional[Sequence[int]] = None) -> None:
        self.base = base
        self.indices = list(indices) if indices is not None else list(range(len(base)))
        self.labels = [self._label_for_base_index(idx) for idx in self.indices]
        self.transform = base.transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        base_index = self.indices[index]
        item = dict(self.base[base_index])
        item["dataset_index"] = int(base_index)
        return item

    def _label_for_base_index(self, base_index: int) -> int:
        path = self.base.image_paths[base_index]
        user_id = path.stem.split("_")[0]
        return int(self.base.id_to_label[user_id])


class BalancedIdentityBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        labels: Sequence[int],
        batch_size: int,
        identities_per_batch: int,
        samples_per_identity: int,
        num_batches: int,
        seed: int,
    ) -> None:
        self.labels = [int(x) for x in labels]
        self.batch_size = int(batch_size)
        self.identities_per_batch = max(1, int(identities_per_batch))
        self.samples_per_identity = max(1, int(samples_per_identity))
        self.num_batches = max(1, int(num_batches))
        self.rng = random.Random(int(seed))
        self.by_label: Dict[int, List[int]] = defaultdict(list)
        for idx, label in enumerate(self.labels):
            self.by_label[label].append(idx)
        self.label_values = sorted(self.by_label)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.num_batches):
            if len(self.label_values) >= self.identities_per_batch:
                chosen_labels = self.rng.sample(self.label_values, self.identities_per_batch)
            else:
                chosen_labels = [self.rng.choice(self.label_values) for _ in range(self.identities_per_batch)]
            batch: List[int] = []
            for label in chosen_labels:
                pool = self.by_label[label]
                if len(pool) >= self.samples_per_identity:
                    batch.extend(self.rng.sample(pool, self.samples_per_identity))
                else:
                    batch.extend(self.rng.choice(pool) for _ in range(self.samples_per_identity))
            while len(batch) < self.batch_size:
                label = self.rng.choice(self.label_values)
                batch.append(self.rng.choice(self.by_label[label]))
            yield batch[: self.batch_size]


def run_train_e1_quick(config: Dict[str, Any]) -> Path:
    rows = train_experiments(config, [EXPERIMENT_E1], profile="quick")
    payload = {
        "source": "CTM-Net-v1 train_e1_quick",
        "experiment": EXPERIMENT_E1,
        "profile": "quick",
        "actually_trained": True,
        "actually_evaluated": True,
        "checkpoint_trace_rows": rows,
    }
    return write_json_report(payload, Path(config["write_root"]) / "results" / "train_e1_quick_report.json", Path(config["write_root"]))


def run_train_e1_e2(config: Dict[str, Any]) -> Path:
    rows = train_experiments(config, [EXPERIMENT_E1, EXPERIMENT_E2], profile="default")
    payload = {
        "source": "CTM-Net-v1 train_e1_e2",
        "experiment": "E1_E2_fixed_selector",
        "profile": "default",
        "actually_trained": True,
        "actually_evaluated": True,
        "checkpoint_trace_rows": rows,
    }
    return write_json_report(payload, Path(config["write_root"]) / "results" / "train_e1_e2_report.json", Path(config["write_root"]))


def run_train_e3_rab(config: Dict[str, Any]) -> Path:
    write_root = Path(config["write_root"]).resolve()
    bank, bank_fallback = discover_and_load_hardpair_bank(config)
    if not bank.get("available"):
        row = {
            "experiment": EXPERIMENT_E3_10,
            "profile": "default",
            "checkpoint": None,
            "hardpair_type": "all",
            "pair_count": 0,
            "baseline_distance_mean": None,
            "new_distance_mean": None,
            "movement_mean": None,
            "desired_direction": None,
            "improved_count": None,
            "worsened_count": None,
            "available": False,
            "source": "hardpair_bank_unavailable",
        }
        upsert_csv(write_root / "results" / "rab_hardpair_effect.csv", [row], write_root, ["experiment", "profile", "checkpoint", "hardpair_type"], RAB_EFFECT_FIELDS)
        update_skipped_e3_summary(config, bank_fallback)
        payload = {
            "source": "CTM-Net-v1 train_e3_rab",
            "profile": "default",
            "hardpair_bank_available": False,
            "actually_trained": False,
            "actually_evaluated": False,
            "fallback_log": bank_fallback,
        }
        return write_json_report(payload, write_root / "results" / "train_e3_rab_report.json", write_root)
    rows = train_experiments(config, [EXPERIMENT_E3_10, EXPERIMENT_E3_20], profile="default", hardpair_bank=bank)
    payload = {
        "source": "CTM-Net-v1 train_e3_rab",
        "profile": "default",
        "hardpair_bank_available": True,
        "hardpair_bank_source": bank.get("source"),
        "actually_trained": True,
        "actually_evaluated": True,
        "fallback_log": bank_fallback,
        "checkpoint_trace_rows": rows,
    }
    return write_json_report(payload, write_root / "results" / "train_e3_rab_report.json", write_root)


def run_summarize(config: Dict[str, Any]) -> Path:
    write_root = Path(config["write_root"]).resolve()
    ensure_result_anchors(config)
    trace_rows = read_csv_rows(write_root / "results" / "checkpoint_trace_eval.csv")
    summary_rows = read_csv_rows(write_root / "results" / "experiment_summary.csv")
    default_candidates = [
        row
        for row in trace_rows
        if row.get("profile") == "default"
        and row.get("experiment") in {EXPERIMENT_E1, EXPERIMENT_E2, EXPERIMENT_E3_10, EXPERIMENT_E3_20}
        and str(row.get("invalid_candidate")).lower() not in {"true", "1"}
        and safe_float(row.get("frozen_d4_eer")) is not None
    ]
    best = min(default_candidates, key=lambda row: safe_float(row.get("frozen_d4_eer")) or float("inf")) if default_candidates else None
    anchor = read_r0_anchor(config)
    baseline_eer = float(anchor.get("baseline_eer", config.get("r0_replay", {}).get("baseline_eer", 0.07289326765188835)))
    trained_defaults = [
        row for row in trace_rows if row.get("profile") == "default" and row.get("experiment") in {EXPERIMENT_E1, EXPERIMENT_E2, EXPERIMENT_E3_10, EXPERIMENT_E3_20}
    ]
    e1e2 = [row for row in trained_defaults if row.get("experiment") in {EXPERIMENT_E1, EXPERIMENT_E2}]
    e3 = [row for row in trained_defaults if row.get("experiment") in {EXPERIMENT_E3_10, EXPERIMENT_E3_20}]
    e1e2_improved = any((safe_float(row.get("frozen_d4_eer")) or 1.0) < baseline_eer for row in e1e2)
    all_experiment_improved = any((safe_float(row.get("frozen_d4_eer")) or 1.0) < baseline_eer for row in trained_defaults)
    e3_best = min(e3, key=lambda row: safe_float(row.get("frozen_d4_eer")) or float("inf")) if e3 else None
    e2_best = min(
        [row for row in e1e2 if row.get("experiment") == EXPERIMENT_E2],
        key=lambda row: safe_float(row.get("frozen_d4_eer")) or float("inf"),
        default=None,
    )
    e3_better_than_e2 = bool(
        e3_best
        and e2_best
        and safe_float(e3_best.get("frozen_d4_eer")) is not None
        and safe_float(e2_best.get("frozen_d4_eer")) is not None
        and float(safe_float(e3_best.get("frozen_d4_eer"))) < float(safe_float(e2_best.get("frozen_d4_eer")))
    )
    rab_effect_rows = read_csv_rows(write_root / "results" / "rab_hardpair_effect.csv")
    rab_available = any(str(row.get("available")).lower() == "true" for row in rab_effect_rows)
    best_payload = candidate_payload_from_trace(best) if best else empty_candidate_payload(anchor)
    decision = {
        "source": "CTM-Net-v1 summarize",
        "baseline_eer": baseline_eer,
        "r0_replay_eer": anchor.get("r0_replay_eer"),
        "r0_replay_valid": bool(anchor.get("r0_replay_valid")),
        "best_experiment": best_payload.get("experiment"),
        "best_checkpoint": best_payload.get("checkpoint"),
        "best_frozen_d4_eer": best_payload.get("frozen_d4_eer"),
        "best_full1024_eer": best_payload.get("full1024_eer"),
        "unknown_key_eer": best_payload.get("unknown_key_eer"),
        "revocation": best_payload.get("revocation"),
        "security_eval_available": best_payload.get("security_eval_available"),
        "security_eval_mode": best_payload.get("security_eval_mode"),
        "allpairs_eer": best_payload.get("allpairs_eer"),
        "overlap_proxy": best_payload.get("overlap_proxy"),
        "bit_flip_vs_R0": best_payload.get("bit_flip_vs_R0"),
        "selected_bit_flip_vs_R0": best_payload.get("selected_bit_flip_vs_R0"),
        "corrected_FA_count": best_payload.get("corrected_FA_count"),
        "new_FA_count": best_payload.get("new_FA_count"),
        "deploy_candidate": bool(best_payload.get("deploy_candidate")),
        "strong_candidate": bool(
            best_payload.get("deploy_candidate")
            and safe_float(best_payload.get("frozen_d4_eer")) is not None
            and float(safe_float(best_payload.get("frozen_d4_eer"))) <= 0.0705
        ),
        "diagnostic_candidate": bool(best_payload.get("diagnostic_candidate")),
        "invalid_candidate": bool(best_payload.get("invalid_candidate")),
        "recommend_ctm_net_v2_multikey": any(str(row.get("deploy_candidate")).lower() == "true" for row in e1e2),
        "recommend_spatial_attention": bool(
            e2_best
            and safe_float(e2_best.get("frozen_d4_eer")) is not None
            and float(safe_float(e2_best.get("frozen_d4_eer"))) < baseline_eer
            and str(e2_best.get("minimum_pass")).lower() != "true"
        ),
        "recommend_rab_hardpair_distillation": bool(rab_available and e3_better_than_e2),
        "recommend_stop_ctm_net": bool(trained_defaults and not all_experiment_improved),
        "stop_reason": None if all_experiment_improved else "No E1/E2/E3 default checkpoint improved over the source baseline." if trained_defaults else "No default E1/E2/E3 checkpoint trace available.",
        "unavailable_metrics": best_payload.get("unavailable_metrics", []),
        "fallback_log": collect_fallback_logs(config),
        "security_anchor_limitation": "unknown/revocation metrics for E1/E2/E3 use reused_final_d4_anchor and are not checkpoint-specific.",
        "implemented": [
            "E1 head-only fixed selector training",
            "E2 layer4+head fixed selector training",
            "E3 RAB hardpair 10/20 ablation when hardpair bank is available",
            "per-checkpoint frozen D4/full1024/allpairs/overlap/drift/security-anchor evaluation",
        ],
        "actually_trained": sorted({row.get("experiment") for row in trained_defaults}),
        "actually_evaluated": sorted({row.get("experiment") for row in trace_rows}),
        "unavailable": best_payload.get("unavailable_metrics", []),
    }
    write_json_report(best_payload, write_root / "results" / "best_ctm_net_v1_candidate.json", write_root)
    write_json_report(decision, write_root / "results" / "ctm_net_v1_decision_report.json", write_root)
    write_json_report(
        {
            "source": "CTM-Net-v1 summarize",
            "rows": summary_rows,
            "decision": decision,
        },
        write_root / "results" / "experiment_summary.json",
        write_root,
    )
    write_final_markdown_report(config, decision, summary_rows, trace_rows, rab_effect_rows)
    return write_root / "results" / "ctm_net_v1_decision_report.json"


def train_experiments(
    config: Dict[str, Any],
    experiments: Sequence[str],
    profile: str,
    hardpair_bank: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    write_root = Path(config["write_root"]).resolve()
    ensure_result_anchors(config)
    selected_bits, selected_source = load_fixed_selected_bits(config)
    trace_rows: List[Dict[str, Any]] = []
    for experiment in experiments:
        if experiment not in ALLOWED_EXPERIMENTS or experiment == EXPERIMENT_R0:
            raise ValueError(f"Unsupported training experiment: {experiment}")
        exp_rows = train_one_experiment(config, experiment, profile, selected_bits, selected_source, hardpair_bank)
        trace_rows.extend(exp_rows)
    return trace_rows


def train_one_experiment(
    config: Dict[str, Any],
    experiment: str,
    profile: str,
    selected_bits: Sequence[int],
    selected_source: str,
    hardpair_bank: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    write_root = Path(config["write_root"]).resolve()
    fallback_log: List[str] = []
    seed = int(config.get("training", {}).get("seed", 42)) + _experiment_seed_offset(experiment)
    set_global_seed(seed)
    device = torch.device(config.get("training", {}).get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_dataset, test_dataset = build_train_eval_datasets(config, profile, fallback_log)
    train_cfg = experiment_train_config(config, experiment, profile)
    max_steps = int(train_cfg["max_steps"])
    batch_size = int(train_cfg["batch_size"])
    identities = int(train_cfg["identities_per_batch"])
    samples_per_identity = int(train_cfg["samples_per_identity"])
    sampler = BalancedIdentityBatchSampler(
        train_dataset.labels,
        batch_size=batch_size,
        identities_per_batch=identities,
        samples_per_identity=samples_per_identity,
        num_batches=max_steps,
        seed=seed,
    )
    loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    init_checkpoint = None
    if experiment in {EXPERIMENT_E3_10, EXPERIMENT_E3_20}:
        init_checkpoint = best_or_last_checkpoint(config, EXPERIMENT_E2, profile="default")
        if init_checkpoint is None:
            fallback_log.append("E3 requested E2 initialization but no E2 checkpoint was found; falling back to R0 initialization.")
    model, model_info = build_ctm_model(config, device, fallback_log, init_checkpoint=init_checkpoint)
    apply_freeze_policy(model, experiment)
    model.to(device)
    selector = build_selector(
        {
            "selector_type": "fixed_final_d4_selector",
            "hash_bits": int(config.get("model", {}).get("hash_bits", 1024)),
            "top_k": len(selected_bits),
        },
        selected_indices=selected_bits,
    ).to(device)
    loss_cfg = dict(config.get("loss", {}))
    target_info = compute_r0_training_targets(config, selected_bits, fallback_log)
    if target_info.get("positive_target") is not None:
        loss_cfg["positive_target"] = target_info["positive_target"]
    if target_info.get("negative_target") is not None:
        loss_cfg["negative_target"] = target_info["negative_target"]
    criterion = CTMNativeLoss(loss_cfg)
    pair_cfg = dict(config.get("pair_sampler", {}))
    pair_cfg["ablation"] = experiment_ablation(experiment)
    pair_sampler = CTMPairSampler(pair_cfg)
    optimizer = build_optimizer(model, experiment, train_cfg)
    r0_train_embeddings = load_r0_train_embeddings(config, fallback_log)
    rab_records = flatten_hardpair_records(hardpair_bank) if experiment in {EXPERIMENT_E3_10, EXPERIMENT_E3_20} else []
    rab_rng = random.Random(seed + 7000)

    training_rows: List[Dict[str, Any]] = []
    step = 0
    beta = float(train_cfg.get("beta", config.get("r0_replay", {}).get("eval_beta", 31.0)))
    for batch in loader:
        step += 1
        set_training_mode(model, experiment)
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        dataset_indices = batch["dataset_index"].long()
        outputs = model(images, beta=beta)
        selector_outputs = selector(outputs["soft_binary"], outputs["hard_binary"])
        pair_batch = pair_sampler.sample_pairs(
            labels=labels.detach().cpu(),
            batch_size=int(train_cfg.get("pair_batch_size", batch_size)),
            embeddings=outputs["soft_binary"].detach(),
            hardpair_bank=hardpair_bank if experiment in {EXPERIMENT_E3_10, EXPERIMENT_E3_20} else {"available": False},
        )
        attach_r0_full_distances(pair_batch, r0_train_embeddings, dataset_indices)
        loss_out = criterion(outputs, labels=labels, selector_outputs=selector_outputs, pair_batch=pair_batch)
        total_loss = loss_out["total_loss"]
        rab_aux_loss = None
        if rab_records:
            rab_aux_loss = compute_rab_aux_loss(
                model,
                selector,
                rab_records,
                train_dataset.transform,
                device,
                beta=beta,
                rng=rab_rng,
                max_pairs=int(pair_batch["counts_requested"].get("rab_hardpair", 0)),
            )
            if rab_aux_loss is not None:
                total_loss = total_loss + float(loss_cfg.get("lambda_soft_hamming", 0.1)) * rab_aux_loss
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_clip = float(train_cfg.get("grad_clip_norm", 5.0))
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
        optimizer.step()

        components = loss_out.get("components", {})
        weighted = loss_out.get("weighted_components", {})
        soft_hamming = tensor_to_float(components.get("soft_hamming_tail"))
        if rab_aux_loss is not None:
            soft_hamming = (soft_hamming or 0.0) + tensor_to_float(rab_aux_loss)
        training_rows.append(
            {
                "experiment": experiment,
                "profile": profile,
                "epoch": float(step) / max(float(len(loader)), 1.0),
                "step": step,
                "checkpoint": None,
                "loss_total": tensor_to_float(total_loss),
                "loss_cls": tensor_to_float(components.get("cls")),
                "loss_binary": tensor_to_float(components.get("binary_approx")),
                "loss_balance": tensor_to_float(components.get("bit_balance")),
                "loss_selected_genuine": tensor_to_float(components.get("selected_genuine")),
                "loss_selected_impostor": tensor_to_float(components.get("selected_impostor")),
                "loss_soft_hamming": soft_hamming,
                "loss_full_guard": tensor_to_float(components.get("full1024_guard")),
                "loss_bank_decor": tensor_to_float(components.get("bank_decorrelation")),
                "lr_head": float(train_cfg.get("lr_head", 0.0)),
                "lr_layer4": float(train_cfg.get("lr_layer4", 0.0)),
                "source": f"real_training:{experiment}:{profile}",
            }
        )
        if step >= max_steps:
            break

    checkpoint_path = save_checkpoint(
        config,
        model,
        experiment,
        profile,
        step=step,
        epoch=float(step) / max(float(len(loader)), 1.0),
        model_info=model_info,
        train_cfg=train_cfg,
        selected_bits_source=selected_source,
        fallback_log=fallback_log,
    )
    for row in training_rows:
        row["checkpoint"] = str(checkpoint_path)
    upsert_csv(write_root / "results" / "training_curves.csv", training_rows, write_root, ["experiment", "profile", "step", "checkpoint"], TRAINING_FIELDS)

    eval_rows = evaluate_checkpoint(
        config=config,
        experiment=experiment,
        profile=profile,
        checkpoint_path=checkpoint_path,
        selected_bits=selected_bits,
        step=step,
        epoch=float(step) / max(float(len(loader)), 1.0),
        hardpair_bank=hardpair_bank if experiment in {EXPERIMENT_E3_10, EXPERIMENT_E3_20} else None,
        fallback_log=fallback_log,
    )
    save_best_aliases(config, checkpoint_path, experiment, profile, eval_rows["trace"])
    return [eval_rows["trace"]]


def build_ctm_model(
    config: Dict[str, Any],
    device: torch.device,
    fallback_log: List[str],
    init_checkpoint: Optional[Path] = None,
) -> Tuple[CTMNetModel, Dict[str, Any]]:
    project_root = Path(config["project_root"]).resolve()
    r0_checkpoint = checkpoint_from_audit_or_config(config, fallback_log)
    if r0_checkpoint is None:
        raise FileNotFoundError("Cannot build CTM model without the R0 checkpoint anchor.")
    module = _load_old_resnet34_module(project_root)
    raw = torch.load(r0_checkpoint, map_location="cpu")
    state_dict = raw.get("model_state_dict", raw)
    hash_bits = infer_hash_bit(raw, fallback=int(config.get("model", {}).get("hash_bits", 1024)))
    num_classes = infer_num_classes(raw, fallback=100)
    old_model = module.FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bits, pretrained=False)
    missing, unexpected = old_model.load_state_dict(state_dict, strict=False)
    if missing:
        fallback_log.append(f"R0 checkpoint backbone/head load missing keys: {missing}")
    if unexpected:
        fallback_log.append(f"R0 checkpoint backbone/head load unexpected keys: {unexpected}")
    head_cfg = training_head_config(config, num_classes=num_classes, hash_bits=hash_bits)
    head = build_hash_head(head_cfg)
    model = CTMNetModel(old_model.backbone, head)
    initialize_h1_from_r0(model.head, state_dict, fallback_log)
    init_source = str(r0_checkpoint)
    if init_checkpoint is not None and init_checkpoint.exists():
        payload = torch.load(init_checkpoint, map_location="cpu")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        init_source = str(init_checkpoint)
    model.to(device)
    return model, {
        "source": init_source,
        "r0_checkpoint": str(r0_checkpoint),
        "r0_checkpoint_sha256": sha256_file(r0_checkpoint),
        "init_checkpoint": init_source,
        "hash_bits": int(hash_bits),
        "num_classes": int(num_classes),
        "head_config": head_cfg,
    }


def training_head_config(config: Dict[str, Any], num_classes: int, hash_bits: int) -> Dict[str, Any]:
    cfg = dict(config.get("head", {}).get("h1", {}))
    cfg.update(
        {
            "variant": "ctm_native_bank_head",
            "in_features": 512,
            "hash_bits": int(hash_bits),
            "num_classes": int(num_classes),
            "projection_dim": int(config.get("training", {}).get("projection_dim", 512)),
            "use_layernorm": bool(config.get("training", {}).get("use_layernorm", False)),
            "projection_activation": str(config.get("training", {}).get("projection_activation", "identity")),
        }
    )
    return cfg


def initialize_h1_from_r0(head: nn.Module, state_dict: Mapping[str, torch.Tensor], fallback_log: List[str]) -> None:
    with torch.no_grad():
        projection = getattr(head, "shared_projection", None)
        if projection is not None and len(projection) > 0 and isinstance(projection[0], nn.Linear):
            linear = projection[0]
            linear.weight.zero_()
            diag = min(linear.weight.shape[0], linear.weight.shape[1])
            linear.weight[:diag, :diag] = torch.eye(diag, dtype=linear.weight.dtype)
            linear.bias.zero_()
        old_w = state_dict.get("hash_layer.fc.weight")
        old_b = state_dict.get("hash_layer.fc.bias")
        if old_w is None or old_b is None:
            fallback_log.append("R0 hash_layer.fc weights unavailable; H1 bank heads kept random.")
        else:
            start = 0
            for bank_name, bank in head.bank_heads.items():
                bits = bank.weight.shape[0]
                if old_w.shape[0] >= start + bits and old_w.shape[1] == bank.weight.shape[1]:
                    bank.weight.copy_(old_w[start : start + bits])
                    bank.bias.copy_(old_b[start : start + bits])
                else:
                    fallback_log.append(f"Could not initialize bank {bank_name} from R0 hash rows {start}:{start + bits}.")
                start += bits
        cls_w = state_dict.get("classifier.weight")
        cls_b = state_dict.get("classifier.bias")
        classifier = getattr(head, "classifier", None)
        if classifier is not None and cls_w is not None and cls_b is not None:
            if tuple(classifier.weight.shape) == tuple(cls_w.shape):
                classifier.weight.copy_(cls_w)
                classifier.bias.copy_(cls_b)
            else:
                fallback_log.append("R0 classifier shape mismatch; H1 classifier kept random.")


def apply_freeze_policy(model: CTMNetModel, experiment: str) -> None:
    for param in model.parameters():
        param.requires_grad = False
    if experiment == EXPERIMENT_E1:
        for param in model.head.parameters():
            param.requires_grad = True
    elif experiment in {EXPERIMENT_E2, EXPERIMENT_E3_10, EXPERIMENT_E3_20}:
        if len(model.backbone) > 7:
            for param in model.backbone[7].parameters():
                param.requires_grad = True
        for param in model.head.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown freeze policy experiment: {experiment}")
    freeze_bn(model)


def freeze_bn(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
            for param in module.parameters(recurse=False):
                param.requires_grad = False


def set_training_mode(model: CTMNetModel, experiment: str) -> None:
    model.train()
    if experiment == EXPERIMENT_E1:
        model.backbone.eval()
        model.head.train()
    freeze_bn(model)


def build_optimizer(model: CTMNetModel, experiment: str, train_cfg: Mapping[str, Any]) -> torch.optim.Optimizer:
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": float(train_cfg.get("lr_head", 2e-5))}]
    if experiment in {EXPERIMENT_E2, EXPERIMENT_E3_10, EXPERIMENT_E3_20}:
        layer4_params = []
        if len(model.backbone) > 7:
            layer4_params = [p for p in model.backbone[7].parameters() if p.requires_grad]
        if layer4_params:
            groups.append({"params": layer4_params, "lr": float(train_cfg.get("lr_layer4", 2e-6))})
    return torch.optim.AdamW(groups, weight_decay=float(train_cfg.get("weight_decay", 1e-5)))


def build_train_eval_datasets(
    config: Dict[str, Any],
    profile: str,
    fallback_log: List[str],
) -> Tuple[IndexedDataset, R0FingerprintDataset]:
    train_base, test_base = build_r0_datasets(config, fallback_log)
    train_indices: Optional[List[int]] = None
    if profile == "quick":
        quick_limit = int(config.get("training", {}).get("quick", {}).get("max_train_samples", 128))
        by_label: Dict[int, List[int]] = defaultdict(list)
        for idx, path in enumerate(train_base.image_paths):
            user_id = path.stem.split("_")[0]
            by_label[int(train_base.id_to_label[user_id])].append(idx)
        train_indices = []
        for _, indices in sorted(by_label.items()):
            train_indices.extend(indices[:2])
            if len(train_indices) >= quick_limit:
                break
        train_indices = train_indices[:quick_limit]
    return IndexedDataset(train_base, train_indices), test_base


def experiment_train_config(config: Dict[str, Any], experiment: str, profile: str) -> Dict[str, Any]:
    training = config.get("training", {})
    common = dict(training.get("common", {}))
    if profile == "quick":
        common.update(training.get("quick", {}))
        common.setdefault("max_steps", 2)
        common.setdefault("batch_size", 8)
        common.setdefault("identities_per_batch", 4)
        common.setdefault("samples_per_identity", 2)
        common.setdefault("pair_batch_size", 8)
        common.setdefault("num_workers", 0)
    else:
        common.update(training.get("default", {}))
        exp_key = {
            EXPERIMENT_E1: "e1",
            EXPERIMENT_E2: "e2",
            EXPERIMENT_E3_10: "e3",
            EXPERIMENT_E3_20: "e3",
        }[experiment]
        common.update(training.get(exp_key, {}))
    common.setdefault("max_steps", 40)
    common.setdefault("batch_size", 32)
    common.setdefault("identities_per_batch", 8)
    common.setdefault("samples_per_identity", 4)
    common.setdefault("pair_batch_size", common["batch_size"])
    common.setdefault("num_workers", 0)
    common.setdefault("beta", config.get("r0_replay", {}).get("eval_beta", 31.0))
    common.setdefault("lr_head", 2e-5)
    common.setdefault("lr_layer4", 0.0 if experiment == EXPERIMENT_E1 else 2e-6)
    common.setdefault("weight_decay", 1e-5)
    common.setdefault("grad_clip_norm", 5.0)
    return common


def experiment_ablation(experiment: str) -> str:
    if experiment == EXPERIMENT_E3_10:
        return "rab_hardpairs_10"
    if experiment == EXPERIMENT_E3_20:
        return "rab_hardpairs_20"
    return "no_rab_hardpairs"


def _experiment_seed_offset(experiment: str) -> int:
    return {
        EXPERIMENT_E1: 101,
        EXPERIMENT_E2: 202,
        EXPERIMENT_E3_10: 310,
        EXPERIMENT_E3_20: 320,
    }.get(experiment, 0)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_fixed_selected_bits(config: Dict[str, Any]) -> Tuple[List[int], str]:
    write_root = Path(config["write_root"]).resolve()
    selector_cfg = config.get("selector", {})
    audit_path = Path(selector_cfg.get("selected_bits_source", write_root / "results" / "input_resource_audit.json"))
    bits = load_selected_bits_from_audit(audit_path)
    if not bits:
        raise FileNotFoundError(f"Final-D4 selected bits unavailable from audit: {audit_path}")
    return bits, str(audit_path)


def compute_r0_training_targets(
    config: Dict[str, Any],
    selected_bits: Sequence[int],
    fallback_log: List[str],
) -> Dict[str, Any]:
    write_root = Path(config["write_root"]).resolve()
    source = write_root / "cache" / "r0_replay" / "test_embeddings.npz"
    if not source.exists():
        fallback_log.append(f"R0 replay test embeddings unavailable for CTM training targets: {source}")
        return {"source": str(source), "positive_target": None, "negative_target": None}
    with np.load(source, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        user_ids = data["user_ids"].astype(str)
        impression_ids = data["impression_ids"].astype(np.int64)
    bits = embeddings[:, list(selected_bits)] >= 0.0
    genuine, impostor = protocol_distances(bits, user_ids, impression_ids)
    if genuine.size == 0 or impostor.size == 0:
        fallback_log.append("R0 selected-bit pair distances were empty; using configured conservative selected targets.")
        return {"source": str(source), "positive_target": None, "negative_target": None}
    return {
        "source": str(source),
        "positive_target": float(np.percentile(genuine, 90)),
        "negative_target": float(np.percentile(impostor, 10)),
        "selected_genuine_mean": float(np.mean(genuine)),
        "selected_impostor_mean": float(np.mean(impostor)),
        "selected_genuine_p90": float(np.percentile(genuine, 90)),
        "selected_impostor_p10": float(np.percentile(impostor, 10)),
    }


def load_r0_train_embeddings(config: Dict[str, Any], fallback_log: List[str]) -> Optional[np.ndarray]:
    path = Path(config["write_root"]).resolve() / "cache" / "r0_replay" / "train_embeddings.npz"
    if not path.exists():
        fallback_log.append(f"R0 train embeddings unavailable for full1024 guard: {path}")
        return None
    with np.load(path, allow_pickle=False) as data:
        return data["embeddings"].astype(np.float32, copy=False)


def attach_r0_full_distances(pair_batch: Dict[str, Any], r0_train_embeddings: Optional[np.ndarray], dataset_indices: torch.Tensor) -> None:
    if r0_train_embeddings is None:
        return
    pair_indices = pair_batch.get("pair_indices")
    if pair_indices is None or pair_indices.numel() == 0:
        return
    global_indices = dataset_indices[pair_indices]
    a = r0_train_embeddings[global_indices[:, 0].numpy()] >= 0.0
    b = r0_train_embeddings[global_indices[:, 1].numpy()] >= 0.0
    pair_batch["r0_full_distances"] = np.mean(a != b, axis=1).astype(np.float32)


def flatten_hardpair_records(hardpair_bank: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not hardpair_bank or not hardpair_bank.get("available"):
        return []
    records: List[Dict[str, Any]] = []
    for bucket_name, bucket in (hardpair_bank.get("buckets") or {}).items():
        for row in bucket:
            record = dict(row)
            record["bucket"] = bucket_name
            records.append(record)
    return records


def compute_rab_aux_loss(
    model: CTMNetModel,
    selector: nn.Module,
    records: Sequence[Mapping[str, Any]],
    transform: Any,
    device: torch.device,
    beta: float,
    rng: random.Random,
    max_pairs: int,
) -> Optional[torch.Tensor]:
    if max_pairs <= 0 or not records:
        return None
    chosen = [records[rng.randrange(len(records))] for _ in range(min(max_pairs, len(records)))]
    images: List[torch.Tensor] = []
    labels: List[float] = []
    types: List[str] = []
    for record in chosen:
        sample_a = record.get("sample_a")
        sample_b = record.get("sample_b")
        if not sample_a or not sample_b or not Path(str(sample_a)).exists() or not Path(str(sample_b)).exists():
            continue
        images.append(transform(Image.open(str(sample_a)).convert("RGB")))
        images.append(transform(Image.open(str(sample_b)).convert("RGB")))
        labels.append(1.0 if bool(record.get("is_genuine")) else 0.0)
        types.append(str(record.get("bucket", "rab_hardpair")))
    if not images:
        return None
    stacked = torch.stack(images, dim=0).to(device)
    outputs = model(stacked, beta=beta)
    selected = selector(outputs["soft_binary"], outputs["hard_binary"])["selected_soft_binary"]
    pair_count = selected.shape[0] // 2
    selected = selected[: pair_count * 2].reshape(pair_count, 2, -1)
    distances = torch.mean((1.0 - selected[:, 0, :] * selected[:, 1, :]) / 2.0, dim=1)
    losses = []
    for idx, pair_type in enumerate(types[:pair_count]):
        is_genuine = labels[idx] > 0.5
        lower = pair_type.lower()
        if is_genuine or "false_reject" in lower or lower.endswith("_fr_pairs"):
            losses.append(F.relu(distances[idx] - 0.18) ** 2)
        else:
            weight = 0.5 if "corrected_fa" in lower else 1.0
            losses.append(weight * (F.relu(0.36 - distances[idx]) ** 2))
    if not losses:
        return None
    return torch.stack(losses).mean()


def save_checkpoint(
    config: Dict[str, Any],
    model: CTMNetModel,
    experiment: str,
    profile: str,
    step: int,
    epoch: float,
    model_info: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    selected_bits_source: str,
    fallback_log: Sequence[str],
) -> Path:
    write_root = Path(config["write_root"]).resolve()
    path = write_root / "checkpoints" / experiment / profile / "last.pth"
    ensure_within_write_root(path, write_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "CTM-Net-v1 train_ctm_net.save_checkpoint",
        "experiment": experiment,
        "profile": profile,
        "created_utc": utc_now_iso(),
        "step": int(step),
        "epoch": float(epoch),
        "model_state_dict": model.state_dict(),
        "model_info": dict(model_info),
        "head_config": dict(model_info.get("head_config", {})),
        "train_config": dict(train_cfg),
        "selected_bits_source": selected_bits_source,
        "fallback_log": list(fallback_log),
    }
    torch.save(payload, path)
    return path


def save_best_aliases(
    config: Dict[str, Any],
    checkpoint_path: Path,
    experiment: str,
    profile: str,
    trace_row: Mapping[str, Any],
) -> None:
    write_root = Path(config["write_root"]).resolve()
    for name in ["best_by_frozen_d4_eer.pth", "best_by_guarded_score.pth"]:
        dest = write_root / "checkpoints" / experiment / profile / name
        ensure_within_write_root(dest, write_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint_path, dest)
    alias_meta = {
        "source": "CTM-Net-v1 save_best_aliases",
        "experiment": experiment,
        "profile": profile,
        "alias_of_checkpoint": str(checkpoint_path),
        "best_by_frozen_d4_eer": str(write_root / "checkpoints" / experiment / profile / "best_by_frozen_d4_eer.pth"),
        "best_by_guarded_score": str(write_root / "checkpoints" / experiment / profile / "best_by_guarded_score.pth"),
        "trace": dict(trace_row),
    }
    write_json_report(alias_meta, write_root / "checkpoints" / experiment / profile / "best_aliases.json", write_root)


def best_or_last_checkpoint(config: Dict[str, Any], experiment: str, profile: str) -> Optional[Path]:
    write_root = Path(config["write_root"]).resolve()
    for name in ["best_by_frozen_d4_eer.pth", "last.pth"]:
        path = write_root / "checkpoints" / experiment / profile / name
        if path.exists():
            return path
    return None


def evaluate_checkpoint(
    config: Dict[str, Any],
    experiment: str,
    profile: str,
    checkpoint_path: Path,
    selected_bits: Sequence[int],
    step: int,
    epoch: float,
    hardpair_bank: Optional[Mapping[str, Any]],
    fallback_log: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    write_root = Path(config["write_root"]).resolve()
    ensure_result_anchors(config)
    embeddings_meta = export_checkpoint_embeddings(config, checkpoint_path, experiment, profile)
    embeddings_npz = Path(embeddings_meta["test_export"]["path"])
    full_row = evaluate_full1024_row(experiment, profile, embeddings_npz, str(checkpoint_path))
    frozen_row, frozen_unavailable = evaluate_frozen_d4_candidate_row(config, experiment, profile, embeddings_npz, str(checkpoint_path))
    security_row, security_unavailable = evaluate_security_anchor_row(config, experiment, profile, str(checkpoint_path))
    drift_row, drift_unavailable = evaluate_drift_row(config, experiment, profile, embeddings_npz, str(checkpoint_path), selected_bits, frozen_row)
    fa_fr_row = evaluate_fa_fr_row(experiment, profile, str(checkpoint_path), frozen_row)
    rab_rows = evaluate_rab_hardpair_effect_rows(config, experiment, profile, embeddings_npz, str(checkpoint_path), selected_bits, hardpair_bank)
    unavailable = frozen_unavailable + security_unavailable + drift_unavailable
    trace = build_trace_row(
        config,
        experiment,
        profile,
        str(checkpoint_path),
        step,
        epoch,
        full_row,
        frozen_row,
        security_row,
        drift_row,
        unavailable,
    )
    upsert_csv(write_root / "results" / "full1024_eval.csv", [full_row], write_root, ["experiment", "profile", "checkpoint"], FULL1024_FIELDS)
    upsert_csv(write_root / "results" / "frozen_d4_eval.csv", [frozen_row], write_root, ["experiment", "profile", "checkpoint"], FROZEN_FIELDS)
    upsert_csv(write_root / "results" / "unknown_revocation_eval.csv", [security_row], write_root, ["experiment", "profile", "checkpoint"], SECURITY_FIELDS)
    upsert_csv(write_root / "results" / "drift_guardrails.csv", [drift_row], write_root, ["experiment", "profile", "checkpoint"], DRIFT_FIELDS)
    upsert_csv(write_root / "results" / "fa_fr_error_movement.csv", [fa_fr_row], write_root, ["experiment", "profile", "checkpoint", "pair_type"], FA_FR_FIELDS)
    if rab_rows:
        upsert_csv(write_root / "results" / "rab_hardpair_effect.csv", rab_rows, write_root, ["experiment", "profile", "checkpoint", "hardpair_type"], RAB_EFFECT_FIELDS)
    upsert_csv(write_root / "results" / "checkpoint_trace_eval.csv", [trace], write_root, ["experiment", "profile", "checkpoint"], TRACE_FIELDS)
    summary_row = trace_to_summary(trace)
    upsert_csv(write_root / "results" / "experiment_summary.csv", [summary_row], write_root, ["experiment", "profile", "checkpoint"], SUMMARY_FIELDS)
    return {
        "full1024": full_row,
        "frozen_d4": frozen_row,
        "security": security_row,
        "drift": drift_row,
        "fa_fr": fa_fr_row,
        "trace": trace,
    }


def export_checkpoint_embeddings(config: Dict[str, Any], checkpoint_path: Path, experiment: str, profile: str) -> Dict[str, Any]:
    write_root = Path(config["write_root"]).resolve()
    device = torch.device(config.get("training", {}).get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    fallback_log: List[str] = []
    model, _ = build_ctm_model(config, device, fallback_log)
    payload = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    _, test_dataset = build_r0_datasets(config, fallback_log)
    eval_cfg = config.get("candidate_eval", {})
    batch_size = int(eval_cfg.get("batch_size", config.get("r0_replay", {}).get("batch_size", 64)))
    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(eval_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    beta = float(config.get("r0_replay", {}).get("eval_beta", 31.0))
    records = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            out = model(images, beta=beta)
            vectors = out["prebinary_logits"].detach().cpu().numpy().astype(np.float32, copy=False)
            for idx in range(vectors.shape[0]):
                records.append(
                    {
                        "label": int(batch["label"][idx]),
                        "user_id": str(batch["user_id"][idx]),
                        "impression_id": int(batch["impression_id"][idx]),
                        "variant": str(batch["variant"][idx]),
                        "image_path": str(batch["image_path"][idx]),
                        "embedding": vectors[idx],
                    }
                )
    cache_dir = write_root / "cache" / "embeddings" / experiment / profile
    npz_path = cache_dir / "test_embeddings.npz"
    ensure_within_write_root(npz_path, write_root)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings = np.stack([record["embedding"] for record in records]).astype(np.float32, copy=False)
    denom = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    np.savez_compressed(
        npz_path,
        embeddings=embeddings,
        norm_embeddings=(embeddings / denom).astype(np.float32, copy=False),
        labels=np.asarray([record["label"] for record in records], dtype=np.int64),
        user_ids=np.asarray([record["user_id"] for record in records], dtype=np.str_),
        impression_ids=np.asarray([record["impression_id"] for record in records], dtype=np.int32),
        variants=np.asarray([record["variant"] for record in records], dtype=np.str_),
        image_paths=np.asarray([record["image_path"] for record in records], dtype=np.str_),
    )
    meta = {
        "source": "CTM-Net-v1 export_checkpoint_embeddings",
        "experiment": experiment,
        "profile": profile,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "test_export": {
            "source": str(npz_path),
            "path": str(npz_path),
            "num_records": int(len(records)),
            "embedding_shape": [int(x) for x in embeddings.shape],
            "sha256": sha256_file(npz_path),
        },
        "fallback_log": fallback_log,
    }
    write_json_report(meta, cache_dir / "meta.json", write_root)
    return meta


def evaluate_full1024_row(experiment: str, profile: str, embeddings_npz: Path, checkpoint: str) -> Dict[str, Any]:
    with np.load(embeddings_npz, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        user_ids = data["user_ids"].astype(str)
        impression_ids = data["impression_ids"].astype(np.int64)
    bits = embeddings >= 0.0
    genuine, impostor = protocol_distances(bits, user_ids, impression_ids)
    all_genuine, all_impostor = allpair_distances(bits, user_ids)
    roc = roc_metrics(genuine, impostor)
    all_roc = roc_metrics(all_genuine, all_impostor)
    gen = summarize(genuine)
    imp = summarize(impostor)
    all_gen = summarize(all_genuine)
    all_imp = summarize(all_impostor)
    overlap = None
    if all_gen["p95"] is not None and all_imp["p5"] is not None:
        overlap = float(all_gen["p95"] - all_imp["p5"])
    return {
        "experiment": experiment,
        "profile": profile,
        "source": str(embeddings_npz),
        "checkpoint": checkpoint,
        "genuine_mean": gen["mean"],
        "impostor_mean": imp["mean"],
        "gap": None if gen["mean"] is None or imp["mean"] is None else float(imp["mean"] - gen["mean"]),
        "EER": roc["EER"],
        "AUC": roc["AUC"],
        "threshold": roc["threshold"],
        "genuine_p90": gen["p90"],
        "genuine_p95": gen["p95"],
        "impostor_p5": imp["p5"],
        "impostor_p10": imp["p10"],
        "num_genuine": gen["num"],
        "num_impostor": imp["num"],
        "allpairs_eer": all_roc["EER"],
        "allpairs_auc": all_roc["AUC"],
        "allpairs_genuine_p95": all_gen["p95"],
        "allpairs_impostor_p5": all_imp["p5"],
        "overlap_proxy": overlap,
    }


def evaluate_frozen_d4_candidate_row(
    config: Dict[str, Any],
    experiment: str,
    profile: str,
    embeddings_npz: Path,
    checkpoint: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    unavailable: List[Dict[str, Any]] = []
    profile_cache = profile_cache_from_config(config)
    if profile_cache is None or not profile_cache.exists():
        reason = "Final-D4 profile_cache unavailable; frozen D4 candidate eval skipped."
        unavailable.append({"metric": "stolen_key_eer", "value": None, "reason": reason})
        return empty_frozen_row(experiment, profile, embeddings_npz, checkpoint, reason), unavailable
    reliability, reliability_info = build_reliability_from_profile(profile_cache)
    with np.load(embeddings_npz, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        user_ids = data["user_ids"].astype(str)
        impression_ids = data["impression_ids"].astype(np.int64)
    r0_npz = Path(config["write_root"]).resolve() / "cache" / "r0_replay" / "test_embeddings.npz"
    if not r0_npz.exists():
        reason = f"R0 replay test embeddings unavailable for FA/FR movement: {r0_npz}"
        unavailable.append({"metric": "corrected_FA_count", "value": None, "reason": reason})
        r0_embeddings = None
    else:
        with np.load(r0_npz, allow_pickle=False) as data:
            r0_embeddings = data["embeddings"].astype(np.float32, copy=False)
    final_cfg = config.get("final_d4", {})
    num_seeds = int(
        config.get("candidate_eval", {}).get(
            "quick_num_seeds" if profile == "quick" else "num_seeds",
            final_cfg.get("r0_replay_num_seeds", 100),
        )
    )
    seed_prefix = str(final_cfg.get("seed_prefix", "stability"))
    G = int(final_cfg.get("G", 768))
    eta = float(final_cfg.get("eta", 0.04))
    order = int(final_cfg.get("order", 6))
    burn_in = int(final_cfg.get("burn_in", 100))
    rows = []
    for seed in range(num_seeds):
        cand = d4_seed_eval_with_errors(embeddings, user_ids, impression_ids, reliability, seed, seed_prefix, G, eta, order, burn_in)
        if r0_embeddings is not None:
            base = d4_seed_eval_with_errors(r0_embeddings, user_ids, impression_ids, reliability, seed, seed_prefix, G, eta, order, burn_in)
            cand["corrected_FA_count"] = len(base["FA_keys"] - cand["FA_keys"])
            cand["new_FA_count"] = len(cand["FA_keys"] - base["FA_keys"])
            cand["corrected_FR_count"] = len(base["FR_keys"] - cand["FR_keys"])
            cand["new_FR_count"] = len(cand["FR_keys"] - base["FR_keys"])
        rows.append(cand)
    source_results = read_r0_anchor(config)
    row = {
        "experiment": experiment,
        "profile": profile,
        "source": str(embeddings_npz),
        "checkpoint": checkpoint,
        "selected_mask_source": reliability_info["source"],
        "threshold_source": "computed per candidate replay seed from ROC EER threshold",
        "stolen_key_eer": mean_or_none([r["EER"] for r in rows]),
        "threshold": mean_or_none([r["threshold"] for r in rows]),
        "AUC": mean_or_none([r["AUC"] for r in rows]),
        "genuine_mean": mean_or_none([r["genuine_mean"] for r in rows]),
        "impostor_mean": mean_or_none([r["impostor_mean"] for r in rows]),
        "gap": None,
        "FA_count": mean_or_none([r["FA_count"] for r in rows]),
        "FR_count": mean_or_none([r["FR_count"] for r in rows]),
        "corrected_FA_count": mean_or_none([r.get("corrected_FA_count") for r in rows]),
        "corrected_FR_count": mean_or_none([r.get("corrected_FR_count") for r in rows]),
        "new_FA_count": mean_or_none([r.get("new_FA_count") for r in rows]),
        "new_FR_count": mean_or_none([r.get("new_FR_count") for r in rows]),
        "correction_fields_source": "computed vs R0 replay errors per matching Final-D4 seed and per-model EER threshold",
        "num_replay_seeds": int(num_seeds),
        "seed_prefix": seed_prefix,
        "G": G,
        "eta": eta,
        "order": order,
        "burn_in": burn_in,
        "source_baseline_eer": source_results.get("baseline_eer"),
        "source_baseline_file": str(Path(config["write_root"]).resolve() / "results" / "r0_replay_eval.json"),
    }
    if row["genuine_mean"] is not None and row["impostor_mean"] is not None:
        row["gap"] = float(row["impostor_mean"] - row["genuine_mean"])
    return row, unavailable


def d4_seed_eval_with_errors(
    embeddings: np.ndarray,
    user_ids: np.ndarray,
    impression_ids: np.ndarray,
    reliability: np.ndarray,
    seed: int,
    seed_prefix: str,
    G: int,
    eta: float,
    order: int,
    burn_in: int,
) -> Dict[str, Any]:
    bits = embeddings >= 0.0
    confidence = np.abs(embeddings).astype(np.float32, copy=False) ** 2.0
    by_user = group_by_user(user_ids, impression_ids)
    positive: List[float] = []
    negative: List[float] = []
    pos_keys: List[str] = []
    neg_keys: List[str] = []
    ctm_seed = f"{ctm_master_key(seed, seed_prefix)}::{VERSION_ID}"
    for target_user, indices_for_user in by_user.items():
        selected = select_confidence_chaos_bits(target_user, ctm_seed, int(embeddings.shape[1]), int(G), reliability, eta, order, burn_in)
        enroll = indices_for_user[0]
        for probe in indices_for_user[1:]:
            positive.append(selected_weighted_distance(bits, confidence, enroll, probe, selected))
            pos_keys.append(f"FR::{seed}::{target_user}::{enroll}->{probe}")
        for attacker_user, attacker_indices in by_user.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_indices[1:]:
                negative.append(selected_weighted_distance(bits, confidence, enroll, probe, selected))
                neg_keys.append(f"FA::{seed}::{target_user}::{attacker_user}::{enroll}->{probe}")
    pos = np.asarray(positive, dtype=np.float32)
    neg = np.asarray(negative, dtype=np.float32)
    metrics = roc_metrics(pos, neg)
    threshold = metrics["threshold"]
    fa_keys: set[str] = set()
    fr_keys: set[str] = set()
    fa_count = None
    fr_count = None
    if threshold is not None:
        fa_flags = neg <= float(threshold)
        fr_flags = pos > float(threshold)
        fa_count = int(np.sum(fa_flags))
        fr_count = int(np.sum(fr_flags))
        fa_keys = {neg_keys[i] for i, flag in enumerate(fa_flags) if bool(flag)}
        fr_keys = {pos_keys[i] for i, flag in enumerate(fr_flags) if bool(flag)}
    return {
        "EER": metrics["EER"],
        "AUC": metrics["AUC"],
        "threshold": threshold,
        "genuine_mean": float(np.mean(pos)) if pos.size else None,
        "impostor_mean": float(np.mean(neg)) if neg.size else None,
        "FA_count": fa_count,
        "FR_count": fr_count,
        "FA_keys": fa_keys,
        "FR_keys": fr_keys,
    }


def empty_frozen_row(experiment: str, profile: str, embeddings_npz: Path, checkpoint: str, reason: str) -> Dict[str, Any]:
    return {
        "experiment": experiment,
        "profile": profile,
        "source": str(embeddings_npz),
        "checkpoint": checkpoint,
        "selected_mask_source": None,
        "threshold_source": None,
        "stolen_key_eer": None,
        "threshold": None,
        "AUC": None,
        "genuine_mean": None,
        "impostor_mean": None,
        "gap": None,
        "FA_count": None,
        "FR_count": None,
        "corrected_FA_count": None,
        "corrected_FR_count": None,
        "new_FA_count": None,
        "new_FR_count": None,
        "correction_fields_source": reason,
    }


def evaluate_security_anchor_row(config: Dict[str, Any], experiment: str, profile: str, checkpoint: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    unavailable: List[Dict[str, Any]] = []
    anchor = read_r0_anchor(config)
    source = anchor.get("unknown_revocation_eval", {}).get("source") or str(Path(config["write_root"]).resolve() / "results" / "r0_replay_eval.json")
    unknown = anchor.get("unknown_key_eer")
    revocation = anchor.get("revocation")
    cross_version = anchor.get("cross_version_distance", revocation)
    available = unknown is not None and revocation is not None
    if not available:
        unavailable.extend(
            [
                {"metric": "unknown_key_eer", "value": None, "reason": "R0 Final-D4 security anchor unavailable"},
                {"metric": "revocation", "value": None, "reason": "R0 Final-D4 security anchor unavailable"},
            ]
        )
    return {
        "experiment": experiment,
        "profile": profile,
        "source": source if available else None,
        "checkpoint": checkpoint,
        "security_eval_available": bool(available),
        "security_eval_mode": SECURITY_MODE_REUSED if available else SECURITY_MODE_UNAVAILABLE,
        "unknown_key_eer": unknown if available else None,
        "revocation": revocation if available else None,
        "cross_version_distance": cross_version if available else None,
        "deploy_candidate_allowed_by_security": False,
        "note": "Reused frozen Final-D4 security anchor; this is not checkpoint-specific security evaluation.",
    }, unavailable


def evaluate_drift_row(
    config: Dict[str, Any],
    experiment: str,
    profile: str,
    embeddings_npz: Path,
    checkpoint: str,
    selected_bits: Sequence[int],
    frozen_row: Mapping[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    unavailable: List[Dict[str, Any]] = []
    with np.load(embeddings_npz, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        user_ids = data["user_ids"].astype(str)
        impression_ids = data["impression_ids"].astype(np.int64)
    r0_npz = Path(config["write_root"]).resolve() / "cache" / "r0_replay" / "test_embeddings.npz"
    r0_embeddings = None
    if r0_npz.exists():
        with np.load(r0_npz, allow_pickle=False) as data:
            r0_embeddings = data["embeddings"].astype(np.float32, copy=False)
    else:
        unavailable.append({"metric": "bit_flip_vs_R0", "value": None, "reason": f"Missing R0 embeddings: {r0_npz}"})
    bits = embeddings >= 0.0
    signed = bits.astype(np.float32) * 2.0 - 1.0
    selected = list(selected_bits)
    full_genuine, full_impostor = protocol_distances(bits, user_ids, impression_ids)
    anchor = read_r0_anchor(config)
    r0_full = anchor.get("full1024_eval", {})
    r0_frozen = anchor.get("frozen_d4_eval", {})
    bit_flip = None
    selected_flip = None
    if r0_embeddings is not None and r0_embeddings.shape == embeddings.shape:
        r0_bits = r0_embeddings >= 0.0
        bit_flip = float(np.mean(bits != r0_bits))
        selected_flip = float(np.mean(bits[:, selected] != r0_bits[:, selected]))
    row = {
        "experiment": experiment,
        "profile": profile,
        "source": str(embeddings_npz),
        "checkpoint": checkpoint,
        "bit_balance": float(np.mean(1.0 - np.abs(np.mean(signed, axis=0)))),
        "selected_bit_balance": float(np.mean(1.0 - np.abs(np.mean(signed[:, selected], axis=0)))),
        "selected_bit_balance_source": "computed from fixed Final-D4 selected bits in Phase 1 audit",
        "near_zero_ratio": float(np.mean(np.abs(embeddings) <= float(config.get("r0_replay", {}).get("near_zero_threshold", 0.05)))),
        "near_zero_threshold": float(config.get("r0_replay", {}).get("near_zero_threshold", 0.05)),
        "full1024_distance_baseline": float(np.mean(full_genuine)) if full_genuine.size else None,
        "full1024_impostor_distance_baseline": float(np.mean(full_impostor)) if full_impostor.size else None,
        "selected_distance_baseline": frozen_row.get("genuine_mean"),
        "selected_impostor_distance_baseline": frozen_row.get("impostor_mean"),
        "full1024_distance_drift": None,
        "selected_distance_drift": None,
        "bit_flip_vs_R0": bit_flip,
        "selected_bit_flip_vs_R0": selected_flip,
    }
    if row["full1024_distance_baseline"] is not None and r0_full.get("genuine_mean") is not None:
        row["full1024_distance_drift"] = float(row["full1024_distance_baseline"] - r0_full["genuine_mean"])
    if row["selected_distance_baseline"] is not None and r0_frozen.get("genuine_mean") is not None:
        row["selected_distance_drift"] = float(row["selected_distance_baseline"] - r0_frozen["genuine_mean"])
    return row, unavailable


def evaluate_fa_fr_row(experiment: str, profile: str, checkpoint: str, frozen_row: Mapping[str, Any]) -> Dict[str, Any]:
    corrected = safe_float(frozen_row.get("corrected_FA_count")) or 0.0
    corrected_fr = safe_float(frozen_row.get("corrected_FR_count")) or 0.0
    new = safe_float(frozen_row.get("new_FA_count")) or 0.0
    new_fr = safe_float(frozen_row.get("new_FR_count")) or 0.0
    return {
        "experiment": experiment,
        "profile": profile,
        "checkpoint": checkpoint,
        "pair_type": "frozen_d4_error_sets",
        "corrected_FA_count": frozen_row.get("corrected_FA_count"),
        "new_FA_count": frozen_row.get("new_FA_count"),
        "corrected_FR_count": frozen_row.get("corrected_FR_count"),
        "new_FR_count": frozen_row.get("new_FR_count"),
        "net_error_change": float((new + new_fr) - (corrected + corrected_fr)),
        "source": frozen_row.get("source"),
    }


def evaluate_rab_hardpair_effect_rows(
    config: Dict[str, Any],
    experiment: str,
    profile: str,
    embeddings_npz: Path,
    checkpoint: str,
    selected_bits: Sequence[int],
    hardpair_bank: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    if experiment not in {EXPERIMENT_E3_10, EXPERIMENT_E3_20}:
        return []
    if not hardpair_bank or not hardpair_bank.get("available"):
        return [
            {
                "experiment": experiment,
                "profile": profile,
                "checkpoint": checkpoint,
                "hardpair_type": "all",
                "pair_count": 0,
                "baseline_distance_mean": None,
                "new_distance_mean": None,
                "movement_mean": None,
                "desired_direction": None,
                "improved_count": None,
                "worsened_count": None,
                "available": False,
                "source": "hardpair_bank_unavailable",
            }
        ]
    with np.load(embeddings_npz, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        image_paths = data["image_paths"].astype(str)
    r0_npz = Path(config["write_root"]).resolve() / "cache" / "r0_replay" / "test_embeddings.npz"
    with np.load(r0_npz, allow_pickle=False) as data:
        r0_embeddings = data["embeddings"].astype(np.float32, copy=False)
        r0_paths = data["image_paths"].astype(str)
    path_to_idx = {str(path): idx for idx, path in enumerate(image_paths)}
    r0_path_to_idx = {str(path): idx for idx, path in enumerate(r0_paths)}
    rows = []
    selected = list(selected_bits)
    for bucket_name, records in (hardpair_bank.get("buckets") or {}).items():
        base_dist: List[float] = []
        new_dist: List[float] = []
        for record in records:
            a = str(record.get("sample_a"))
            b = str(record.get("sample_b"))
            if a not in path_to_idx or b not in path_to_idx or a not in r0_path_to_idx or b not in r0_path_to_idx:
                continue
            ia, ib = path_to_idx[a], path_to_idx[b]
            ra, rb = r0_path_to_idx[a], r0_path_to_idx[b]
            base_bits_a = r0_embeddings[ra, selected] >= 0.0
            base_bits_b = r0_embeddings[rb, selected] >= 0.0
            new_bits_a = embeddings[ia, selected] >= 0.0
            new_bits_b = embeddings[ib, selected] >= 0.0
            base_dist.append(float(np.mean(base_bits_a != base_bits_b)))
            new_dist.append(float(np.mean(new_bits_a != new_bits_b)))
        direction = "increase" if any(token in bucket_name for token in ["false_accept", "new_fa", "corrected_fa", "disagreement"]) else "decrease"
        movement = [n - b for b, n in zip(base_dist, new_dist)]
        if direction == "increase":
            improved = sum(1 for m in movement if m > 0)
            worsened = sum(1 for m in movement if m < 0)
        else:
            improved = sum(1 for m in movement if m < 0)
            worsened = sum(1 for m in movement if m > 0)
        rows.append(
            {
                "experiment": experiment,
                "profile": profile,
                "checkpoint": checkpoint,
                "hardpair_type": bucket_name,
                "pair_count": len(base_dist),
                "baseline_distance_mean": float(np.mean(base_dist)) if base_dist else None,
                "new_distance_mean": float(np.mean(new_dist)) if new_dist else None,
                "movement_mean": float(np.mean(movement)) if movement else None,
                "desired_direction": direction,
                "improved_count": int(improved) if movement else None,
                "worsened_count": int(worsened) if movement else None,
                "available": bool(base_dist),
                "source": hardpair_bank.get("source"),
            }
        )
    return rows


def build_trace_row(
    config: Dict[str, Any],
    experiment: str,
    profile: str,
    checkpoint: str,
    step: int,
    epoch: float,
    full_row: Mapping[str, Any],
    frozen_row: Mapping[str, Any],
    security_row: Mapping[str, Any],
    drift_row: Mapping[str, Any],
    unavailable: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    anchor = read_r0_anchor(config)
    baseline_eer = float(anchor.get("baseline_eer", config.get("r0_replay", {}).get("baseline_eer", 0.07289326765188835)))
    base_allpairs = float(anchor.get("full1024_eval", {}).get("allpairs_eer", 0.0927801724137931))
    base_overlap = float(anchor.get("full1024_eval", {}).get("overlap_proxy", 0.056689453124999956))
    frozen_eer = safe_float(frozen_row.get("stolen_key_eer"))
    allpairs = safe_float(full_row.get("allpairs_eer"))
    overlap = safe_float(full_row.get("overlap_proxy"))
    bitflip = safe_float(drift_row.get("bit_flip_vs_R0"))
    selected_flip = safe_float(drift_row.get("selected_bit_flip_vs_R0"))
    new_fa = safe_float(frozen_row.get("new_FA_count"))
    corrected_fa = safe_float(frozen_row.get("corrected_FA_count"))
    unknown = safe_float(security_row.get("unknown_key_eer"))
    revocation = safe_float(security_row.get("revocation"))
    critical = {
        "frozen_d4_eer": frozen_eer,
        "full1024_eer": safe_float(full_row.get("EER")),
        "allpairs_eer": allpairs,
        "overlap_proxy": overlap,
        "bit_flip_vs_R0": bitflip,
        "selected_bit_flip_vs_R0": selected_flip,
        "new_FA_count": new_fa,
        "corrected_FA_count": corrected_fa,
    }
    missing = [name for name, value in critical.items() if value is None]
    invalid = bool(missing or not anchor.get("r0_replay_valid", False))
    tolerance = float(config.get("candidate_eval", {}).get("guardrail_tolerance", 0.002))
    minimum_pass = (
        not invalid
        and frozen_eer is not None
        and frozen_eer < baseline_eer
        and allpairs is not None
        and allpairs <= base_allpairs + tolerance
        and overlap is not None
        and overlap <= base_overlap + tolerance
        and bitflip is not None
        and bitflip <= 0.01
        and selected_flip is not None
        and selected_flip <= 0.005
        and new_fa is not None
        and corrected_fa is not None
        and (new_fa <= corrected_fa)
    )
    guarded = guarded_score(frozen_eer, unknown, revocation, allpairs, overlap, bitflip, selected_flip, new_fa, corrected_fa, base_allpairs, base_overlap)
    security_mode = str(security_row.get("security_eval_mode", SECURITY_MODE_UNAVAILABLE))
    deploy = False
    diagnostic = bool(frozen_eer is not None and frozen_eer < baseline_eer and not invalid)
    if security_mode != SECURITY_MODE_REUSED and minimum_pass:
        deploy = bool(
            frozen_eer is not None
            and frozen_eer <= 0.0718
            and unknown is not None
            and unknown <= 0.001
            and revocation is not None
            and revocation >= 0.396
        )
    if security_mode == SECURITY_MODE_REUSED and diagnostic:
        diagnostic = True
    unavailable_payload = list(unavailable)
    for name in missing:
        unavailable_payload.append({"metric": name, "value": None, "reason": "critical candidate metric unavailable"})
    return {
        "experiment": experiment,
        "profile": profile,
        "checkpoint": checkpoint,
        "step": int(step),
        "epoch": float(epoch),
        "frozen_d4_eer": frozen_eer,
        "full1024_eer": safe_float(full_row.get("EER")),
        "allpairs_eer": allpairs,
        "overlap_proxy": overlap,
        "unknown_key_eer": unknown,
        "revocation": revocation,
        "security_eval_available": bool(security_row.get("security_eval_available")),
        "security_eval_mode": security_mode,
        "bit_flip_vs_R0": bitflip,
        "selected_bit_flip_vs_R0": selected_flip,
        "new_FA_count": new_fa,
        "corrected_FA_count": corrected_fa,
        "guarded_score": guarded,
        "diagnostic_guarded_score": guarded,
        "minimum_pass": bool(minimum_pass),
        "deploy_candidate": bool(deploy),
        "diagnostic_candidate": bool(diagnostic and not deploy),
        "invalid_candidate": bool(invalid or (deploy and security_mode == SECURITY_MODE_UNAVAILABLE)),
        "unavailable_metrics": unavailable_payload,
        "source": "CTM-Net-v1 checkpoint candidate evaluation",
    }


def guarded_score(
    frozen_eer: Optional[float],
    unknown: Optional[float],
    revocation: Optional[float],
    allpairs: Optional[float],
    overlap: Optional[float],
    bitflip: Optional[float],
    selected_flip: Optional[float],
    new_fa: Optional[float],
    corrected_fa: Optional[float],
    base_allpairs: float,
    base_overlap: float,
) -> Optional[float]:
    if frozen_eer is None:
        return None
    score = float(frozen_eer)
    if unknown is not None:
        score += max(0.0, unknown - 0.001) * 5.0
    if revocation is not None:
        score += max(0.0, 0.396 - revocation)
    if allpairs is not None:
        score += max(0.0, allpairs - base_allpairs) * 2.0
    if overlap is not None:
        score += max(0.0, overlap - base_overlap) * 2.0
    if bitflip is not None:
        score += max(0.0, bitflip - 0.01) * 2.0
    if selected_flip is not None:
        score += max(0.0, selected_flip - 0.005) * 2.0
    if new_fa is not None and corrected_fa is not None:
        score += max(0.0, new_fa - corrected_fa) / 10000.0
    return float(score)


def trace_to_summary(trace: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "experiment": trace.get("experiment"),
        "profile": trace.get("profile"),
        "checkpoint": trace.get("checkpoint"),
        "status": "evaluated",
        "actually_trained": trace.get("experiment") != EXPERIMENT_R0,
        "actually_evaluated": True,
        "frozen_d4_eer": trace.get("frozen_d4_eer"),
        "full1024_eer": trace.get("full1024_eer"),
        "allpairs_eer": trace.get("allpairs_eer"),
        "overlap_proxy": trace.get("overlap_proxy"),
        "unknown_key_eer": trace.get("unknown_key_eer"),
        "revocation": trace.get("revocation"),
        "security_eval_mode": trace.get("security_eval_mode"),
        "bit_flip_vs_R0": trace.get("bit_flip_vs_R0"),
        "selected_bit_flip_vs_R0": trace.get("selected_bit_flip_vs_R0"),
        "minimum_pass": trace.get("minimum_pass"),
        "deploy_candidate": trace.get("deploy_candidate"),
        "diagnostic_candidate": trace.get("diagnostic_candidate"),
        "invalid_candidate": trace.get("invalid_candidate"),
        "guarded_score": trace.get("guarded_score"),
        "source": trace.get("source"),
    }


def ensure_result_anchors(config: Dict[str, Any]) -> None:
    write_root = Path(config["write_root"]).resolve()
    anchor = read_r0_anchor(config)
    if not anchor:
        raise FileNotFoundError("R0 replay anchor missing; run Phase 3 before training.")
    checkpoint = anchor.get("checkpoint_used")
    full = dict(anchor.get("full1024_eval", {}))
    full.update({"experiment": EXPERIMENT_R0, "profile": "r0_anchor", "checkpoint": checkpoint})
    frozen = dict(anchor.get("frozen_d4_eval", {}))
    frozen.update({"experiment": EXPERIMENT_R0, "profile": "r0_anchor", "checkpoint": checkpoint})
    security = dict(anchor.get("unknown_revocation_eval", {}))
    security.update(
        {
            "experiment": EXPERIMENT_R0,
            "profile": "r0_anchor",
            "checkpoint": checkpoint,
            "security_eval_mode": "checkpoint_specific_or_original_final_d4_anchor",
        }
    )
    drift = dict(anchor.get("drift_guardrails", {}))
    drift.update(
        {
            "experiment": EXPERIMENT_R0,
            "profile": "r0_anchor",
            "checkpoint": checkpoint,
            "full1024_distance_drift": 0.0,
            "selected_distance_drift": 0.0,
        }
    )
    trace = {
        "experiment": EXPERIMENT_R0,
        "profile": "r0_anchor",
        "checkpoint": checkpoint,
        "step": 0,
        "epoch": 0.0,
        "frozen_d4_eer": anchor.get("r0_replay_eer"),
        "full1024_eer": full.get("EER"),
        "allpairs_eer": full.get("allpairs_eer"),
        "overlap_proxy": full.get("overlap_proxy"),
        "unknown_key_eer": anchor.get("unknown_key_eer"),
        "revocation": anchor.get("revocation"),
        "security_eval_available": anchor.get("security_eval_available"),
        "security_eval_mode": "checkpoint_specific_or_original_final_d4_anchor",
        "bit_flip_vs_R0": 0.0,
        "selected_bit_flip_vs_R0": 0.0,
        "new_FA_count": None,
        "corrected_FA_count": None,
        "guarded_score": anchor.get("r0_replay_eer"),
        "diagnostic_guarded_score": anchor.get("r0_replay_eer"),
        "minimum_pass": True,
        "deploy_candidate": False,
        "diagnostic_candidate": False,
        "invalid_candidate": not anchor.get("r0_replay_valid", False),
        "unavailable_metrics": anchor.get("unavailable_metrics", []),
        "source": str(write_root / "results" / "r0_replay_eval.json"),
    }
    summary = trace_to_summary(trace)
    summary["status"] = "anchor"
    summary["actually_trained"] = False
    upsert_csv(write_root / "results" / "full1024_eval.csv", [full], write_root, ["experiment", "profile", "checkpoint"], FULL1024_FIELDS)
    upsert_csv(write_root / "results" / "frozen_d4_eval.csv", [frozen], write_root, ["experiment", "profile", "checkpoint"], FROZEN_FIELDS)
    upsert_csv(write_root / "results" / "unknown_revocation_eval.csv", [security], write_root, ["experiment", "profile", "checkpoint"], SECURITY_FIELDS)
    upsert_csv(write_root / "results" / "drift_guardrails.csv", [drift], write_root, ["experiment", "profile", "checkpoint"], DRIFT_FIELDS)
    upsert_csv(write_root / "results" / "checkpoint_trace_eval.csv", [trace], write_root, ["experiment", "profile", "checkpoint"], TRACE_FIELDS)
    upsert_csv(write_root / "results" / "experiment_summary.csv", [summary], write_root, ["experiment", "profile", "checkpoint"], SUMMARY_FIELDS)


def update_skipped_e3_summary(config: Dict[str, Any], fallback_log: Sequence[str]) -> None:
    write_root = Path(config["write_root"]).resolve()
    for experiment in [EXPERIMENT_E3_10, EXPERIMENT_E3_20]:
        row = {
            "experiment": experiment,
            "profile": "default",
            "checkpoint": None,
            "status": "skipped_hardpair_bank_unavailable",
            "actually_trained": False,
            "actually_evaluated": False,
            "frozen_d4_eer": None,
            "full1024_eer": None,
            "allpairs_eer": None,
            "overlap_proxy": None,
            "unknown_key_eer": None,
            "revocation": None,
            "security_eval_mode": None,
            "bit_flip_vs_R0": None,
            "selected_bit_flip_vs_R0": None,
            "minimum_pass": False,
            "deploy_candidate": False,
            "diagnostic_candidate": False,
            "invalid_candidate": True,
            "guarded_score": None,
            "source": "; ".join(fallback_log) if fallback_log else "hardpair_bank_unavailable",
        }
        upsert_csv(write_root / "results" / "experiment_summary.csv", [row], write_root, ["experiment", "profile", "checkpoint"], SUMMARY_FIELDS)


def upsert_csv(path: Path, rows: Sequence[Dict[str, Any]], write_root: Path, key_fields: Sequence[str], fieldnames: List[str]) -> None:
    ensure_within_write_root(path, write_root)
    existing = [
        row
        for row in read_csv_rows(path)
        if row.get("experiment") in ALLOWED_EXPERIMENTS
    ]
    new_keys = {tuple(str(row.get(key)) for key in key_fields) for row in rows}
    kept = [row for row in existing if tuple(str(row.get(key)) for key in key_fields) not in new_keys]
    merged = kept + [dict(row) for row in rows]
    write_csv_rows(merged, path, write_root, fieldnames)


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def read_r0_anchor(config: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(config["write_root"]).resolve() / "results" / "r0_replay_eval.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def mean_or_none(values: Iterable[Any]) -> Optional[float]:
    parsed = [safe_float(v) for v in values]
    parsed = [v for v in parsed if v is not None]
    if not parsed:
        return None
    return float(np.mean(parsed))


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "null", "none", "nan"}:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def tensor_to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        return float(value.detach().cpu().item())
    return safe_float(value)


def load_json_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def candidate_payload_from_trace(trace: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not trace:
        return {}
    unavailable = trace.get("unavailable_metrics", [])
    if isinstance(unavailable, str):
        try:
            unavailable = json.loads(unavailable)
        except json.JSONDecodeError:
            unavailable = [{"metric": "unavailable_metrics", "value": None, "reason": unavailable}]
    return {
        "source": "CTM-Net-v1 best candidate selected from checkpoint_trace_eval.csv",
        "experiment": trace.get("experiment"),
        "profile": trace.get("profile"),
        "checkpoint": trace.get("checkpoint"),
        "frozen_d4_eer": safe_float(trace.get("frozen_d4_eer")),
        "full1024_eer": safe_float(trace.get("full1024_eer")),
        "allpairs_eer": safe_float(trace.get("allpairs_eer")),
        "overlap_proxy": safe_float(trace.get("overlap_proxy")),
        "unknown_key_eer": safe_float(trace.get("unknown_key_eer")),
        "revocation": safe_float(trace.get("revocation")),
        "security_eval_available": str(trace.get("security_eval_available")).lower() == "true",
        "security_eval_mode": trace.get("security_eval_mode"),
        "bit_flip_vs_R0": safe_float(trace.get("bit_flip_vs_R0")),
        "selected_bit_flip_vs_R0": safe_float(trace.get("selected_bit_flip_vs_R0")),
        "corrected_FA_count": safe_float(trace.get("corrected_FA_count")),
        "new_FA_count": safe_float(trace.get("new_FA_count")),
        "guarded_score": safe_float(trace.get("guarded_score")),
        "diagnostic_guarded_score": safe_float(trace.get("diagnostic_guarded_score")),
        "minimum_pass": str(trace.get("minimum_pass")).lower() == "true",
        "deploy_candidate": str(trace.get("deploy_candidate")).lower() == "true",
        "diagnostic_candidate": str(trace.get("diagnostic_candidate")).lower() == "true",
        "invalid_candidate": str(trace.get("invalid_candidate")).lower() == "true",
        "unavailable_metrics": unavailable,
    }


def empty_candidate_payload(anchor: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "source": "CTM-Net-v1 best candidate unavailable",
        "experiment": None,
        "profile": None,
        "checkpoint": None,
        "frozen_d4_eer": None,
        "full1024_eer": None,
        "allpairs_eer": None,
        "overlap_proxy": None,
        "unknown_key_eer": None,
        "revocation": None,
        "security_eval_available": False,
        "security_eval_mode": SECURITY_MODE_UNAVAILABLE,
        "bit_flip_vs_R0": None,
        "selected_bit_flip_vs_R0": None,
        "corrected_FA_count": None,
        "new_FA_count": None,
        "deploy_candidate": False,
        "diagnostic_candidate": False,
        "invalid_candidate": True,
        "unavailable_metrics": [{"metric": "best_candidate", "value": None, "reason": "No valid default candidate trace found."}],
        "r0_replay_valid": anchor.get("r0_replay_valid"),
    }


def collect_fallback_logs(config: Dict[str, Any]) -> List[str]:
    write_root = Path(config["write_root"]).resolve()
    logs: List[str] = []
    for path in write_root.glob("results/train_*_report.json"):
        payload = load_json_file(path)
        for item in payload.get("fallback_log", []):
            logs.append(str(item))
    return logs


def write_final_markdown_report(
    config: Dict[str, Any],
    decision: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
    trace_rows: Sequence[Mapping[str, Any]],
    rab_rows: Sequence[Mapping[str, Any]],
) -> Path:
    write_root = Path(config["write_root"]).resolve()
    path = write_root / "reports" / "ctm_net_v1_final_report.md"
    ensure_within_write_root(path, write_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    trained = [row for row in summary_rows if row.get("profile") == "default" and row.get("experiment") != EXPERIMENT_R0]
    best_exp = decision.get("best_experiment")
    lines = [
        "# CTM-Net-v1 Final Report",
        "",
        "## 1. Why CTM-Net",
        "CTM-Net-v1 tests whether the 1024-bit raw binary representation can be trained to be naturally friendlier to the Final-D4 / CTM selected-bit matching objective, instead of treating CTM only as a post-training selector.",
        "",
        "## 2. Difference From Final-D4 Post-Processing",
        "Final-D4 keeps the raw model fixed and selects/matches bits after training. CTM-Net-v1 keeps the deployment form unchanged, but adds selected-bit matching losses during ResNet34 / hash-head training.",
        "",
        "## 3. R0 Replay Anchor",
        f"R0 replay valid: {decision.get('r0_replay_valid')}. R0 EER: {decision.get('r0_replay_eer')}. Source baseline EER: {decision.get('baseline_eer')}.",
        "",
        "## 4. E1/E2/E3 Training Status",
    ]
    if trained:
        for row in trained:
            lines.append(
                f"- {row.get('experiment')} ({row.get('profile')}): trained={row.get('actually_trained')}, evaluated={row.get('actually_evaluated')}, frozen_d4_eer={row.get('frozen_d4_eer')}, checkpoint={row.get('checkpoint')}"
            )
    else:
        lines.append("- No default E1/E2/E3 training rows were available.")
    lines.extend(
        [
            "",
            "## 5. Best Experiment",
            f"Best experiment: {best_exp}. Best checkpoint: {decision.get('best_checkpoint')}. Best frozen D4 EER: {decision.get('best_frozen_d4_eer')}.",
            "",
            "## 6. Selected-Bit Loss Outcome",
            f"Best frozen D4 EER is {decision.get('best_frozen_d4_eer')} vs baseline {decision.get('baseline_eer')}. This determines whether selected-bit training improved the frozen D4 metric.",
            "",
            "## 7. Full1024 / Allpairs / Overlap Guardrails",
            f"Best full1024 EER: {decision.get('best_full1024_eer')}; allpairs EER: {decision.get('allpairs_eer')}; overlap proxy: {decision.get('overlap_proxy')}.",
            "",
            "## 8. Unknown / Revocation",
            f"unknown_key_eer={decision.get('unknown_key_eer')}, revocation={decision.get('revocation')}, security_eval_available={decision.get('security_eval_available')}, security_eval_mode={decision.get('security_eval_mode')}.",
            "",
            "Important limitation: E1/E2/E3 unknown/revocation metrics use `reused_final_d4_anchor`; they are not checkpoint-specific security evaluations.",
            "",
            "## 9. RAB Hard-Pairs",
        ]
    )
    if rab_rows:
        for row in rab_rows[:20]:
            lines.append(
                f"- {row.get('experiment')} {row.get('hardpair_type')}: available={row.get('available')}, pair_count={row.get('pair_count')}, movement_mean={row.get('movement_mean')}"
            )
    else:
        lines.append("- No RAB hardpair effect rows were available.")
    lines.extend(
        [
            "",
            "## 10. Candidate Decision",
            f"deploy_candidate={decision.get('deploy_candidate')}; strong_candidate={decision.get('strong_candidate')}; diagnostic_candidate={decision.get('diagnostic_candidate')}; invalid_candidate={decision.get('invalid_candidate')}.",
            "",
            "Because security_eval_mode is reused_final_d4_anchor for trained checkpoints, any improving checkpoint should be treated as diagnostic unless a checkpoint-specific unknown/revocation pipeline is run.",
            "",
            "## 11. Recommendations",
            f"recommend_ctm_net_v2_multikey={decision.get('recommend_ctm_net_v2_multikey')}",
            f"recommend_spatial_attention={decision.get('recommend_spatial_attention')}",
            f"recommend_rab_hardpair_distillation={decision.get('recommend_rab_hardpair_distillation')}",
            f"recommend_stop_ctm_net={decision.get('recommend_stop_ctm_net')}",
            f"stop_reason={decision.get('stop_reason')}",
            "",
            "## 12. Implemented / Actually Trained / Actually Evaluated / Unavailable",
            "Implemented:",
        ]
    )
    for item in decision.get("implemented", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append(f"Actually trained: {decision.get('actually_trained')}")
    lines.append(f"Actually evaluated: {decision.get('actually_evaluated')}")
    lines.append("")
    lines.append("Unavailable:")
    unavailable = decision.get("unavailable_metrics") or []
    if unavailable:
        for item in unavailable:
            lines.append(f"- {item}")
    else:
        lines.append("- No unavailable metrics for the selected best trace.")
    lines.append("")
    lines.append("## 13. Trace Rows")
    for row in trace_rows[-20:]:
        lines.append(
            f"- {row.get('experiment')} {row.get('profile')}: frozen={row.get('frozen_d4_eer')}, full1024={row.get('full1024_eer')}, allpairs={row.get('allpairs_eer')}, diagnostic={row.get('diagnostic_candidate')}, deploy={row.get('deploy_candidate')}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
