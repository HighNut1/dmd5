from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from metric_utils import (
    MethodAuditData,
    MethodTarget,
    PreparedD4Source,
    SelectedIndexPack,
    UNKNOWN_SCORE_COLUMNS,
    basename_or_empty,
    build_selected_index_pack,
    compute_distance_eer,
    compute_exact_per_bit_quality,
    compute_reliability_score,
    ensure_dir,
    format_float,
    hard_sign_binary,
    load_embedding_npz,
    load_json,
    load_module_from_path,
    prepare_d4_source,
    quantile_summary,
    run_model_inference_local,
    short_source_label,
    to_float,
    write_csv_rows,
)


def _load_stage2_model(checkpoint_path: str, config_path: str, builder_script: str) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    config = load_json(config_path, default={})
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    builder_module = load_module_from_path(
        f"unknown_key_audit_{Path(builder_script).stem}_{Path(checkpoint_path).stem}",
        builder_script,
        extra_sys_path=str(Path(builder_script).parent),
    )
    train_split = load_embedding_npz(config["train_embedding_path"], "train")
    device = torch.device("cpu")
    model = builder_module.build_group_model(checkpoint["group_cfg"], train_split.embedding_dim, device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint, config


def _build_baseline_context(config: dict[str, Any]) -> dict[str, Any]:
    paths = config["paths"]
    final_d4_cfg = load_json(paths["final_d4_config_json"], default={})
    selector_cfg = final_d4_cfg.get("selector", {})
    reliability_cfg = final_d4_cfg.get("reliability", {})
    matching_cfg = final_d4_cfg.get("matching", {})
    train_split = load_embedding_npz(paths["baseline_train_embeddings"], "train")
    test_split = load_embedding_npz(paths["baseline_test_embeddings"], "test")
    train_q = np.asarray(train_split.embeddings, dtype=np.float32)
    train_bits = hard_sign_binary(train_q)
    test_q = np.asarray(test_split.embeddings, dtype=np.float32)
    test_bits = hard_sign_binary(test_q)
    quality = compute_exact_per_bit_quality(train_q, train_bits, train_split)
    reliability = compute_reliability_score(
        quality["abs_confidence_mean"],
        quality["genuine_flip_rate"],
        w_conf=float(reliability_cfg.get("w_conf", 0.3)),
        w_stab=float(reliability_cfg.get("w_stab", 0.7)),
    )
    source = prepare_d4_source(test_split, test_bits, np.abs(test_q), confidence_power=float(matching_cfg.get("confidence_power", 2.0)))
    pack = build_selected_index_pack(
        source.users,
        reliability,
        seed_prefix=str(selector_cfg.get("seed_prefix", "stability")),
        num_seeds=int(selector_cfg.get("num_ctm_seeds", 100)),
        dim=int(source.dim),
        G=int(selector_cfg.get("G", 768)),
        eta=float(selector_cfg.get("eta", 0.04)),
        order=int(selector_cfg.get("order", 6)),
        burn_in=int(selector_cfg.get("burn_in", 100)),
    )
    return {
        "selector_cfg": selector_cfg,
        "reliability_cfg": reliability_cfg,
        "matching_cfg": matching_cfg,
        "train_split": train_split,
        "test_split": test_split,
        "reliability": reliability,
        "source": source,
        "pack": pack,
        "source_files": [paths["baseline_train_embeddings"], paths["baseline_test_embeddings"], paths["final_d4_config_json"]],
    }


def _row_values(
    method: MethodTarget,
    scenario: str,
    seed_id: int,
    enroll_user: str,
    probe_user: str,
    enroll_image: str,
    probe_image: str,
    label: str,
    score: float,
    threshold_source: str,
    source_file: str,
) -> list[Any]:
    return [
        method.method_id,
        method.method_name,
        method.method_family,
        scenario,
        "confidence_weighted_hamming",
        int(seed_id),
        f"seed_{int(seed_id):03d}",
        enroll_user,
        probe_user,
        basename_or_empty(enroll_image),
        basename_or_empty(probe_image),
        label,
        format_float(float(score)),
        "distance",
        threshold_source,
        source_file,
        "",
    ]


def _evaluate_method_scores(
    method: MethodTarget,
    *,
    split_data,
    source: PreparedD4Source,
    pack: SelectedIndexPack,
    score_writer: csv.writer,
    source_files: list[str],
    risk_candidate_cutoff: float,
) -> MethodAuditData:
    user_ids = np.asarray(source.sorted_user_ids, dtype=object)
    image_paths = np.asarray(source.sorted_paths, dtype=object)
    unknown_genuine_scores_parts: list[np.ndarray] = []
    unknown_impostor_scores_parts: list[np.ndarray] = []
    unknown_genuine_seed_parts: list[np.ndarray] = []
    unknown_impostor_seed_parts: list[np.ndarray] = []
    per_seed_unknown_eer: list[float] = []
    per_seed_unknown_thr: list[float] = []
    per_seed_stolen_eer: list[float] = []
    per_seed_stolen_thr: list[float] = []
    per_seed_records: list[dict[str, float]] = []
    risk_candidate_rows: list[dict[str, Any]] = []
    source_label = short_source_label(source_files)

    for seed_index in sorted(pack.correct.keys()):
        seed_genuine: list[np.ndarray] = []
        seed_stolen_impostor: list[np.ndarray] = []
        seed_unknown_impostor: list[np.ndarray] = []
        csv_rows: list[list[Any]] = []
        for target_user, indices in source.grouped.items():
            enroll_index = indices[0]
            tail = np.asarray(indices[1:], dtype=np.int64)
            attack = source.attack_probe_indices[target_user]
            selected = pack.correct[int(seed_index)][target_user]
            unknown_selected = pack.unknown[int(seed_index)][target_user]
            enroll_bits = source.binary[enroll_index, selected]
            enroll_conf = source.powered_confidence[enroll_index, selected]
            if tail.size:
                tail_bits = source.binary[tail][:, selected]
                tail_conf = source.powered_confidence[tail][:, selected]
                genuine_scores = (
                    np.sum((tail_bits != enroll_bits[None, :]).astype(np.float32) * np.minimum(tail_conf, enroll_conf[None, :]), axis=1)
                    / (np.sum(np.minimum(tail_conf, enroll_conf[None, :]), axis=1) + 1e-6)
                ).astype(np.float32, copy=False)
                seed_genuine.append(genuine_scores)
                unknown_genuine_scores_parts.append(genuine_scores)
                unknown_genuine_seed_parts.append(np.full(genuine_scores.shape[0], int(seed_index), dtype=np.int32))
                for local_idx, probe_index in enumerate(tail.tolist()):
                    csv_rows.append(
                        _row_values(
                            method,
                            "unknown_key",
                            seed_index,
                            str(user_ids[enroll_index]),
                            str(user_ids[probe_index]),
                            str(image_paths[enroll_index]),
                            str(image_paths[probe_index]),
                            "genuine_unknown",
                            float(genuine_scores[local_idx]),
                            "method_stolen_key_eer_threshold",
                            source_label,
                        )
                    )
            if attack.size:
                attack_bits = source.binary[attack][:, selected]
                attack_conf = source.powered_confidence[attack][:, selected]
                stolen_impostor = (
                    np.sum((attack_bits != enroll_bits[None, :]).astype(np.float32) * np.minimum(attack_conf, enroll_conf[None, :]), axis=1)
                    / (np.sum(np.minimum(attack_conf, enroll_conf[None, :]), axis=1) + 1e-6)
                ).astype(np.float32, copy=False)
                seed_stolen_impostor.append(stolen_impostor)
                unknown_attack_bits = source.binary[attack][:, unknown_selected]
                unknown_attack_conf = source.powered_confidence[attack][:, unknown_selected]
                unknown_impostor = (
                    np.sum((unknown_attack_bits != enroll_bits[None, :]).astype(np.float32) * np.minimum(unknown_attack_conf, enroll_conf[None, :]), axis=1)
                    / (np.sum(np.minimum(unknown_attack_conf, enroll_conf[None, :]), axis=1) + 1e-6)
                ).astype(np.float32, copy=False)
                seed_unknown_impostor.append(unknown_impostor)
                unknown_impostor_scores_parts.append(unknown_impostor)
                unknown_impostor_seed_parts.append(np.full(unknown_impostor.shape[0], int(seed_index), dtype=np.int32))
                for local_idx, probe_index in enumerate(attack.tolist()):
                    score_value = float(unknown_impostor[local_idx])
                    csv_rows.append(
                        _row_values(
                            method,
                            "unknown_key",
                            seed_index,
                            str(user_ids[enroll_index]),
                            str(user_ids[probe_index]),
                            str(image_paths[enroll_index]),
                            str(image_paths[probe_index]),
                            "impostor_unknown",
                            score_value,
                            "method_stolen_key_eer_threshold",
                            source_label,
                        )
                    )
                    if score_value <= float(risk_candidate_cutoff):
                        risk_candidate_rows.append(
                            {
                                "record_type": "pair",
                                "method_id": method.method_id,
                                "method_name": method.method_name,
                                "seed_id": int(seed_index),
                                "key_id": f"seed_{int(seed_index):03d}",
                                "enroll_user": str(user_ids[enroll_index]),
                                "probe_user": str(user_ids[probe_index]),
                                "enroll_image": basename_or_empty(image_paths[enroll_index]),
                                "probe_image": basename_or_empty(image_paths[probe_index]),
                                "label": "impostor_unknown",
                                "score": score_value,
                                "tau_deploy": math.nan,
                                "margin_to_threshold": math.nan,
                                "risk_type": "",
                                "source_file": source_label,
                                "notes": "",
                                "num_accepted_unknown": math.nan,
                                "num_near_threshold_unknown": math.nan,
                                "num_unique_seed_with_risk": math.nan,
                                "num_unique_key_with_risk": math.nan,
                                "num_unique_user_pair_with_risk": math.nan,
                                "risk_concentration_notes": "",
                            }
                        )
        if csv_rows:
            score_writer.writerows(csv_rows)
        genuine_seed = np.concatenate(seed_genuine).astype(np.float32, copy=False) if seed_genuine else np.asarray([], dtype=np.float32)
        stolen_seed = np.concatenate(seed_stolen_impostor).astype(np.float32, copy=False) if seed_stolen_impostor else np.asarray([], dtype=np.float32)
        unknown_seed = np.concatenate(seed_unknown_impostor).astype(np.float32, copy=False) if seed_unknown_impostor else np.asarray([], dtype=np.float32)
        unknown_eer = compute_distance_eer(genuine_seed, unknown_seed)
        stolen_eer = compute_distance_eer(genuine_seed, stolen_seed)
        per_seed_unknown_eer.append(float(unknown_eer["eer"]))
        per_seed_unknown_thr.append(float(unknown_eer["eer_threshold"]))
        per_seed_stolen_eer.append(float(stolen_eer["eer"]))
        per_seed_stolen_thr.append(float(stolen_eer["eer_threshold"]))
        per_seed_records.append(
            {
                "unknown_eer": float(unknown_eer["eer"]),
                "unknown_thr": float(unknown_eer["eer_threshold"]),
                "stolen_eer": float(stolen_eer["eer"]),
                "stolen_thr": float(stolen_eer["eer_threshold"]),
            }
        )

    unknown_genuine_scores = np.concatenate(unknown_genuine_scores_parts).astype(np.float32, copy=False) if unknown_genuine_scores_parts else np.asarray([], dtype=np.float32)
    unknown_impostor_scores = np.concatenate(unknown_impostor_scores_parts).astype(np.float32, copy=False) if unknown_impostor_scores_parts else np.asarray([], dtype=np.float32)
    unknown_genuine_seed_ids = np.concatenate(unknown_genuine_seed_parts).astype(np.int32, copy=False) if unknown_genuine_seed_parts else np.asarray([], dtype=np.int32)
    unknown_impostor_seed_ids = np.concatenate(unknown_impostor_seed_parts).astype(np.int32, copy=False) if unknown_impostor_seed_parts else np.asarray([], dtype=np.int32)
    tau_deploy = float(np.mean(per_seed_stolen_thr)) if per_seed_stolen_thr else math.nan

    per_seed_unknown_genuine_accept: list[float] = []
    per_seed_unknown_impostor_accept: list[float] = []
    per_seed_unknown_all_accept: list[float] = []
    for seed_index in range(len(per_seed_records)):
        genuine_mask = unknown_genuine_seed_ids == seed_index
        impostor_mask = unknown_impostor_seed_ids == seed_index
        genuine_scores_seed = unknown_genuine_scores[genuine_mask]
        impostor_scores_seed = unknown_impostor_scores[impostor_mask]
        if genuine_scores_seed.size:
            per_seed_unknown_genuine_accept.append(float(np.mean(genuine_scores_seed <= tau_deploy)))
        else:
            per_seed_unknown_genuine_accept.append(math.nan)
        if impostor_scores_seed.size:
            per_seed_unknown_impostor_accept.append(float(np.mean(impostor_scores_seed <= tau_deploy)))
        else:
            per_seed_unknown_impostor_accept.append(math.nan)
        merged = np.concatenate([genuine_scores_seed, impostor_scores_seed]) if genuine_scores_seed.size or impostor_scores_seed.size else np.asarray([], dtype=np.float32)
        per_seed_unknown_all_accept.append(float(np.mean(merged <= tau_deploy)) if merged.size else math.nan)

    return MethodAuditData(
        method_id=method.method_id,
        method_name=method.method_name,
        method_family=method.method_family,
        source_mode="score_records_reconstructed",
        source_files=source_files,
        score_direction="distance",
        unknown_genuine_scores=unknown_genuine_scores,
        unknown_impostor_scores=unknown_impostor_scores,
        unknown_genuine_seed_ids=unknown_genuine_seed_ids,
        unknown_impostor_seed_ids=unknown_impostor_seed_ids,
        per_seed_unknown_eer=np.asarray(per_seed_unknown_eer, dtype=np.float64),
        per_seed_unknown_eer_threshold=np.asarray(per_seed_unknown_thr, dtype=np.float64),
        per_seed_stolen_eer=np.asarray(per_seed_stolen_eer, dtype=np.float64),
        per_seed_stolen_eer_threshold=np.asarray(per_seed_stolen_thr, dtype=np.float64),
        per_seed_unknown_genuine_accept_rate=np.asarray(per_seed_unknown_genuine_accept, dtype=np.float64),
        per_seed_unknown_impostor_accept_rate=np.asarray(per_seed_unknown_impostor_accept, dtype=np.float64),
        per_seed_unknown_all_accept_rate=np.asarray(per_seed_unknown_all_accept, dtype=np.float64),
        tau_deploy=tau_deploy,
        unknown_record_count=int(unknown_genuine_scores.size + unknown_impostor_scores.size),
        risk_candidate_rows=risk_candidate_rows,
        notes=[f"reconstructed_from={source_label}", f"num_seeds={len(per_seed_unknown_eer)}"],
    )


def _reconstruct_main_ctm(method: MethodTarget, config: dict[str, Any], base_context: dict[str, Any], score_writer: csv.writer) -> MethodAuditData:
    return _evaluate_method_scores(
        method,
        split_data=base_context["test_split"],
        source=base_context["source"],
        pack=base_context["pack"],
        score_writer=score_writer,
        source_files=base_context["source_files"],
        risk_candidate_cutoff=float(config["risk_candidate_cutoff"]),
    )


def _reconstruct_raw_method(
    method: MethodTarget,
    *,
    train_embeddings_path: str,
    test_embeddings_path: str,
    base_context: dict[str, Any],
    config: dict[str, Any],
    score_writer: csv.writer,
) -> MethodAuditData:
    train_split = load_embedding_npz(train_embeddings_path, "train")
    test_split = load_embedding_npz(test_embeddings_path, "test")
    test_q = np.asarray(test_split.embeddings, dtype=np.float32)
    test_bits = hard_sign_binary(test_q)
    source = prepare_d4_source(
        test_split,
        test_bits,
        np.abs(test_q),
        confidence_power=float(base_context["matching_cfg"].get("confidence_power", 2.0)),
    )
    return _evaluate_method_scores(
        method,
        split_data=test_split,
        source=source,
        pack=base_context["pack"],
        score_writer=score_writer,
        source_files=[train_embeddings_path, test_embeddings_path, *base_context["source_files"]],
        risk_candidate_cutoff=float(config["risk_candidate_cutoff"]),
    )


def _reconstruct_stage2_method(
    method: MethodTarget,
    *,
    checkpoint_path: str,
    config_path: str,
    builder_script: str,
    config: dict[str, Any],
    score_writer: csv.writer,
) -> MethodAuditData:
    model, checkpoint, stage_cfg = _load_stage2_model(checkpoint_path, config_path, builder_script)
    train_split = load_embedding_npz(stage_cfg["train_embedding_path"], "train")
    test_split = load_embedding_npz(stage_cfg["test_embedding_path_primary"], "test")
    device = torch.device("cpu")
    train_q, train_bits = run_model_inference_local(model, train_split.embeddings, device=device)
    test_q, test_bits = run_model_inference_local(model, test_split.embeddings, device=device)
    quality = compute_exact_per_bit_quality(train_q, train_bits, train_split)
    d4_cfg = stage_cfg["d4_selector"]
    reliability = compute_reliability_score(
        quality["abs_confidence_mean"],
        quality["genuine_flip_rate"],
        w_conf=float(d4_cfg.get("w_conf", 0.3)),
        w_stab=float(d4_cfg.get("w_stab", 0.7)),
    )
    source = prepare_d4_source(
        test_split,
        test_bits,
        np.abs(test_q),
        confidence_power=float(d4_cfg.get("confidence_power", 2.0)),
    )
    pack = build_selected_index_pack(
        source.users,
        reliability,
        seed_prefix=str(d4_cfg.get("seed_prefix", "stability")),
        num_seeds=int(d4_cfg.get("num_ctm_seeds", 100)),
        dim=int(source.dim),
        G=int(d4_cfg.get("G", 768)),
        eta=float(d4_cfg.get("eta", 0.04)),
        order=int(d4_cfg.get("order", 6)),
        burn_in=int(d4_cfg.get("burn_in", 100)),
    )
    return _evaluate_method_scores(
        method,
        split_data=test_split,
        source=source,
        pack=pack,
        score_writer=score_writer,
        source_files=[checkpoint_path, config_path, stage_cfg["train_embedding_path"], stage_cfg["test_embedding_path_primary"]],
        risk_candidate_cutoff=float(config["risk_candidate_cutoff"]),
    )


def _summary_only_method(method: MethodTarget, note: str) -> MethodAuditData:
    return MethodAuditData(
        method_id=method.method_id,
        method_name=method.method_name,
        method_family=method.method_family,
        source_mode="summary_only",
        source_files=[],
        notes=[note],
    )


def _build_unknown_score_summary_row(method: MethodTarget, audit_data: MethodAuditData) -> dict[str, Any]:
    reference_unknown = to_float(method.metrics.get("unknown_key_eer"))
    if audit_data.source_mode == "summary_only" or audit_data.unknown_genuine_scores is None or audit_data.unknown_impostor_scores is None:
        return {
            "method_id": method.method_id,
            "method_name": method.method_name,
            "num_unknown_genuine": math.nan,
            "num_unknown_impostor": math.nan,
            "unknown_key_eer_observed": reference_unknown,
            "unknown_key_eer_reference": reference_unknown,
            "unknown_eer_reproduced": False,
            "eer_threshold": math.nan,
            "unknown_genuine_mean": math.nan,
            "unknown_genuine_p1": math.nan,
            "unknown_genuine_p5": math.nan,
            "unknown_genuine_p50": math.nan,
            "unknown_genuine_p95": math.nan,
            "unknown_impostor_mean": math.nan,
            "unknown_impostor_p1": math.nan,
            "unknown_impostor_p5": math.nan,
            "unknown_impostor_p50": math.nan,
            "unknown_impostor_p95": math.nan,
            "source_mode": audit_data.source_mode,
            "notes": ";".join(audit_data.notes),
        }
    genuine = audit_data.unknown_genuine_scores.astype(np.float64, copy=False)
    impostor = audit_data.unknown_impostor_scores.astype(np.float64, copy=False)
    observed = float(np.mean(audit_data.per_seed_unknown_eer)) if audit_data.per_seed_unknown_eer is not None and audit_data.per_seed_unknown_eer.size else math.nan
    threshold_mean = float(np.mean(audit_data.per_seed_unknown_eer_threshold)) if audit_data.per_seed_unknown_eer_threshold is not None and audit_data.per_seed_unknown_eer_threshold.size else math.nan
    return {
        "method_id": method.method_id,
        "method_name": method.method_name,
        "num_unknown_genuine": int(genuine.size),
        "num_unknown_impostor": int(impostor.size),
        "unknown_key_eer_observed": observed,
        "unknown_key_eer_reference": reference_unknown,
        "unknown_eer_reproduced": abs(observed - reference_unknown) <= 1e-4 if observed == observed and reference_unknown == reference_unknown else False,
        "eer_threshold": threshold_mean,
        "unknown_genuine_mean": float(np.mean(genuine)) if genuine.size else math.nan,
        "unknown_genuine_p1": float(np.quantile(genuine, 0.01)) if genuine.size else math.nan,
        "unknown_genuine_p5": float(np.quantile(genuine, 0.05)) if genuine.size else math.nan,
        "unknown_genuine_p50": float(np.quantile(genuine, 0.50)) if genuine.size else math.nan,
        "unknown_genuine_p95": float(np.quantile(genuine, 0.95)) if genuine.size else math.nan,
        "unknown_impostor_mean": float(np.mean(impostor)) if impostor.size else math.nan,
        "unknown_impostor_p1": float(np.quantile(impostor, 0.01)) if impostor.size else math.nan,
        "unknown_impostor_p5": float(np.quantile(impostor, 0.05)) if impostor.size else math.nan,
        "unknown_impostor_p50": float(np.quantile(impostor, 0.50)) if impostor.size else math.nan,
        "unknown_impostor_p95": float(np.quantile(impostor, 0.95)) if impostor.size else math.nan,
        "source_mode": audit_data.source_mode,
        "notes": ";".join(audit_data.notes),
    }


def _build_quantile_rows(method: MethodTarget, audit_data: MethodAuditData) -> list[dict[str, Any]]:
    if audit_data.source_mode == "summary_only" or audit_data.unknown_genuine_scores is None or audit_data.unknown_impostor_scores is None:
        return []
    rows: list[dict[str, Any]] = []
    for label, values in [
        ("genuine_unknown", audit_data.unknown_genuine_scores),
        ("impostor_unknown", audit_data.unknown_impostor_scores),
    ]:
        row = {"method_id": method.method_id, "scenario": "unknown_key", "label": label}
        row.update(quantile_summary(np.asarray(values, dtype=np.float64)))
        rows.append(row)
    return rows


def collect_unknown_scores(config: dict[str, Any], targets: list[MethodTarget], base_dir: str | Path) -> tuple[dict[str, MethodAuditData], list[dict[str, Any]], list[dict[str, Any]], bool]:
    base_path = Path(base_dir)
    results_dir = ensure_dir(base_path / "results")
    score_records_path = results_dir / "unknown_score_records.csv"
    base_context = _build_baseline_context(config)
    audit_data_map: dict[str, MethodAuditData] = {}
    score_records_available = False
    with score_records_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(UNKNOWN_SCORE_COLUMNS)
        for method in targets:
            try:
                if method.method_id == "main_reliability_chaotic_ctm":
                    audit_data = _reconstruct_main_ctm(method, config, base_context, writer)
                elif method.method_id == "freezebn_shortstep_best":
                    audit_data = _reconstruct_raw_method(
                        method,
                        train_embeddings_path=config["paths"]["freezebn_train_embeddings"],
                        test_embeddings_path=config["paths"]["freezebn_test_embeddings"],
                        base_context=base_context,
                        config=config,
                        score_writer=writer,
                    )
                elif method.method_id == "light_rank_imp_tail_point":
                    audit_data = _reconstruct_raw_method(
                        method,
                        train_embeddings_path=config["paths"]["rankimp_train_embeddings"],
                        test_embeddings_path=config["paths"]["rankimp_test_embeddings"],
                        base_context=base_context,
                        config=config,
                        score_writer=writer,
                    )
                elif method.method_id == "postprocess_correction_low_eer_unsafe":
                    audit_data = _reconstruct_stage2_method(
                        method,
                        checkpoint_path=config["paths"]["stage2_binaryhead_checkpoint"],
                        config_path=config["paths"]["stage2_binaryhead_config_json"],
                        builder_script="/root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage2-BinaryHead/train_stage2_binary_head.py",
                        config=config,
                        score_writer=writer,
                    )
                elif method.method_id == "postprocess_correction_safe_refine":
                    audit_data = _reconstruct_stage2_method(
                        method,
                        checkpoint_path=config["paths"]["stage2_refine_checkpoint"],
                        config_path=config["paths"]["stage2_refine_config_json"],
                        builder_script="/root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage2-Refine/train_stage2_refine.py",
                        config=config,
                        score_writer=writer,
                    )
                else:
                    audit_data = _summary_only_method(method, "unknown_method_mapping_missing")
            except Exception as exc:
                audit_data = _summary_only_method(method, f"reconstruction_failed:{exc}")
            audit_data_map[method.method_id] = audit_data
            if audit_data.source_mode != "summary_only":
                score_records_available = True

    summary_rows = [_build_unknown_score_summary_row(method, audit_data_map[method.method_id]) for method in targets]
    write_csv_rows(results_dir / "unknown_score_summary.csv", list(summary_rows[0].keys()) if summary_rows else [], summary_rows)

    quantile_rows: list[dict[str, Any]] = []
    for method in targets:
        quantile_rows.extend(_build_quantile_rows(method, audit_data_map[method.method_id]))
    if quantile_rows:
        write_csv_rows(results_dir / "unknown_quantile_summary.csv", list(quantile_rows[0].keys()), quantile_rows)
    else:
        write_csv_rows(results_dir / "unknown_quantile_summary.csv", ["method_id", "scenario", "label", "n"], [])

    return audit_data_map, summary_rows, quantile_rows, score_records_available
