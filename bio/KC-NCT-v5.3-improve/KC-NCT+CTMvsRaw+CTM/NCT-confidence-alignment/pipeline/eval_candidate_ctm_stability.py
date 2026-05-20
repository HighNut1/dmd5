from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent
REPO_ROOT = BIO_ROOT.parent
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1"

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.append(str(EXPERIMENT_ROOT))

from config import EvalConfig
from chaos_nn.key_encoder import HashKeyGenerator
from data.protocol import (
    binary_hamming_distance,
    compare_distance_sets,
    group_records_by_user,
    load_embedding_records,
)
from eval.ctm_hybrid import confidence_hamming_distance, evaluate_kcnct_ctm_checkpoint, generate_ctm_key_indices
from eval.common import _record_embedding, build_model_from_checkpoint
from pipeline.common import save_json


DEFAULT_CTM_CHECKPOINT = V1_ROOT / "checkpoints" / "kc_nct_ctm1024_binstrong_stage1_best.pth"


def metric_row(
    summary: dict[str, object],
    seed_index: int,
    ctm_master_key: str,
    layer_diagnostics: dict[str, object] | None = None,
) -> dict[str, float | int | str]:
    ctm = summary["ctm"]
    basic = ctm["basic_ctm"]
    same_key = ctm["same_key"]
    unknown = ctm["unknown_key"]
    stolen = ctm["stolen_key"]
    revocation = ctm["revocation"]
    selected_flip = ctm.get("selected_bit_flip", {})
    same_key_genuine = float(same_key["positive"]["mean"])
    same_key_impostor = float(same_key["impostor"]["mean"])
    row: dict[str, float | int | str] = {
        "seed_index": int(seed_index),
        "ctm_master_key": str(ctm_master_key),
        "basic_eer": float(basic["eer"]),
        "basic_auc": float(basic["auc"]),
        "basic_genuine_mean": float(basic["positive"]["mean"]),
        "basic_impostor_mean": float(basic["impostor"]["mean"]),
        "same_key_eer": float(same_key["eer"]),
        "same_key_genuine_mean": same_key_genuine,
        "same_key_impostor_mean": same_key_impostor,
        "unknown_key_eer": float(unknown["eer"]),
        "unknown_attack_mean": float(unknown["attack"]["mean"]),
        "stolen_key_eer": float(stolen["eer"]),
        "stolen_attack_mean": float(stolen["attack"]["mean"]),
        "revocation_mated_mean": float(revocation["mated_cross_version"]["mean"]),
        "revocation_unlinkability": float(revocation["unlinkability_score"]),
        "ctm_selected_genuine_mean": same_key_genuine,
        "ctm_selected_impostor_mean": same_key_impostor,
        "ctm_selected_gap": float(same_key_impostor - same_key_genuine),
        "ctm_selected_eer": float(same_key["eer"]),
        "selected_bit_flip_mean": float(selected_flip.get("mean", float("nan"))),
        "selected_bit_flip_std": float(selected_flip.get("std", float("nan"))),
    }
    if layer_diagnostics is not None:
        for key, value in layer_diagnostics.items():
            if isinstance(value, (int, float)):
                row[key] = value
    return row


def aggregate(rows: list[dict[str, float | int | str]]) -> dict[str, dict[str, float]]:
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if key not in {"seed_index", "ctm_master_key"} and isinstance(value, (int, float))
    ]
    output: dict[str, dict[str, float]] = {}
    for key in numeric_keys:
        values = [float(row[key]) for row in rows]
        output[key] = {
            "mean": float(mean(values)),
            "std": float(pstdev(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }
    return output


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_per_bit_flip(mismatch_count: np.ndarray, pair_count: int) -> dict[str, float | int]:
    if int(pair_count) <= 0:
        rates = np.asarray([], dtype=np.float32)
    else:
        rates = (np.asarray(mismatch_count, dtype=np.float64) / float(pair_count)).astype(np.float32)
    if rates.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "top10_percent_mean": float("nan"),
            "num_bits": 0,
            "num_genuine_pairs": int(pair_count),
        }
    top_count = max(1, int(np.ceil(0.10 * int(rates.size))))
    return {
        "mean": float(np.mean(rates)),
        "std": float(np.std(rates)),
        "top10_percent_mean": float(np.mean(np.sort(rates)[-top_count:])),
        "num_bits": int(rates.size),
        "num_genuine_pairs": int(pair_count),
    }


def collect_same_key_binary_metrics(grouped, bits_for) -> tuple[dict[str, object], dict[str, float | int]]:
    genuine: list[float] = []
    impostor: list[float] = []
    mismatch_count: np.ndarray | None = None
    pair_count = 0
    enrollment = {
        user_id: bits_for(items[0], user_id)
        for user_id, items in grouped.items()
    }
    for target_user_id, items in grouped.items():
        enroll_bits = enrollment[target_user_id]
        if mismatch_count is None:
            mismatch_count = np.zeros(int(enroll_bits.shape[0]), dtype=np.float64)
        for probe in items[1:]:
            probe_bits = bits_for(probe, target_user_id)
            mismatch = enroll_bits != probe_bits
            genuine.append(float(np.mean(mismatch)))
            mismatch_count += mismatch.astype(np.float64)
            pair_count += 1

        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[1:]:
                probe_bits = bits_for(probe, target_user_id)
                impostor.append(binary_hamming_distance(enroll_bits, probe_bits))

    if mismatch_count is None:
        mismatch_count = np.asarray([], dtype=np.float64)
    metrics = compare_distance_sets(
        np.asarray(genuine, dtype=np.float32),
        np.asarray(impostor, dtype=np.float32),
        negative_name="impostor",
    )
    return metrics, summarize_per_bit_flip(mismatch_count, pair_count)


def collect_same_key_template_metrics(grouped, template_for, distance_fn) -> dict[str, object]:
    genuine: list[float] = []
    impostor: list[float] = []
    enrollment = {
        user_id: template_for(items[0], user_id)
        for user_id, items in grouped.items()
    }
    for target_user_id, items in grouped.items():
        enroll_template = enrollment[target_user_id]
        for probe in items[1:]:
            genuine.append(float(distance_fn(enroll_template, template_for(probe, target_user_id))))

        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[1:]:
                impostor.append(float(distance_fn(enroll_template, template_for(probe, target_user_id))))

    return compare_distance_sets(
        np.asarray(genuine, dtype=np.float32),
        np.asarray(impostor, dtype=np.float32),
        negative_name="impostor",
    )


def flatten_distance_metric(metric: dict[str, object]) -> dict[str, float]:
    genuine = float(metric["positive"]["mean"])
    impostor = float(metric["impostor"]["mean"])
    return {
        "genuine_mean": genuine,
        "impostor_mean": impostor,
        "gap": float(impostor - genuine),
        "eer": float(metric["eer"]),
    }


def flatten_layer_diagnostics(
    raw_full: dict[str, object],
    raw_bits: dict[str, float | int],
    kcnct_full: dict[str, object],
    kcnct_bits: dict[str, float | int],
    bit_balance: float,
) -> dict[str, float | int]:
    raw_genuine = float(raw_full["positive"]["mean"])
    raw_impostor = float(raw_full["impostor"]["mean"])
    kcnct_genuine = float(kcnct_full["positive"]["mean"])
    kcnct_impostor = float(kcnct_full["impostor"]["mean"])
    return {
        "raw_full1024_genuine_mean": raw_genuine,
        "raw_full1024_impostor_mean": raw_impostor,
        "raw_full1024_gap": float(raw_impostor - raw_genuine),
        "raw_full1024_eer": float(raw_full["eer"]),
        "kcnct_full1024_binary_genuine_mean": kcnct_genuine,
        "kcnct_full1024_binary_impostor_mean": kcnct_impostor,
        "kcnct_full1024_gap": float(kcnct_impostor - kcnct_genuine),
        "kcnct_full1024_eer": float(kcnct_full["eer"]),
        "raw_per_bit_flip_mean": float(raw_bits["mean"]),
        "raw_per_bit_flip_std": float(raw_bits["std"]),
        "raw_per_bit_flip_top10_percent_mean": float(raw_bits["top10_percent_mean"]),
        "kcnct_per_bit_flip_mean": float(kcnct_bits["mean"]),
        "kcnct_per_bit_flip_std": float(kcnct_bits["std"]),
        "kcnct_per_bit_flip_top10_percent_mean": float(kcnct_bits["top10_percent_mean"]),
        "bit_balance": float(bit_balance),
    }


def compute_full1024_layer_diagnostics(
    checkpoint: Path,
    embeddings_path: Path,
    chaos_master_key: str,
    version_id: str,
    device: torch.device | None,
    max_records: int,
) -> dict[str, object]:
    model, payload, runtime_device = build_model_from_checkpoint(Path(checkpoint), device=device)
    embedding_cfg = payload.get("embedding_config", {})
    use_normalized_embedding = bool(embedding_cfg.get("use_normalized_embedding", True))
    key_dim = int(payload["model_config"]["key_dim"])
    key_generator = HashKeyGenerator(key_dim=key_dim, master_key=chaos_master_key)
    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)

    raw_cache: dict[str, np.ndarray] = {}

    def raw_bits_for(record, user_id: str) -> np.ndarray:
        del user_id
        cache_key = str(record.image_path)
        if cache_key not in raw_cache:
            raw_cache[cache_key] = (np.asarray(record.embedding, dtype=np.float32) >= 0.0).astype(np.uint8)
        return raw_cache[cache_key]

    kcnct_cache: dict[tuple[str, str], np.ndarray] = {}

    def kcnct_bits_for(record, user_id: str) -> np.ndarray:
        cache_key = (str(record.image_path), str(user_id))
        if cache_key not in kcnct_cache:
            z_np = _record_embedding(record, use_normalized_embedding)
            key_np = key_generator.key(user_id, version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(runtime_device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(runtime_device)
            with torch.no_grad():
                outputs = model(z, key_vec, return_trajectory=False)
            binary = outputs["binary_template"].squeeze(0).detach().cpu().numpy()
            kcnct_cache[cache_key] = (binary > 0.0).astype(np.uint8, copy=False)
        return kcnct_cache[cache_key]

    raw_full, raw_per_bit = collect_same_key_binary_metrics(grouped, raw_bits_for)
    kcnct_full, kcnct_per_bit = collect_same_key_binary_metrics(grouped, kcnct_bits_for)
    own_user_bits = np.stack([kcnct_bits_for(record, record.user_id) for record in records], axis=0).astype(np.float32)
    signed_mean = np.mean(own_user_bits * 2.0 - 1.0, axis=0)
    bit_balance = float(np.mean(1.0 - np.abs(signed_mean)))
    flat = flatten_layer_diagnostics(raw_full, raw_per_bit, kcnct_full, kcnct_per_bit, bit_balance)
    return {
        **flat,
        "raw_full1024": raw_full,
        "kcnct_full1024_binary": kcnct_full,
        "raw_per_bit_flip": raw_per_bit,
        "kcnct_per_bit_flip": kcnct_per_bit,
        "num_records": int(len(records)),
        "num_users": int(len(grouped)),
        "checkpoint": str(checkpoint),
        "embeddings_path": str(embeddings_path),
        "note": "Full1024 metrics use same-key protocol; per-bit top10 is the mean of the most unstable 10% bits.",
    }


def compute_debug_layer_mode_metrics(
    checkpoint: Path,
    embeddings_path: Path,
    chaos_master_key: str,
    ctm_master_key: str,
    version_id: str,
    select_bits: int,
    confidence_power: float,
    device: torch.device | None,
    max_records: int,
) -> dict[str, object]:
    model, payload, runtime_device = build_model_from_checkpoint(Path(checkpoint), device=device)
    embedding_cfg = payload.get("embedding_config", {})
    use_normalized_embedding = bool(embedding_cfg.get("use_normalized_embedding", True))
    key_dim = int(payload["model_config"]["key_dim"])
    key_generator = HashKeyGenerator(key_dim=key_dim, master_key=chaos_master_key)
    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)

    raw_cache: dict[str, np.ndarray] = {}
    output_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def raw_bits_for(record, user_id: str) -> np.ndarray:
        del user_id
        cache_key = str(record.image_path)
        if cache_key not in raw_cache:
            raw_cache[cache_key] = (np.asarray(record.embedding, dtype=np.float32) >= 0.0).astype(np.uint8)
        return raw_cache[cache_key]

    def outputs_for(record, user_id: str) -> dict[str, np.ndarray]:
        cache_key = (str(record.image_path), str(user_id))
        if cache_key not in output_cache:
            z_np = _record_embedding(record, use_normalized_embedding)
            key_np = key_generator.key(user_id, version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(runtime_device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(runtime_device)
            with torch.no_grad():
                outputs = model(z, key_vec, return_trajectory=False)
            binary_template = outputs["binary_template"].squeeze(0).detach().cpu().numpy()
            quant_logits = outputs["quant_logits"].squeeze(0).detach().cpu().numpy()
            protected_embedding = outputs["protected_embedding"].squeeze(0).detach().cpu().numpy()
            output_cache[cache_key] = {
                "binary_template_bits": (binary_template > 0.0).astype(np.uint8, copy=False),
                "quant_logits_bits": (quant_logits >= 0.0).astype(np.uint8, copy=False),
                "protected_embedding_bits": (protected_embedding >= 0.0).astype(np.uint8, copy=False),
                "quant_logits_confidence": np.clip(np.abs(quant_logits).astype(np.float32, copy=False), a_min=1e-6, a_max=None),
            }
        return output_cache[cache_key]

    def kcnct_binary_template_bits_for(record, user_id: str) -> np.ndarray:
        return outputs_for(record, user_id)["binary_template_bits"]

    def quant_logits_bits_for(record, user_id: str) -> np.ndarray:
        return outputs_for(record, user_id)["quant_logits_bits"]

    def protected_embedding_bits_for(record, user_id: str) -> np.ndarray:
        return outputs_for(record, user_id)["protected_embedding_bits"]

    def selected_indices(user_id: str) -> np.ndarray:
        total_bits = int(payload["model_config"]["template_dim"])
        return generate_ctm_key_indices(
            user_id=user_id,
            version_id=version_id,
            total_bits=total_bits,
            select_bits=int(select_bits),
            master_key=ctm_master_key,
            sort_indices=True,
            selector_mode="random",
        )

    selected_index_cache: dict[str, np.ndarray] = {}

    def selected_binary_template_for(record, user_id: str) -> np.ndarray:
        if user_id not in selected_index_cache:
            selected_index_cache[user_id] = selected_indices(user_id)
        return kcnct_binary_template_bits_for(record, user_id)[selected_index_cache[user_id]]

    def selected_binary_template_conf_for(record, user_id: str) -> dict[str, np.ndarray]:
        if user_id not in selected_index_cache:
            selected_index_cache[user_id] = selected_indices(user_id)
        outputs = outputs_for(record, user_id)
        indices = selected_index_cache[user_id]
        confidence = outputs["quant_logits_confidence"][indices]
        if float(confidence_power) != 1.0:
            confidence = np.power(np.clip(confidence, a_min=1e-6, a_max=None), float(confidence_power))
        return {
            "bits": outputs["binary_template_bits"][indices],
            "confidence": confidence.astype(np.float32, copy=False),
        }

    raw_full, _raw_bits = collect_same_key_binary_metrics(grouped, raw_bits_for)
    binary_template_full, _binary_bits = collect_same_key_binary_metrics(grouped, kcnct_binary_template_bits_for)
    quant_logits_full, _quant_bits = collect_same_key_binary_metrics(grouped, quant_logits_bits_for)
    protected_embedding_full, _protected_bits = collect_same_key_binary_metrics(grouped, protected_embedding_bits_for)
    selected_unweighted = collect_same_key_template_metrics(
        grouped,
        selected_binary_template_for,
        binary_hamming_distance,
    )
    selected_confidence = collect_same_key_template_metrics(
        grouped,
        selected_binary_template_conf_for,
        confidence_hamming_distance,
    )

    return {
        "checkpoint": str(checkpoint),
        "embeddings_path": str(embeddings_path),
        "num_records": int(len(records)),
        "num_users": int(len(grouped)),
        "select_bits": int(select_bits),
        "confidence_power": float(confidence_power),
        "selected_confidence_source": "abs(output['quant_logits'])",
        "raw_full1024_ordinary_hamming": flatten_distance_metric(raw_full),
        "kcnct_binary_template_full1024_ordinary_hamming": flatten_distance_metric(binary_template_full),
        "quant_logits_sign_full1024_ordinary_hamming": flatten_distance_metric(quant_logits_full),
        "protected_embedding_sign_full1024_ordinary_hamming": flatten_distance_metric(protected_embedding_full),
        "kcnct_binary_template_selected_unweighted_hamming": flatten_distance_metric(selected_unweighted),
        "kcnct_binary_template_selected_confidence_weighted_hamming": flatten_distance_metric(selected_confidence),
    }


def print_debug_layer_mode_metrics(debug_metrics: dict[str, object]) -> None:
    print("debug layer-mode metrics")
    print(f"checkpoint={debug_metrics['checkpoint']}")
    print(f"records={debug_metrics['num_records']} users={debug_metrics['num_users']}")
    names = [
        "raw_full1024_ordinary_hamming",
        "kcnct_binary_template_full1024_ordinary_hamming",
        "quant_logits_sign_full1024_ordinary_hamming",
        "protected_embedding_sign_full1024_ordinary_hamming",
        "kcnct_binary_template_selected_unweighted_hamming",
        "kcnct_binary_template_selected_confidence_weighted_hamming",
    ]
    for name in names:
        item = debug_metrics[name]
        print(
            f"  {name}: "
            f"genuine={item['genuine_mean']:.6f} "
            f"impostor={item['impostor_mean']:.6f} "
            f"gap={item['gap']:.6f} "
            f"eer={item['eer']:.6f}"
        )


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Evaluate a hardmine candidate with CTM stability seeds.")
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--ctm-checkpoint", type=Path, default=DEFAULT_CTM_CHECKPOINT)
    parser.add_argument("--embeddings-path", type=Path, required=True)
    parser.add_argument("--select-bits", type=int, default=768)
    parser.add_argument("--template-mode", type=str, default="raw_xor_key_mask")
    parser.add_argument("--distance-mode", type=str, default="confidence_hamming")
    parser.add_argument("--selector-mode", type=str, default="random")
    parser.add_argument("--confidence-power", type=float, default=2.0)
    parser.add_argument("--chaos-master-key", type=str, default=defaults.master_key)
    parser.add_argument("--ctm-master-key", type=str, default=f"{defaults.master_key}::ctm")
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--seed-prefix", type=str, default="stability")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-records", type=int, default=defaults.max_records)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--skip-layer-diagnostics", action="store_true")
    parser.add_argument("--debug-layer-modes", action="store_true")
    parser.add_argument("--debug-ctm-seed-index", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else None
    layer_diagnostics = None
    if not bool(args.skip_layer_diagnostics):
        layer_diagnostics = compute_full1024_layer_diagnostics(
            checkpoint=Path(args.ctm_checkpoint),
            embeddings_path=Path(args.embeddings_path),
            chaos_master_key=str(args.chaos_master_key),
            version_id=str(args.version_id),
            device=device,
            max_records=int(args.max_records),
        )
        print(
            "layer diagnostics "
            f"raw={layer_diagnostics['raw_full1024_genuine_mean']:.6f}/"
            f"{layer_diagnostics['raw_full1024_impostor_mean']:.6f} "
            f"kcnct={layer_diagnostics['kcnct_full1024_binary_genuine_mean']:.6f}/"
            f"{layer_diagnostics['kcnct_full1024_binary_impostor_mean']:.6f}"
        )
    debug_metrics = None
    if bool(args.debug_layer_modes):
        debug_ctm_key = f"{args.ctm_master_key}::{args.seed_prefix}_{int(args.debug_ctm_seed_index):03d}"
        debug_metrics = compute_debug_layer_mode_metrics(
            checkpoint=Path(args.ctm_checkpoint),
            embeddings_path=Path(args.embeddings_path),
            chaos_master_key=str(args.chaos_master_key),
            ctm_master_key=debug_ctm_key,
            version_id=str(args.version_id),
            select_bits=int(args.select_bits),
            confidence_power=float(args.confidence_power),
            device=device,
            max_records=int(args.max_records),
        )
        print_debug_layer_mode_metrics(debug_metrics)
    rows: list[dict[str, float | int | str]] = []
    for seed_index in range(int(args.num_seeds)):
        ctm_key = f"{args.ctm_master_key}::{args.seed_prefix}_{seed_index:03d}"
        summary = evaluate_kcnct_ctm_checkpoint(
            checkpoint=Path(args.ctm_checkpoint),
            embeddings_path=Path(args.embeddings_path),
            select_bits=int(args.select_bits),
            chaos_master_key=str(args.chaos_master_key),
            ctm_master_key=ctm_key,
            version_id=str(args.version_id),
            revocation_version_id=str(args.revocation_version_id),
            device=device,
            max_records=int(args.max_records),
            template_mode=str(args.template_mode),
            distance_mode=str(args.distance_mode),
            selector_mode=str(args.selector_mode),
            confidence_power=float(args.confidence_power),
        )
        row = metric_row(
            summary,
            seed_index=seed_index,
            ctm_master_key=ctm_key,
            layer_diagnostics=layer_diagnostics,
        )
        rows.append(row)
        print(
            f"seed={seed_index:03d} basic={row['basic_eer']:.6f} "
            f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} "
            f"genuine={row['same_key_genuine_mean']:.6f} attack={row['stolen_attack_mean']:.6f}"
        )

    output = {
        "name": str(args.name),
        "ctm_checkpoint": str(args.ctm_checkpoint),
        "embeddings_path": str(args.embeddings_path),
        "num_seeds": int(args.num_seeds),
        "template_mode": str(args.template_mode),
        "distance_mode": str(args.distance_mode),
        "selector_mode": str(args.selector_mode),
        "select_bits": int(args.select_bits),
        "confidence_power": float(args.confidence_power),
        "layer_diagnostics": layer_diagnostics,
        "debug_layer_modes": debug_metrics,
        "aggregate": aggregate(rows),
        "rows": rows,
    }
    output_json = args.output_json or EXPERIMENT_ROOT / "results" / "reports" / f"{args.name}_G{args.select_bits}_p{args.confidence_power:g}_{args.num_seeds}seed.json"
    output_csv = output_json.with_suffix(".csv")
    save_json(output, output_json)
    write_csv(rows, output_csv)
    print(f"stability json: {output_json}")
    print(f"mean basic EER : {output['aggregate']['basic_eer']['mean']:.6f}")
    print(f"mean stolen EER: {output['aggregate']['stolen_key_eer']['mean']:.6f}")


if __name__ == "__main__":
    main()
