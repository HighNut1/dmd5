from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = EXPERIMENT_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.append(str(EXPERIMENT_ROOT))

from chaos_nn.key_encoder import HashKeyGenerator
from data.protocol import (
    binary_hamming_distance,
    compute_roc_eer_threshold,
    group_records_by_user,
    load_embedding_records,
)
from eval.common import _record_embedding, build_model_from_checkpoint
from pipeline.common import save_json


def parse_checkpoint_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    label, path = value.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("checkpoint label cannot be empty")
    return label, Path(path)


def signed_bit_stats(bits: np.ndarray) -> dict[str, float]:
    bits = np.asarray(bits, dtype=np.uint8)
    signed = bits.astype(np.float32) * 2.0 - 1.0
    per_bit_mean = np.mean(signed, axis=0)
    return {
        "pos_ratio": float(np.mean(bits)),
        "per_bit_var": float(np.mean(np.var(signed, axis=0))),
        "bit_balance": float(np.mean(1.0 - np.abs(per_bit_mean))),
    }


def collect_same_key_distances(grouped, bits_for: Callable[[object, str], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    genuine: list[float] = []
    impostor: list[float] = []
    enrollment = {user_id: bits_for(items[0], user_id) for user_id, items in grouped.items()}
    for target_user_id, items in grouped.items():
        enroll_bits = enrollment[target_user_id]
        for probe in items[1:]:
            genuine.append(binary_hamming_distance(enroll_bits, bits_for(probe, target_user_id)))
        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[1:]:
                impostor.append(binary_hamming_distance(enroll_bits, bits_for(probe, target_user_id)))
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def tail_summary(
    label: str,
    checkpoint_path: str,
    source: str,
    genuine: np.ndarray,
    impostor: np.ndarray,
    bits: np.ndarray,
) -> dict[str, object]:
    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)
    roc = compute_roc_eer_threshold(genuine, impostor)
    threshold = float(roc["eer_threshold"])
    far = float(np.mean(impostor <= threshold)) if impostor.size else float("nan")
    frr = float(np.mean(genuine > threshold)) if genuine.size else float("nan")
    stats = signed_bit_stats(bits)
    return {
        "checkpoint_label": label,
        "checkpoint_path": checkpoint_path,
        "source": source,
        "num_genuine_pairs": int(genuine.size),
        "num_impostor_pairs": int(impostor.size),
        "genuine_mean": float(np.mean(genuine)),
        "genuine_std": float(np.std(genuine)),
        "genuine_p50": float(np.percentile(genuine, 50)),
        "genuine_p75": float(np.percentile(genuine, 75)),
        "genuine_p90": float(np.percentile(genuine, 90)),
        "genuine_p95": float(np.percentile(genuine, 95)),
        "genuine_max": float(np.max(genuine)),
        "impostor_mean": float(np.mean(impostor)),
        "impostor_std": float(np.std(impostor)),
        "impostor_p1": float(np.percentile(impostor, 1)),
        "impostor_p5": float(np.percentile(impostor, 5)),
        "impostor_p10": float(np.percentile(impostor, 10)),
        "impostor_p25": float(np.percentile(impostor, 25)),
        "impostor_min": float(np.min(impostor)),
        "gap_mean": float(np.mean(impostor) - np.mean(genuine)),
        "eer": float(roc["eer"]),
        "eer_threshold": threshold,
        "far_at_threshold": far,
        "frr_at_threshold": frr,
        **stats,
    }


class SourceEvaluator:
    def __init__(
        self,
        checkpoint: Path,
        embeddings_path: Path,
        master_key: str,
        version_id: str,
        device: torch.device | None,
        max_records: int,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.model, self.payload, self.device = build_model_from_checkpoint(self.checkpoint, device=device)
        embedding_cfg = self.payload.get("embedding_config", {})
        self.use_normalized_embedding = bool(embedding_cfg.get("use_normalized_embedding", True))
        self.key_dim = int(self.payload["model_config"]["key_dim"])
        self.key_generator = HashKeyGenerator(key_dim=self.key_dim, master_key=master_key)
        self.version_id = str(version_id)
        self.records = load_embedding_records(Path(embeddings_path), max_records=max_records)
        self.grouped = group_records_by_user(self.records)
        self._cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def outputs_for(self, record, user_id: str) -> dict[str, np.ndarray]:
        cache_key = (str(record.image_path), str(user_id))
        if cache_key not in self._cache:
            z_np = _record_embedding(record, self.use_normalized_embedding)
            key_np = self.key_generator.key(user_id, self.version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(self.device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(z, key_vec, return_trajectory=False)
            quant_logits = outputs["quant_logits"].squeeze(0).detach().cpu().numpy()
            protected_embedding = outputs["protected_embedding"].squeeze(0).detach().cpu().numpy()
            self._cache[cache_key] = {
                "quant_binary": (quant_logits >= 0.0).astype(np.uint8, copy=False),
                "protected_sign": (protected_embedding >= 0.0).astype(np.uint8, copy=False),
            }
        return self._cache[cache_key]

    def bits_for(self, source: str) -> Callable[[object, str], np.ndarray]:
        def _bits(record, user_id: str) -> np.ndarray:
            return self.outputs_for(record, user_id)[source]

        return _bits

    def own_user_bits(self, source: str) -> np.ndarray:
        bits_for = self.bits_for(source)
        return np.stack([bits_for(record, record.user_id) for record in self.records], axis=0)


def raw_bits_for_records(records) -> dict[str, np.ndarray]:
    return {
        str(record.image_path): (np.asarray(record.embedding, dtype=np.float32) >= 0.0).astype(np.uint8)
        for record in records
    }


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "checkpoint_label",
        "checkpoint_path",
        "source",
        "num_genuine_pairs",
        "num_impostor_pairs",
        "genuine_mean",
        "genuine_std",
        "genuine_p50",
        "genuine_p75",
        "genuine_p90",
        "genuine_p95",
        "genuine_max",
        "impostor_mean",
        "impostor_std",
        "impostor_p1",
        "impostor_p5",
        "impostor_p10",
        "impostor_p25",
        "impostor_min",
        "gap_mean",
        "eer",
        "eer_threshold",
        "far_at_threshold",
        "frr_at_threshold",
        "pos_ratio",
        "per_bit_var",
        "bit_balance",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose full-template same-key distance tails.")
    parser.add_argument("--embeddings-path", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint_arg, default=[])
    parser.add_argument("--include-raw", action="store_true")
    parser.add_argument("--master-key", type=str, default="chaotic_system_cui_3_v1_kc_nct_v1")
    parser.add_argument("--version-id", type=str, default="v1")
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else None
    rows: list[dict[str, object]] = []

    if args.include_raw:
        records = load_embedding_records(Path(args.embeddings_path), max_records=int(args.max_records))
        grouped = group_records_by_user(records)
        raw_cache = raw_bits_for_records(records)

        def raw_bits_for(record, user_id: str) -> np.ndarray:
            del user_id
            return raw_cache[str(record.image_path)]

        genuine, impostor = collect_same_key_distances(grouped, raw_bits_for)
        raw_bits = np.stack([raw_bits_for(record, record.user_id) for record in records], axis=0)
        rows.append(tail_summary("raw", "", "raw_full1024", genuine, impostor, raw_bits))

    for label, checkpoint in args.checkpoint:
        print(f"evaluating {label}: {checkpoint}", flush=True)
        evaluator = SourceEvaluator(
            checkpoint=checkpoint,
            embeddings_path=Path(args.embeddings_path),
            master_key=str(args.master_key),
            version_id=str(args.version_id),
            device=device,
            max_records=int(args.max_records),
        )
        for source in ("quant_binary", "protected_sign"):
            genuine, impostor = collect_same_key_distances(evaluator.grouped, evaluator.bits_for(source))
            rows.append(
                tail_summary(
                    label,
                    str(checkpoint),
                    source,
                    genuine,
                    impostor,
                    evaluator.own_user_bits(source),
                )
            )

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json) if args.output_json else output_csv.with_suffix(".json")
    write_csv(rows, output_csv)
    save_json(
        {
            "embeddings_path": str(args.embeddings_path),
            "distance_scope": "same-key protocol; impostor probes are protected with the target user's key",
            "rows": rows,
        },
        output_json,
    )
    for row in rows:
        print(
            f"{row['checkpoint_label']} {row['source']} "
            f"g={row['genuine_mean']:.6f} p95={row['genuine_p95']:.6f} "
            f"i={row['impostor_mean']:.6f} p5={row['impostor_p5']:.6f} "
            f"gap={row['gap_mean']:.6f} eer={row['eer']:.6f} thr={row['eer_threshold']:.6f}",
            flush=True,
        )
    print(f"csv: {output_csv}")
    print(f"json: {output_json}")


if __name__ == "__main__":
    main()
