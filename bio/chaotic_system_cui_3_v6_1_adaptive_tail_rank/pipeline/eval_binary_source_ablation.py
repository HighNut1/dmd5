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
from data.protocol import binary_hamming_distance, compare_distance_sets, group_records_by_user, load_embedding_records
from eval.common import _record_embedding, build_model_from_checkpoint
from pipeline.common import save_json


SOURCE_NAMES = ("binary_template", "quant_logits_sign", "protected_embedding_sign")


def parse_checkpoint_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    label, path = value.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("--checkpoint label cannot be empty")
    return label, Path(path)


def metric_flat(metric: dict[str, object]) -> dict[str, float]:
    genuine = float(metric["positive"]["mean"])
    impostor = float(metric["impostor"]["mean"])
    return {
        "genuine_mean": genuine,
        "impostor_mean": impostor,
        "gap": float(impostor - genuine),
        "eer": float(metric["eer"]),
    }


def signed_bit_stats(bits: np.ndarray) -> dict[str, float]:
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.ndim != 2:
        raise ValueError(f"expected [records, bits], got shape={bits.shape}")
    signed = bits.astype(np.float32) * 2.0 - 1.0
    per_bit_mean = np.mean(signed, axis=0)
    return {
        "bit_positive_ratio": float(np.mean(bits)),
        "per_bit_mean_abs": float(np.mean(np.abs(per_bit_mean))),
        "per_bit_variance_mean": float(np.mean(np.var(signed, axis=0))),
        "bit_balance": float(np.mean(1.0 - np.abs(per_bit_mean))),
    }


class CheckpointBinarySources:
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
        self.template_dim = int(self.payload["model_config"]["template_dim"])
        self.key_generator = HashKeyGenerator(key_dim=self.key_dim, master_key=master_key)
        self.version_id = str(version_id)
        self.records = load_embedding_records(Path(embeddings_path), max_records=max_records)
        self.grouped = group_records_by_user(self.records)
        self._cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def _outputs_for(self, record, user_id: str) -> dict[str, np.ndarray]:
        cache_key = (str(record.image_path), str(user_id))
        if cache_key not in self._cache:
            z_np = _record_embedding(record, self.use_normalized_embedding)
            key_np = self.key_generator.key(user_id, self.version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(self.device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(z, key_vec, return_trajectory=False)
            binary_template = outputs["binary_template"].squeeze(0).detach().cpu().numpy()
            quant_logits = outputs["quant_logits"].squeeze(0).detach().cpu().numpy()
            protected_embedding = outputs["protected_embedding"].squeeze(0).detach().cpu().numpy()
            self._cache[cache_key] = {
                "binary_template": (binary_template > 0.0).astype(np.uint8, copy=False),
                "quant_logits_sign": (quant_logits >= 0.0).astype(np.uint8, copy=False),
                "protected_embedding_sign": (protected_embedding >= 0.0).astype(np.uint8, copy=False),
            }
        return self._cache[cache_key]

    def bits_for(self, source_name: str) -> Callable[[object, str], np.ndarray]:
        if source_name not in SOURCE_NAMES:
            raise ValueError(f"unknown source={source_name}")

        def _bits(record, user_id: str) -> np.ndarray:
            return self._outputs_for(record, user_id)[source_name]

        return _bits

    def distance_metrics(self, source_name: str) -> dict[str, object]:
        bits_for = self.bits_for(source_name)
        genuine: list[float] = []
        impostor: list[float] = []
        enrollment = {user_id: bits_for(items[0], user_id) for user_id, items in self.grouped.items()}
        for target_user_id, items in self.grouped.items():
            enroll_bits = enrollment[target_user_id]
            for probe in items[1:]:
                genuine.append(binary_hamming_distance(enroll_bits, bits_for(probe, target_user_id)))
            for attacker_user_id, attacker_items in self.grouped.items():
                if attacker_user_id == target_user_id:
                    continue
                for probe in attacker_items[1:]:
                    impostor.append(binary_hamming_distance(enroll_bits, bits_for(probe, target_user_id)))

        return compare_distance_sets(
            np.asarray(genuine, dtype=np.float32),
            np.asarray(impostor, dtype=np.float32),
            negative_name="impostor",
        )

    def own_user_bit_stats(self, source_name: str) -> dict[str, float]:
        bits_for = self.bits_for(source_name)
        bits = np.stack([bits_for(record, record.user_id) for record in self.records], axis=0)
        return signed_bit_stats(bits)


def evaluate_checkpoint_sources(
    label: str,
    checkpoint: Path,
    embeddings_path: Path,
    master_key: str,
    version_id: str,
    device: torch.device | None,
    max_records: int,
) -> list[dict[str, object]]:
    evaluator = CheckpointBinarySources(
        checkpoint=checkpoint,
        embeddings_path=embeddings_path,
        master_key=master_key,
        version_id=version_id,
        device=device,
        max_records=max_records,
    )
    rows: list[dict[str, object]] = []
    for source_name in SOURCE_NAMES:
        metric = metric_flat(evaluator.distance_metrics(source_name))
        stats = evaluator.own_user_bit_stats(source_name)
        row: dict[str, object] = {
            "checkpoint_label": label,
            "checkpoint_path": str(checkpoint),
            "source": source_name,
            "num_records": int(len(evaluator.records)),
            "num_users": int(len(evaluator.grouped)),
            "template_dim": int(evaluator.template_dim),
            **metric,
            **stats,
        }
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "checkpoint_label",
        "checkpoint_path",
        "source",
        "num_records",
        "num_users",
        "template_dim",
        "genuine_mean",
        "impostor_mean",
        "gap",
        "eer",
        "bit_positive_ratio",
        "per_bit_mean_abs",
        "per_bit_variance_mean",
        "bit_balance",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare KC-NCT binary sources on same-key full-template metrics.")
    parser.add_argument("--embeddings-path", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint_arg, required=True)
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
    for label, checkpoint in args.checkpoint:
        print(f"evaluating {label}: {checkpoint}", flush=True)
        rows.extend(
            evaluate_checkpoint_sources(
                label=label,
                checkpoint=checkpoint,
                embeddings_path=args.embeddings_path,
                master_key=args.master_key,
                version_id=args.version_id,
                device=device,
                max_records=int(args.max_records),
            )
        )

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json) if args.output_json else output_csv.with_suffix(".json")
    write_csv(rows, output_csv)
    save_json(
        {
            "embeddings_path": str(args.embeddings_path),
            "stats_scope": "bit statistics use each eval record protected with its own user key",
            "distance_scope": "same-key protocol; impostor probes are protected with the target user's key",
            "per_bit_mean_abs_definition": "mean(abs(mean(signed_bits, axis=records)))",
            "rows": rows,
        },
        output_json,
    )

    for row in rows:
        print(
            f"{row['checkpoint_label']} {row['source']} "
            f"g={row['genuine_mean']:.6f} i={row['impostor_mean']:.6f} "
            f"gap={row['gap']:.6f} eer={row['eer']:.6f} "
            f"pos={row['bit_positive_ratio']:.6f} var={row['per_bit_variance_mean']:.6f} "
            f"balance={row['bit_balance']:.6f}",
            flush=True,
        )
    print(f"csv: {output_csv}")
    print(f"json: {output_json}")


if __name__ == "__main__":
    main()
