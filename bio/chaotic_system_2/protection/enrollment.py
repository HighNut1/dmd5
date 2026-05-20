from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

import numpy as np


TemplateT = TypeVar("TemplateT")


@dataclass(frozen=True)
class EmbeddingRecord:
    user_id: str
    impression_id: int
    image_path: str
    variant: str
    embedding: np.ndarray
    norm_embedding: np.ndarray


def load_embedding_records(npz_path: Path) -> list[EmbeddingRecord]:
    data = np.load(npz_path, allow_pickle=False)
    records: list[EmbeddingRecord] = []

    for index in range(len(data["user_ids"])):
        records.append(
            EmbeddingRecord(
                user_id=str(data["user_ids"][index]),
                impression_id=int(data["impression_ids"][index]),
                image_path=str(data["image_paths"][index]),
                variant=str(data["variants"][index]),
                embedding=data["embeddings"][index].astype(np.float32, copy=False),
                norm_embedding=data["norm_embeddings"][index].astype(np.float32, copy=False),
            )
        )
    return records


def group_records_by_user(records: list[EmbeddingRecord]) -> dict[str, list[EmbeddingRecord]]:
    grouped: dict[str, list[EmbeddingRecord]] = defaultdict(list)
    for record in records:
        grouped[record.user_id].append(record)
    return {
        user_id: sorted(items, key=lambda item: int(item.impression_id))
        for user_id, items in sorted(grouped.items())
    }


def build_enrollment_database(
    grouped: dict[str, list[EmbeddingRecord]],
    template_builder: Callable[[EmbeddingRecord, str, str, str], TemplateT],
    version_id: str,
    master_key: str,
) -> dict[str, dict[str, object]]:
    enrollment_db: dict[str, dict[str, object]] = {}

    for user_id, items in grouped.items():
        if not items:
            continue
        enroll_record = items[0]
        enrollment_db[user_id] = {
            "record": enroll_record,
            "template": template_builder(enroll_record, user_id, version_id, master_key),
        }

    return enrollment_db


def evaluate_same_version_matching(
    grouped: dict[str, list[EmbeddingRecord]],
    template_builder: Callable[[EmbeddingRecord, str, str, str], TemplateT],
    distance_fn: Callable[[TemplateT, TemplateT], float],
    version_id: str,
    master_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    enrollment_db = build_enrollment_database(grouped, template_builder, version_id, master_key)
    genuine_distances: list[float] = []
    impostor_distances: list[float] = []

    for target_user_id, items in grouped.items():
        if target_user_id not in enrollment_db:
            continue

        enroll_template = enrollment_db[target_user_id]["template"]
        for probe in items[1:]:
            probe_template = template_builder(probe, target_user_id, version_id, master_key)
            genuine_distances.append(float(distance_fn(enroll_template, probe_template)))

        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[1:]:
                probe_template = template_builder(probe, attacker_user_id, version_id, master_key)
                impostor_distances.append(float(distance_fn(enroll_template, probe_template)))

    return (
        np.asarray(genuine_distances, dtype=np.float32),
        np.asarray(impostor_distances, dtype=np.float32),
    )


def evaluate_unknown_key_attack(
    grouped: dict[str, list[EmbeddingRecord]],
    template_builder: Callable[[EmbeddingRecord, str, str, str], TemplateT],
    distance_fn: Callable[[TemplateT, TemplateT], float],
    version_id: str,
    master_key: str,
) -> np.ndarray:
    enrollment_db = build_enrollment_database(grouped, template_builder, version_id, master_key)
    attack_distances: list[float] = []
    unknown_master_key = f"{master_key}::unknown-key"
    unknown_version_id = f"{version_id}::unknown-key"

    for target_user_id in grouped:
        enroll_template = enrollment_db[target_user_id]["template"]
        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[1:]:
                fake_user_id = (
                    f"UNKNOWN::{target_user_id}::{attacker_user_id}::{probe.impression_id}"
                )
                probe_template = template_builder(
                    probe,
                    fake_user_id,
                    unknown_version_id,
                    unknown_master_key,
                )
                attack_distances.append(float(distance_fn(enroll_template, probe_template)))

    return np.asarray(attack_distances, dtype=np.float32)


def evaluate_stolen_key_attack(
    grouped: dict[str, list[EmbeddingRecord]],
    template_builder: Callable[[EmbeddingRecord, str, str, str], TemplateT],
    distance_fn: Callable[[TemplateT, TemplateT], float],
    version_id: str,
    master_key: str,
) -> np.ndarray:
    enrollment_db = build_enrollment_database(grouped, template_builder, version_id, master_key)
    attack_distances: list[float] = []

    for target_user_id in grouped:
        enroll_template = enrollment_db[target_user_id]["template"]
        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[1:]:
                probe_template = template_builder(
                    probe,
                    target_user_id,
                    version_id,
                    master_key,
                )
                attack_distances.append(float(distance_fn(enroll_template, probe_template)))

    return np.asarray(attack_distances, dtype=np.float32)
