from __future__ import annotations

from typing import Callable, TypeVar

import numpy as np

from bio.chaotic_system_2.protection.enrollment import EmbeddingRecord, build_enrollment_database
from bio.chaotic_system_2.protection.matcher import evaluate_distance_distributions, summarize_values


TemplateT = TypeVar("TemplateT")


def evaluate_cross_version_linkability(
    grouped: dict[str, list[EmbeddingRecord]],
    template_builder: Callable[[EmbeddingRecord, str, str, str], TemplateT],
    distance_fn: Callable[[TemplateT, TemplateT], float],
    master_key: str,
    version_a: str,
    version_b: str,
) -> dict[str, object]:
    enrollment_db_v1 = build_enrollment_database(grouped, template_builder, version_a, master_key)
    same_version_genuine: list[float] = []
    mated_cross_version: list[float] = []
    non_mated_cross_version: list[float] = []

    for target_user_id, items in grouped.items():
        enroll_template = enrollment_db_v1[target_user_id]["template"]

        for probe in items[1:]:
            same_version_probe = template_builder(
                probe,
                target_user_id,
                version_a,
                master_key,
            )
            cross_version_probe = template_builder(
                probe,
                target_user_id,
                version_b,
                master_key,
            )
            same_version_genuine.append(float(distance_fn(enroll_template, same_version_probe)))
            mated_cross_version.append(float(distance_fn(enroll_template, cross_version_probe)))

        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[1:]:
                cross_version_probe = template_builder(
                    probe,
                    attacker_user_id,
                    version_b,
                    master_key,
                )
                non_mated_cross_version.append(float(distance_fn(enroll_template, cross_version_probe)))

    same_version = np.asarray(same_version_genuine, dtype=np.float32)
    mated = np.asarray(mated_cross_version, dtype=np.float32)
    non_mated = np.asarray(non_mated_cross_version, dtype=np.float32)
    linkability = evaluate_distance_distributions(mated, non_mated)

    return {
        "same_version_genuine": summarize_values(same_version),
        "mated_cross_version": summarize_values(mated),
        "non_mated_cross_version": summarize_values(non_mated),
        "cross_version_matchability": {
            "eer": float(linkability["eer"]),
            "auc": float(linkability["auc"]),
            "eer_threshold": float(linkability["eer_threshold"]),
            "margin": float(linkability["margin"]),
        },
        "revocation_shift": float(np.mean(mated) - np.mean(same_version)),
    }
