from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from common_eval import (
    TEST_DIR,
    TEST_FILENAME_PATTERN,
    build_context,
    fmt_float,
    fmt_pct,
    get_local_expansion_module,
    save_json,
)
from config import DEFAULT_BURN_IN, DEFAULT_CHAOS_MAP, DEFAULT_MASTER_KEY, DEFAULT_PRESERVE_KEY_ORDER, DEFAULT_VERSION_ID
from chaos.permutation import build_chaos_permutation


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent


def scan_test_items_with_index(test_dir: Path = TEST_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    for path in sorted(test_dir.glob("*.bmp")):
        match = TEST_FILENAME_PATTERN.match(path.name)
        if match is None:
            continue

        items.append(
            {
                "user_id": match.group(1),
                "impression_id": int(match.group(2)),
                "image_path": str(path),
            }
        )

    for index, item in enumerate(items):
        item["index"] = index

    return items


def build_chaos_context(force_reextract: bool = False) -> dict[str, Any]:
    context = build_context(force_reextract=force_reextract)
    test_items = scan_test_items_with_index()
    cached_paths = context["test_paths"].tolist()
    scanned_paths = [item["image_path"] for item in test_items]

    if cached_paths != scanned_paths:
        raise RuntimeError("cached test order does not match scanned test order")

    grouped = defaultdict(list)
    for item in test_items:
        grouped[item["user_id"]].append(item)

    context["test_items"] = test_items
    context["grouped_test_items"] = {
        user_id: sorted(items, key=lambda item: item["impression_id"])
        for user_id, items in sorted(grouped.items())
    }
    return context


def summarize_distances(distances: np.ndarray) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    return {
        "mean": float(np.mean(distances)),
        "std": float(np.std(distances)),
        "min": float(np.min(distances)),
        "max": float(np.max(distances)),
        "median": float(np.median(distances)),
        "num": int(len(distances)),
    }


def generate_chaos_key(
    user_id: str,
    total_bits: int,
    select_bits: int,
    version_id: str = DEFAULT_VERSION_ID,
    master_key: str = DEFAULT_MASTER_KEY,
    map_name: str = DEFAULT_CHAOS_MAP,
    burn_in: int = DEFAULT_BURN_IN,
    preserve_key_order: bool = DEFAULT_PRESERVE_KEY_ORDER,
) -> np.ndarray:
    permutation = build_chaos_permutation(
        length=total_bits,
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
        stream_id=f"ctm_key_g{select_bits}",
    )
    key = permutation[:select_bits].astype(np.int64, copy=False)
    if not preserve_key_order:
        key = np.sort(key)
    return key


def flatten_chaos_row(scheme: dict[str, Any], g_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "scheme": scheme["name"],
        "base_matcher": scheme["base_matcher"],
        "g_name": g_name,
        "template_bits": int(metrics["template_bits"]),
        "match_bits": int(metrics["match_bits"]),
        "unknown_eer": float(metrics["genuine_vs_unknown_key"]["eer"]),
        "unknown_auc": float(metrics["genuine_vs_unknown_key"]["auc"]),
        "stolen_eer": float(metrics["genuine_vs_stolen_key"]["eer"]),
        "stolen_auc": float(metrics["genuine_vs_stolen_key"]["auc"]),
        "genuine_mean": float(metrics["genuine"]["mean"]),
        "unknown_mean": float(metrics["unknown_key"]["mean"]),
        "stolen_mean": float(metrics["stolen_key"]["mean"]),
    }


def evaluate_chaos_scheme_for_g(
    context: dict[str, Any],
    scheme: dict[str, Any],
    g: int,
    version_id: str = DEFAULT_VERSION_ID,
    master_key: str = DEFAULT_MASTER_KEY,
    map_name: str = DEFAULT_CHAOS_MAP,
    burn_in: int = DEFAULT_BURN_IN,
    preserve_key_order: bool = DEFAULT_PRESERVE_KEY_ORDER,
) -> dict[str, Any]:
    module = get_local_expansion_module()
    matcher_mod = module.ctm_matcher_mod

    grouped = context["grouped_test_items"]
    hash_bit = int(context["hash_bit"])
    user_ids = sorted(grouped.keys())

    def build_template(item_index: int, key_indices: np.ndarray):
        return scheme["prepare_template"](
            code=context["test_codes"][item_index],
            confidence=context["test_conf_h"][item_index],
            bit_score=context["train_bit_score"],
            key_indices=key_indices,
            g=g,
        )

    enrollment_keys = {
        user_id: generate_chaos_key(
            user_id=user_id,
            total_bits=hash_bit,
            select_bits=g,
            version_id=version_id,
            master_key=master_key,
            map_name=map_name,
            burn_in=burn_in,
            preserve_key_order=preserve_key_order,
        )
        for user_id in user_ids
    }

    enrollment_templates = {
        user_id: build_template(
            item_index=grouped[user_id][0]["index"],
            key_indices=enrollment_keys[user_id],
        )
        for user_id in user_ids
    }

    genuine_distances: list[float] = []
    unknown_key_distances: list[float] = []
    stolen_key_distances: list[float] = []

    for user_id in user_ids:
        enroll_template = enrollment_templates[user_id]
        user_key = enrollment_keys[user_id]

        for probe_item in grouped[user_id][1:]:
            probe_template = build_template(
                item_index=probe_item["index"],
                key_indices=user_key,
            )
            genuine_distances.append(float(scheme["distance_fn"](enroll_template, probe_template, g)))

    for target_uid in user_ids:
        enroll_template = enrollment_templates[target_uid]

        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue

            for probe_item in grouped[attacker_uid][1:]:
                fake_uid = f"UNKNOWNKEY::{target_uid}::{attacker_uid}::{probe_item['impression_id']}"
                fake_key = generate_chaos_key(
                    user_id=fake_uid,
                    total_bits=hash_bit,
                    select_bits=g,
                    version_id=version_id,
                    master_key=master_key,
                    map_name=map_name,
                    burn_in=burn_in,
                    preserve_key_order=preserve_key_order,
                )
                probe_template = build_template(
                    item_index=probe_item["index"],
                    key_indices=fake_key,
                )
                unknown_key_distances.append(
                    float(scheme["distance_fn"](enroll_template, probe_template, g))
                )

    for target_uid in user_ids:
        enroll_template = enrollment_templates[target_uid]
        stolen_key = enrollment_keys[target_uid]

        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue

            for probe_item in grouped[attacker_uid][1:]:
                probe_template = build_template(
                    item_index=probe_item["index"],
                    key_indices=stolen_key,
                )
                stolen_key_distances.append(
                    float(scheme["distance_fn"](enroll_template, probe_template, g))
                )

    genuine = np.asarray(genuine_distances, dtype=np.float32)
    unknown_key = np.asarray(unknown_key_distances, dtype=np.float32)
    stolen_key = np.asarray(stolen_key_distances, dtype=np.float32)

    roc_unknown = matcher_mod.compute_roc_eer_threshold(genuine, unknown_key)
    roc_stolen = matcher_mod.compute_roc_eer_threshold(genuine, stolen_key)

    return {
        "template_bits": int(g),
        "match_bits": int(scheme["match_bits_fn"](g)),
        "genuine": summarize_distances(genuine),
        "unknown_key": summarize_distances(unknown_key),
        "stolen_key": summarize_distances(stolen_key),
        "genuine_vs_unknown_key": {
            "eer": float(roc_unknown["eer"]),
            "auc": float(roc_unknown["roc_auc"]),
            "eer_threshold": float(roc_unknown["eer_distance_threshold"]),
        },
        "genuine_vs_stolen_key": {
            "eer": float(roc_stolen["eer"]),
            "auc": float(roc_stolen["roc_auc"]),
            "eer_threshold": float(roc_stolen["eer_distance_threshold"]),
        },
    }


def build_chaos_markdown_summary(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# chaos_system_v2 汇总",
        "",
        "| Rank | Scheme | Base Matcher | G | Match Bits | Unknown EER | Stolen EER | Unknown AUC | Stolen AUC | Genuine Mean | Unknown Mean | Stolen Mean |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for rank, row in enumerate(rows, start=1):
        lines.append(
            "| "
            f"{rank} | "
            f"{row['scheme']} | "
            f"{row['base_matcher']} | "
            f"{row['template_bits']} | "
            f"{row['match_bits']} | "
            f"{fmt_pct(row['unknown_eer'])} | "
            f"{fmt_pct(row['stolen_eer'])} | "
            f"{fmt_float(row['unknown_auc'])} | "
            f"{fmt_float(row['stolen_auc'])} | "
            f"{fmt_float(row['genuine_mean'])} | "
            f"{fmt_float(row['unknown_mean'])} | "
            f"{fmt_float(row['stolen_mean'])} |"
        )

    return "\n".join(lines) + "\n"
