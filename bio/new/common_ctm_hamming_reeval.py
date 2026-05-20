from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from common_ctm_eval import (
    CURRENT_DIR,
    G_LIST,
    MASTER_SEED,
    build_ctm_context,
    summarize_distances,
)
from common_eval import fmt_float, fmt_pct, get_local_expansion_module, save_json


def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def discover_scheme_dirs(selected_names: list[str] | None) -> list[Path]:
    all_scheme_dirs = sorted(
        path
        for path in CURRENT_DIR.iterdir()
        if path.is_dir() and (path / "ctm_scheme.py").exists()
    )
    if not selected_names:
        return all_scheme_dirs
    wanted = set(selected_names)
    return [path for path in all_scheme_dirs if path.name in wanted]


def load_schemes(context: dict[str, Any], selected_names: list[str] | None = None):
    scheme_dirs = discover_scheme_dirs(selected_names)
    schemes = []
    for scheme_dir in scheme_dirs:
        module = import_from_file(
            f"bio_new_hamming_reeval_{scheme_dir.name}",
            scheme_dir / "ctm_scheme.py",
        )
        scheme = module.build_ctm_scheme(context)
        scheme["folder"] = scheme_dir.name
        schemes.append(scheme)
    return schemes


def standard_hamming_distance(bits_a: np.ndarray, bits_b: np.ndarray) -> float:
    bits_a = np.asarray(bits_a, dtype=np.uint8)
    bits_b = np.asarray(bits_b, dtype=np.uint8)
    if bits_a.shape != bits_b.shape:
        raise ValueError(f"shape mismatch: {bits_a.shape} vs {bits_b.shape}")
    return float(np.mean(bits_a != bits_b))


def compute_common_match_bits(schemes: list[dict[str, Any]]) -> dict[int, int]:
    common_bits: dict[int, int] = {}
    for g in G_LIST:
        common_bits[g] = min(int(scheme["match_bits_fn"](g)) for scheme in schemes)
    return common_bits


def build_template_bits(
    context: dict[str, Any],
    scheme: dict[str, Any],
    item_index: int,
    key_indices: np.ndarray,
    g: int,
    keep_bits: int,
) -> np.ndarray:
    template = scheme["prepare_template"](
        code=context["test_codes"][item_index],
        confidence=context["test_conf_h"][item_index],
        bit_score=context["train_bit_score"],
        key_indices=key_indices,
        g=g,
    )
    bits = np.asarray(template["bits"], dtype=np.uint8)
    return bits[:keep_bits]


def evaluate_scheme_with_hamming(
    context: dict[str, Any],
    scheme: dict[str, Any],
    g: int,
    keep_bits: int,
) -> dict[str, Any]:
    module = get_local_expansion_module()
    matcher_mod = module.ctm_matcher_mod
    rbs_mod = module.rbs_mod
    generate_user_key = rbs_mod.generate_user_key

    grouped = context["grouped_test_items"]
    hash_bit = int(context["hash_bit"])
    user_ids = sorted(grouped.keys())

    enrollment_keys = {
        user_id: generate_user_key(
            user_id=user_id,
            total_bits=hash_bit,
            select_bits=g,
            master_seed=MASTER_SEED,
            sort_indices=True,
        ).astype(np.int64)
        for user_id in user_ids
    }

    enrollment_templates = {
        user_id: build_template_bits(
            context=context,
            scheme=scheme,
            item_index=grouped[user_id][0]["index"],
            key_indices=enrollment_keys[user_id],
            g=g,
            keep_bits=keep_bits,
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
            probe_template = build_template_bits(
                context=context,
                scheme=scheme,
                item_index=probe_item["index"],
                key_indices=user_key,
                g=g,
                keep_bits=keep_bits,
            )
            genuine_distances.append(standard_hamming_distance(enroll_template, probe_template))

    for target_uid in user_ids:
        enroll_template = enrollment_templates[target_uid]
        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue
            for probe_item in grouped[attacker_uid][1:]:
                fake_uid = f"UNKNOWNKEY::{target_uid}::{attacker_uid}::{probe_item['impression_id']}"
                fake_key = generate_user_key(
                    user_id=fake_uid,
                    total_bits=hash_bit,
                    select_bits=g,
                    master_seed=MASTER_SEED,
                    sort_indices=True,
                ).astype(np.int64)
                probe_template = build_template_bits(
                    context=context,
                    scheme=scheme,
                    item_index=probe_item["index"],
                    key_indices=fake_key,
                    g=g,
                    keep_bits=keep_bits,
                )
                unknown_key_distances.append(standard_hamming_distance(enroll_template, probe_template))

    for target_uid in user_ids:
        enroll_template = enrollment_templates[target_uid]
        stolen_key = enrollment_keys[target_uid]
        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue
            for probe_item in grouped[attacker_uid][1:]:
                probe_template = build_template_bits(
                    context=context,
                    scheme=scheme,
                    item_index=probe_item["index"],
                    key_indices=stolen_key,
                    g=g,
                    keep_bits=keep_bits,
                )
                stolen_key_distances.append(standard_hamming_distance(enroll_template, probe_template))

    genuine = np.asarray(genuine_distances, dtype=np.float32)
    unknown_key = np.asarray(unknown_key_distances, dtype=np.float32)
    stolen_key = np.asarray(stolen_key_distances, dtype=np.float32)

    roc_unknown = matcher_mod.compute_roc_eer_threshold(genuine, unknown_key)
    roc_stolen = matcher_mod.compute_roc_eer_threshold(genuine, stolen_key)

    return {
        "template_bits": int(g),
        "scheme_match_bits": int(scheme["match_bits_fn"](g)),
        "reeval_match_bits": int(keep_bits),
        "distance_metric": "standard_hamming",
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


def flatten_row(protocol: str, scheme_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol": protocol,
        "scheme": scheme_name,
        "template_bits": int(metrics["template_bits"]),
        "scheme_match_bits": int(metrics["scheme_match_bits"]),
        "reeval_match_bits": int(metrics["reeval_match_bits"]),
        "unknown_eer": float(metrics["genuine_vs_unknown_key"]["eer"]),
        "stolen_eer": float(metrics["genuine_vs_stolen_key"]["eer"]),
        "unknown_auc": float(metrics["genuine_vs_unknown_key"]["auc"]),
        "stolen_auc": float(metrics["genuine_vs_stolen_key"]["auc"]),
        "genuine_mean": float(metrics["genuine"]["mean"]),
        "unknown_mean": float(metrics["unknown_key"]["mean"]),
        "stolen_mean": float(metrics["stolen_key"]["mean"]),
    }


def build_markdown_summary(rows: list[dict[str, Any]], protocol_name: str, note_line: str) -> str:
    lines = [
        f"# {protocol_name} Summary",
        "",
        note_line,
        "",
        "| Rank | Scheme | G | Scheme Match Bits | Reevaluated Match Bits | Unknown EER | Stolen EER | Genuine Mean | Unknown Mean | Stolen Mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(rows, start=1):
        lines.append(
            "| "
            f"{rank} | "
            f"{row['scheme']} | "
            f"{row['template_bits']} | "
            f"{row['scheme_match_bits']} | "
            f"{row['reeval_match_bits']} | "
            f"{fmt_pct(row['unknown_eer'])} | "
            f"{fmt_pct(row['stolen_eer'])} | "
            f"{fmt_float(row['genuine_mean'])} | "
            f"{fmt_float(row['unknown_mean'])} | "
            f"{fmt_float(row['stolen_mean'])} |"
        )
    return "\n".join(lines) + "\n"
