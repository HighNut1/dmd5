from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from compare_embeddings import compute_embedding_drift
from d4_eval_adapter import build_selected_index_pack, evaluate_large_seed_block, prepare_d4_source
from d4_selector_utils import compute_reliability_score
from dataset_order_checker import AlignmentResult, align_by_path_or_index
from embedding_loader import LoadedEmbeddingSplit, load_embedding_npz, parse_variant_from_path
from metric_utils import (
    build_all_pairs,
    build_frozen_eval_pairs,
    compute_exact_per_bit_quality,
    evaluate_pair_pack,
    hard_sign_binary,
)
from model_loader_variants import LoadedModelArtifact, default_loader_names, load_model_variant
from safety_utils import EMBEDDINGS_DIR, RESULTS_DIR, read_csv_rows, read_json, write_csv, write_json


DEFAULT_D4_CFG = {
    "w_conf": 0.3,
    "w_stab": 0.7,
    "eta": 0.04,
    "G": 768,
    "map_type": "chebyshev",
    "order": 6,
    "burn_in": 100,
    "fix_mode": "stable_fixed_rank",
    "confidence_power": 2.0,
    "seed_prefix": "stability",
    "num_ctm_seeds": 100,
}


@dataclass
class ExtractorSpec:
    variant_name: str
    rgb_mode: str = "rgb"
    resize: int = 224
    normalize: bool = True
    center_crop: bool = False
    augmentation_off: bool = True
    output_source: str = "prebinary"
    beta: float = 31.0
    model_eval: bool = True
    bn_eval: bool = True


class ReferencePathDataset(Dataset):
    def __init__(self, split: LoadedEmbeddingSplit, spec: ExtractorSpec) -> None:
        if split.paths is None or split.user_ids is None or split.order_ids is None:
            raise ValueError(f"reference split {split.split} requires paths/user_ids/order_ids")
        self.paths = [str(item) for item in split.paths.tolist()]
        self.user_ids = [str(item) for item in split.user_ids.tolist()]
        self.order_ids = [int(item) for item in split.order_ids.tolist()]
        self.variants = [parse_variant_from_path(path) for path in self.paths]
        self.transform = build_transform(spec)
        self.spec = spec

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = Image.open(path)
        if self.spec.rgb_mode == "gray_to_rgb":
            image = image.convert("L").convert("RGB")
        else:
            image = image.convert("RGB")
        tensor = self.transform(image)
        return tensor, self.user_ids[index], self.order_ids[index], self.variants[index], path


def resolve_device(device_name: str | None) -> torch.device:
    if device_name and device_name not in {"", "auto"}:
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_transform(spec: ExtractorSpec):
    items: list[Any] = []
    if spec.resize > 0:
        items.append(transforms.Resize((int(spec.resize), int(spec.resize))))
    if spec.center_crop:
        items.append(transforms.CenterCrop(int(spec.resize)))
    items.append(transforms.ToTensor())
    if spec.normalize:
        items.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    return transforms.Compose(items)


def freeze_batchnorm_and_dropout(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d, torch.nn.Dropout)):
            module.eval()


def _select_output(outputs: dict[str, torch.Tensor], output_source: str) -> torch.Tensor:
    if output_source in {"prebinary", "z", "raw_embedding"}:
        return outputs["z"]
    if output_source in {"soft_b", "post_tanh"}:
        return outputs["soft_b"]
    if output_source == "binary_template":
        return outputs.get("binary_template", torch.where(outputs["z"] >= 0.0, torch.ones_like(outputs["z"]), -torch.ones_like(outputs["z"])))
    raise KeyError(f"unsupported output_source: {output_source}")


def _factorized_labels(user_ids: list[str]) -> np.ndarray:
    mapping = {user_id: idx for idx, user_id in enumerate(sorted(set(user_ids)))}
    return np.asarray([mapping[user_id] for user_id in user_ids], dtype=np.int64)


def extract_split_embeddings(
    model_artifact: LoadedModelArtifact,
    reference_split: LoadedEmbeddingSplit,
    spec: ExtractorSpec,
    *,
    split_name: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    output_path: str | Path,
) -> LoadedEmbeddingSplit:
    if model_artifact.model is None:
        raise ValueError("model_artifact.model is missing")
    dataset = ReferencePathDataset(reference_split, spec)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers), drop_last=False)
    model = model_artifact.model.to(device)
    if spec.model_eval:
        model.eval()
    if spec.bn_eval:
        freeze_batchnorm_and_dropout(model)

    embeddings: list[np.ndarray] = []
    user_ids: list[str] = []
    order_ids: list[int] = []
    image_paths: list[str] = []
    variants: list[str] = []
    with torch.no_grad():
        for images, batch_user_ids, batch_order_ids, batch_variants, batch_paths in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images, beta=float(spec.beta))
            vectors = _select_output(outputs, spec.output_source).detach().cpu().numpy().astype(np.float32, copy=False)
            embeddings.append(vectors)
            user_ids.extend([str(item) for item in batch_user_ids])
            order_ids.extend([int(item) for item in batch_order_ids])
            variants.extend([str(item) for item in batch_variants])
            image_paths.extend([str(item) for item in batch_paths])
    embeddings_np = np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
    labels_np = _factorized_labels(user_ids)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=embeddings_np,
        labels=labels_np,
        user_ids=np.asarray(user_ids, dtype=np.str_),
        impression_ids=np.asarray(order_ids, dtype=np.int32),
        variants=np.asarray(variants, dtype=np.str_),
        image_paths=np.asarray(image_paths, dtype=np.str_),
    )
    return load_embedding_npz(output_path, split_name)


def _load_d4_cfg(config_path: str | Path) -> dict[str, Any]:
    if not Path(config_path).exists():
        return dict(DEFAULT_D4_CFG)
    payload = read_json(config_path)
    selector = payload.get("selector", {})
    reliability = payload.get("reliability", {})
    matching = payload.get("matching", {})
    merged = dict(DEFAULT_D4_CFG)
    merged.update(
        {
            "w_conf": reliability.get("w_conf", merged["w_conf"]),
            "w_stab": reliability.get("w_stab", merged["w_stab"]),
            "eta": selector.get("eta", merged["eta"]),
            "G": selector.get("G", merged["G"]),
            "map_type": selector.get("map_type", merged["map_type"]),
            "order": selector.get("order", merged["order"]),
            "burn_in": selector.get("burn_in", merged["burn_in"]),
            "fix_mode": selector.get("fix_mode", merged["fix_mode"]),
            "confidence_power": matching.get("confidence_power", merged["confidence_power"]),
        }
    )
    return merged


def prepare_baseline_context(config: dict[str, Any]) -> dict[str, Any]:
    train_split = load_embedding_npz(config["input_paths"]["baseline_train_embedding_path"], "train")
    test_split = load_embedding_npz(config["input_paths"]["baseline_test_embedding_path"], "test")
    if train_split.embeddings is None or test_split.embeddings is None:
        raise ValueError("baseline embeddings failed to load")
    train_bits = hard_sign_binary(train_split.embeddings)
    train_bit_rows, train_bit_arrays, train_meta = compute_exact_per_bit_quality("train", train_split.embeddings, train_bits, train_split)
    d4_cfg = _load_d4_cfg(config["input_paths"]["final_d4_config_json"])
    frozen_reliability = compute_reliability_score(
        np.asarray(train_bit_arrays["abs_confidence_mean"], dtype=np.float64),
        np.asarray(train_bit_arrays["genuine_flip_rate"], dtype=np.float64),
        w_conf=float(d4_cfg["w_conf"]),
        w_stab=float(d4_cfg["w_stab"]),
    )
    test_bits = hard_sign_binary(test_split.embeddings)
    baseline_source = prepare_d4_source(
        test_split,
        test_bits,
        np.abs(np.asarray(test_split.embeddings, dtype=np.float32)),
        confidence_power=float(d4_cfg["confidence_power"]),
    )
    frozen_pack = build_selected_index_pack(
        baseline_source.users,
        frozen_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        dim=int(baseline_source.dim),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
    )
    return {
        "train_split": train_split,
        "test_split": test_split,
        "train_bits": train_bits,
        "train_bit_rows": train_bit_rows,
        "train_bit_arrays": train_bit_arrays,
        "train_pair_meta": train_meta,
        "d4_cfg": d4_cfg,
        "frozen_reliability": np.asarray(frozen_reliability, dtype=np.float32),
        "frozen_pack": frozen_pack,
    }


def build_aligned_split(
    current_split: LoadedEmbeddingSplit,
    baseline_split: LoadedEmbeddingSplit,
    alignment: AlignmentResult,
) -> LoadedEmbeddingSplit:
    baseline_indices = alignment.baseline_indices
    user_ids = None if baseline_split.user_ids is None else np.asarray(baseline_split.user_ids, dtype=object)[baseline_indices]
    paths = None if baseline_split.paths is None else np.asarray(baseline_split.paths, dtype=object)[baseline_indices]
    order_ids = None if baseline_split.order_ids is None else np.asarray(baseline_split.order_ids, dtype=np.int64)[baseline_indices]
    variants = None if baseline_split.variants is None else np.asarray(baseline_split.variants, dtype=object)[baseline_indices]
    split = LoadedEmbeddingSplit(
        split=current_split.split,
        path=current_split.path,
        exists=current_split.exists,
        embeddings=alignment.aligned_embeddings,
        user_ids=user_ids,
        paths=paths,
        order_ids=order_ids,
        variants=variants,
        npz_keys=list(current_split.npz_keys),
        has_paths=paths is not None,
        has_user_ids=user_ids is not None,
        has_order=order_ids is not None,
        detected_embedding_key=current_split.detected_embedding_key,
        detected_user_key=current_split.detected_user_key,
        detected_path_key=current_split.detected_path_key,
        detected_order_key=current_split.detected_order_key,
        detected_variant_key=current_split.detected_variant_key,
        warnings=list(current_split.warnings),
        load_status=current_split.load_status,
        sha256=current_split.sha256,
    )
    return split


def evaluate_d4_metrics(
    test_split: LoadedEmbeddingSplit,
    train_split: LoadedEmbeddingSplit | None,
    baseline_context: dict[str, Any],
) -> dict[str, Any]:
    d4_cfg = baseline_context["d4_cfg"]
    test_bits = hard_sign_binary(test_split.embeddings)
    frozen_source = prepare_d4_source(
        test_split,
        test_bits,
        np.abs(np.asarray(test_split.embeddings, dtype=np.float32)),
        confidence_power=float(d4_cfg["confidence_power"]),
    )
    frozen_aggregate, _, _ = evaluate_large_seed_block(
        frozen_source,
        np.asarray(baseline_context["frozen_reliability"], dtype=np.float32),
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
        selected_pack=baseline_context["frozen_pack"],
    )
    result = {
        "frozen_d4_eer": float(frozen_aggregate["ctm_weighted_eer"]),
        "unknown_key_eer": float(frozen_aggregate["unknown_key_eer"]),
        "revocation": float(frozen_aggregate["revocation_unlinkability"]),
        "recomputed_d4_eer": None,
    }
    if train_split is not None and train_split.embeddings is not None:
        train_bits = hard_sign_binary(train_split.embeddings)
        _, train_bit_arrays, _ = compute_exact_per_bit_quality("train", train_split.embeddings, train_bits, train_split)
        recomputed_reliability = compute_reliability_score(
            np.asarray(train_bit_arrays["abs_confidence_mean"], dtype=np.float64),
            np.asarray(train_bit_arrays["genuine_flip_rate"], dtype=np.float64),
            w_conf=float(d4_cfg["w_conf"]),
            w_stab=float(d4_cfg["w_stab"]),
        )
        recomputed_aggregate, _, _ = evaluate_large_seed_block(
            frozen_source,
            np.asarray(recomputed_reliability, dtype=np.float32),
            seed_prefix=str(d4_cfg["seed_prefix"]),
            num_seeds=int(d4_cfg["num_ctm_seeds"]),
            G=int(d4_cfg["G"]),
            eta=float(d4_cfg["eta"]),
            order=int(d4_cfg["order"]),
            burn_in=int(d4_cfg["burn_in"]),
        )
        result["recomputed_d4_eer"] = float(recomputed_aggregate["ctm_weighted_eer"])
    return result


def _initial_summary_row(candidate_id: str, checkpoint_path: str, loader_name: str, spec: ExtractorSpec) -> dict[str, Any]:
    return {
        "candidate_id": str(candidate_id),
        "checkpoint_path": str(checkpoint_path),
        "loader_name": str(loader_name),
        "extractor_variant": spec.variant_name,
        "load_status": "not_run",
        "extract_status": "not_run",
        "train_extract_status": "not_run",
        "test_extract_status": "not_run",
        "num_train_samples": 0,
        "num_test_samples": 0,
        "embedding_dim": 0,
        "path_order_match": False,
        "path_set_match": False,
        "path_reordered": False,
        "missing_paths_count": 0,
        "extra_paths_count": 0,
        "z_mse_vs_R0": None,
        "z_mae_vs_R0": None,
        "z_cosine_mean_vs_R0": None,
        "z_norm_ratio_vs_R0": None,
        "abs_z_mean_ratio_vs_R0": None,
        "z_std_ratio_vs_R0": None,
        "bit_flip_vs_R0": None,
        "high_conf_bit_flip_010_vs_R0": None,
        "high_conf_bit_flip_020_vs_R0": None,
        "near_zero_ratio_010": None,
        "full1024_gate_eer": None,
        "allpairs_eer": None,
        "overlap_proxy": None,
        "frozen_d4_eer": None,
        "unknown_key_eer": None,
        "revocation": None,
        "recomputed_d4_eer": None,
        "candidate_alignment_status": "partial",
        "notes": "",
    }


def classify_alignment(row: dict[str, Any], targets: dict[str, Any]) -> str:
    if str(row.get("load_status")) not in {"ok", "ok_partial"}:
        return "load_failed"
    if str(row.get("extract_status")) != "ok":
        return "extract_failed"
    path_ok = bool(row.get("path_order_match"))
    if not path_ok:
        return "path_mismatch"
    gate = row.get("full1024_gate_eer")
    frozen = row.get("frozen_d4_eer")
    bit_flip = row.get("bit_flip_vs_R0")
    hc020 = row.get("high_conf_bit_flip_020_vs_R0")
    z_cos = row.get("z_cosine_mean_vs_R0")
    unknown = row.get("unknown_key_eer")
    revocation = row.get("revocation")
    if None not in {gate, frozen, bit_flip, z_cos, unknown, revocation}:
        if (
            abs(float(gate) - float(targets["full1024_gate_eer"])) <= 1e-4
            and abs(float(frozen) - float(targets["frozen_d4_stolen_eer"])) <= 5e-4
            and float(bit_flip) <= 0.001
            and float(z_cos) >= 0.9995
            and float(unknown) <= 0.001
            and float(revocation) >= 0.396
        ):
            return "aligned_strong"
        if (
            float(gate) <= 0.0783
            and float(frozen) <= 0.0732
            and float(bit_flip) <= 0.005
            and (hc020 is not None and float(hc020) <= 0.001)
            and float(z_cos) >= 0.999
            and float(unknown) <= 0.001
            and float(revocation) >= 0.396
        ):
            return "aligned_minimal"
        if (
            float(gate) <= 0.080
            and float(frozen) <= 0.075
            and float(unknown) <= 0.001
            and float(revocation) >= 0.396
            and float(bit_flip) > 0.005
        ):
            return "metric_close_embedding_mismatch"
        return "metric_bad"
    return "partial"


def evaluate_candidate_with_spec(
    *,
    candidate_id: str,
    checkpoint_path: str | Path,
    loader_name: str,
    spec: ExtractorSpec,
    baseline_context: dict[str, Any],
    runtime_cfg: dict[str, Any],
    targets: dict[str, Any],
    device: torch.device,
    do_train: bool,
    do_d4: bool,
) -> dict[str, Any]:
    summary_row = _initial_summary_row(candidate_id, str(checkpoint_path), loader_name, spec)
    path_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    load_artifact = load_model_variant(loader_name, checkpoint_path, device)
    summary_row["load_status"] = load_artifact.load_status
    notes = list(load_artifact.notes)
    if load_artifact.model is None:
        summary_row["candidate_alignment_status"] = "load_failed"
        summary_row["notes"] = "; ".join(notes)
        return {
            "summary_row": summary_row,
            "alignment_rows": alignment_rows,
            "path_rows": path_rows,
            "loader_record": load_artifact.to_record(),
        }

    try:
        test_output_path = (
            Path(EMBEDDINGS_DIR)
            / f"{candidate_id}_{loader_name}_{spec.variant_name}_test_embeddings.npz"
        )
        test_split = extract_split_embeddings(
            load_artifact,
            baseline_context["test_split"],
            spec,
            split_name="test",
            device=device,
            batch_size=int(runtime_cfg["extract_batch_size"]),
            num_workers=int(runtime_cfg["extract_num_workers"]),
            output_path=test_output_path,
        )
        summary_row["test_extract_status"] = test_split.load_status
        if test_split.embeddings is None:
            raise ValueError("test extraction produced no embeddings")
        summary_row["extract_status"] = "ok"
    except Exception as exc:
        summary_row["extract_status"] = "extract_failed"
        summary_row["test_extract_status"] = "extract_failed"
        summary_row["candidate_alignment_status"] = "extract_failed"
        notes.append(f"test_extract_failed={type(exc).__name__}: {exc}")
        summary_row["notes"] = "; ".join(notes)
        return {
            "summary_row": summary_row,
            "alignment_rows": alignment_rows,
            "path_rows": path_rows,
            "loader_record": load_artifact.to_record(),
        }

    train_split: LoadedEmbeddingSplit | None = None
    if do_train:
        try:
            train_output_path = (
                Path(EMBEDDINGS_DIR)
                / f"{candidate_id}_{loader_name}_{spec.variant_name}_train_embeddings.npz"
            )
            train_split = extract_split_embeddings(
                load_artifact,
                baseline_context["train_split"],
                spec,
                split_name="train",
                device=device,
                batch_size=int(runtime_cfg["extract_batch_size"]),
                num_workers=int(runtime_cfg["extract_num_workers"]),
                output_path=train_output_path,
            )
            summary_row["train_extract_status"] = train_split.load_status
        except Exception as exc:
            notes.append(f"train_extract_failed={type(exc).__name__}: {exc}")
            summary_row["train_extract_status"] = "extract_failed"

    test_alignment = align_by_path_or_index(baseline_context["test_split"], test_split)
    for row in test_alignment.rows:
        path_rows.append(
            {
                "candidate_id": candidate_id,
                "checkpoint_path": str(checkpoint_path),
                "loader_name": loader_name,
                "extractor_variant": spec.variant_name,
                **row,
            }
        )
    summary_row["path_order_match"] = bool(test_alignment.same_order_match or test_alignment.path_set_match)
    summary_row["path_set_match"] = bool(test_alignment.path_set_match)
    summary_row["path_reordered"] = bool(test_alignment.path_reordered)
    summary_row["missing_paths_count"] = int(len(test_alignment.missing_paths))
    summary_row["extra_paths_count"] = int(len(test_alignment.extra_paths))

    if test_alignment.aligned_embeddings is None or test_alignment.matched_count == 0:
        summary_row["candidate_alignment_status"] = "path_mismatch"
        notes.append("no matched test samples after alignment")
        summary_row["notes"] = "; ".join(notes)
        return {
            "summary_row": summary_row,
            "alignment_rows": alignment_rows,
            "path_rows": path_rows,
            "loader_record": load_artifact.to_record(),
        }

    baseline_test_embeddings = np.asarray(baseline_context["test_split"].embeddings, dtype=np.float32)[test_alignment.baseline_indices]
    drift = compute_embedding_drift(test_alignment.aligned_embeddings, baseline_test_embeddings, split="test")
    alignment_rows.append(
        {
            "candidate_id": candidate_id,
            "checkpoint_path": str(checkpoint_path),
            "loader_name": loader_name,
            "extractor_variant": spec.variant_name,
            **drift,
        }
    )

    aligned_test_split = build_aligned_split(test_split, baseline_context["test_split"], test_alignment)
    summary_row["num_test_samples"] = int(aligned_test_split.num_samples)
    summary_row["embedding_dim"] = int(aligned_test_split.embedding_dim)
    summary_row.update({key: value for key, value in drift.items() if key != "split"})

    test_bits = hard_sign_binary(aligned_test_split.embeddings)
    gate_metrics, _, _ = evaluate_pair_pack(test_bits, build_frozen_eval_pairs(aligned_test_split))
    allpairs_metrics, _, _ = evaluate_pair_pack(test_bits, build_all_pairs(aligned_test_split))
    summary_row["full1024_gate_eer"] = float(gate_metrics["eer"])
    summary_row["allpairs_eer"] = float(allpairs_metrics["eer"])
    summary_row["overlap_proxy"] = float(allpairs_metrics["overlap_proxy"])

    aligned_train_split: LoadedEmbeddingSplit | None = None
    if train_split is not None and train_split.embeddings is not None:
        train_alignment = align_by_path_or_index(baseline_context["train_split"], train_split)
        for row in train_alignment.rows:
            path_rows.append(
                {
                    "candidate_id": candidate_id,
                    "checkpoint_path": str(checkpoint_path),
                    "loader_name": loader_name,
                    "extractor_variant": spec.variant_name,
                    **row,
                }
            )
        if train_alignment.aligned_embeddings is not None and train_alignment.matched_count > 0:
            aligned_train_split = build_aligned_split(train_split, baseline_context["train_split"], train_alignment)
            summary_row["num_train_samples"] = int(aligned_train_split.num_samples)

    if do_d4:
        try:
            d4_metrics = evaluate_d4_metrics(aligned_test_split, aligned_train_split, baseline_context)
            summary_row.update(d4_metrics)
        except Exception as exc:
            notes.append(f"d4_eval_failed={type(exc).__name__}: {exc}")

    summary_row["candidate_alignment_status"] = classify_alignment(summary_row, targets)
    summary_row["notes"] = "; ".join(notes)
    return {
        "summary_row": summary_row,
        "alignment_rows": alignment_rows,
        "path_rows": path_rows,
        "loader_record": load_artifact.to_record(),
    }


def evaluate_candidates(
    candidates: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    candidate_limit: int,
    loader_names: list[str] | None = None,
) -> dict[str, Any]:
    selected_candidates = candidates[: int(candidate_limit)]
    skipped_candidates = candidates[int(candidate_limit):]
    loader_names = loader_names or default_loader_names()
    baseline_context = prepare_baseline_context(config)
    runtime_cfg = config["runtime"]
    device = resolve_device(runtime_cfg.get("device"))
    spec = ExtractorSpec(
        variant_name="baseline_prebinary_export",
        rgb_mode="rgb",
        resize=int(runtime_cfg.get("resize", 224)),
        normalize=True,
        center_crop=False,
        augmentation_off=True,
        output_source="prebinary",
        beta=float(runtime_cfg["extract_beta"]),
        model_eval=True,
        bn_eval=True,
    )
    top_train_ids = {f"C{int(item['candidate_rank']):03d}" for item in selected_candidates[: int(runtime_cfg["max_train_extract_candidates"])]}
    top_d4_ids = {f"C{int(item['candidate_rank']):03d}" for item in selected_candidates[: int(runtime_cfg["max_d4_candidates"])]}

    summary_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    path_rows: list[dict[str, Any]] = []
    loader_rows: list[dict[str, Any]] = []
    for candidate in selected_candidates:
        candidate_id = f"C{int(candidate['candidate_rank']):03d}"
        checkpoint_path = candidate["checkpoint_path"]
        for loader_name in loader_names:
            result = evaluate_candidate_with_spec(
                candidate_id=candidate_id,
                checkpoint_path=checkpoint_path,
                loader_name=loader_name,
                spec=spec,
                baseline_context=baseline_context,
                runtime_cfg=runtime_cfg,
                targets=config["targets"],
                device=device,
                do_train=candidate_id in top_train_ids,
                do_d4=candidate_id in top_d4_ids,
            )
            row = dict(result["summary_row"])
            row["candidate_rank"] = int(candidate["candidate_rank"])
            summary_rows.append(row)
            alignment_rows.extend(result["alignment_rows"])
            path_rows.extend(result["path_rows"])
            loader_rows.append(result["loader_record"])

    return {
        "baseline_context": baseline_context,
        "summary_rows": summary_rows,
        "alignment_rows": alignment_rows,
        "path_rows": path_rows,
        "loader_rows": loader_rows,
        "selected_candidates": selected_candidates,
        "skipped_candidates": skipped_candidates,
        "extractor_spec": spec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate checkpoint candidates for StageB-LoaderAlign.")
    parser.add_argument("--config", type=Path, default=Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_loader_align/configs/loader_align_config.json"))
    parser.add_argument("--candidate-csv", type=Path, default=RESULTS_DIR / "checkpoint_candidates.csv")
    parser.add_argument("--output-csv", type=Path, default=RESULTS_DIR / "checkpoint_eval_summary.csv")
    parser.add_argument("--output-json", type=Path, default=RESULTS_DIR / "checkpoint_eval_summary.json")
    parser.add_argument("--alignment-csv", type=Path, default=RESULTS_DIR / "embedding_alignment.csv")
    parser.add_argument("--path-csv", type=Path, default=RESULTS_DIR / "path_order_alignment.csv")
    args = parser.parse_args()
    config = read_json(args.config)
    candidates = read_csv_rows(args.candidate_csv)
    result = evaluate_candidates(candidates, config, candidate_limit=int(config["runtime"]["candidate_evaluation_limit"]))
    write_csv(args.output_csv, result["summary_rows"])
    write_csv(args.alignment_csv, result["alignment_rows"])
    write_csv(args.path_csv, result["path_rows"])
    write_json(
        args.output_json,
        {
            "summary_rows": result["summary_rows"],
            "loader_rows": result["loader_rows"],
            "selected_candidates": result["selected_candidates"],
            "skipped_candidates": result["skipped_candidates"],
        },
    )
    print(f"evaluated rows: {len(result['summary_rows'])}")


if __name__ == "__main__":
    main()

