from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_3_v1.chaos_nn.key_encoder import HashKeyGenerator
from bio.chaotic_system_cui_3_v1.data.protocol import (
    compare_distance_sets,
    evaluate_cross_version_linkability,
    evaluate_same_version_matching,
    evaluate_stolen_key_attack,
    evaluate_unknown_key_attack,
    group_records_by_user,
    load_embedding_records,
)
from bio.chaotic_system_cui_3_v1.eval.common import _record_embedding, build_model_from_checkpoint, summarize_values


def token_seed(token: str, master_key: str) -> int:
    digest = hashlib.sha256(f"{master_key}::{token}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def generate_ctm_key_indices(
    user_id: str,
    version_id: str,
    total_bits: int,
    select_bits: int,
    master_key: str,
    sort_indices: bool = True,
    selector_mode: str = "random",
    selector_scores: np.ndarray | None = None,
    selector_pool_factor: float = 2.0,
) -> np.ndarray:
    if select_bits <= 0:
        raise ValueError("select_bits must be positive")
    if total_bits <= 0:
        raise ValueError("total_bits must be positive")
    if select_bits > total_bits:
        raise ValueError(f"select_bits={select_bits} cannot exceed total_bits={total_bits}")

    seed = token_seed(f"{user_id}::{version_id}", master_key)
    rng = np.random.default_rng(seed)
    if selector_mode == "random":
        indices = rng.choice(int(total_bits), size=int(select_bits), replace=False)
    else:
        if selector_scores is None:
            raise ValueError(f"selector_mode={selector_mode} requires selector_scores")
        scores = np.asarray(selector_scores, dtype=np.float32)
        if int(scores.shape[0]) != int(total_bits):
            raise ValueError(f"selector score length {scores.shape[0]} does not match total_bits={total_bits}")
        if selector_mode in {"reliable_pool", "discriminative_pool", "pareto_pool"}:
            pool_size = min(
                int(total_bits),
                max(int(select_bits), int(round(float(selector_pool_factor) * int(select_bits)))),
            )
            candidates = np.argsort(-scores, kind="stable")[:pool_size]
            indices = rng.choice(candidates.astype(np.int64, copy=False), size=int(select_bits), replace=False)
        elif selector_mode in {"reliable_weighted", "discriminative_weighted", "pareto_weighted"}:
            weights = scores.astype(np.float64, copy=True)
            weights = np.maximum(weights, 0.0)
            if float(weights.sum()) <= 0.0:
                weights = np.ones_like(weights, dtype=np.float64)
            weights = weights / float(weights.sum())
            indices = rng.choice(int(total_bits), size=int(select_bits), replace=False, p=weights)
        else:
            raise ValueError(
                f"unknown selector_mode={selector_mode}; choose random, reliable_pool, reliable_weighted, "
                "discriminative_pool, discriminative_weighted, pareto_pool, or pareto_weighted"
            )
    if sort_indices:
        indices = np.sort(indices)
    return indices.astype(np.int64, copy=False)


def compute_bit_reliability_scores(embeddings_path: Path) -> dict[str, np.ndarray | float | int]:
    records = load_embedding_records(Path(embeddings_path), max_records=0)
    if not records:
        raise ValueError(f"no records in {embeddings_path}")
    embeddings = np.stack([record.embedding for record in records]).astype(np.float32, copy=False)
    bits = embeddings >= 0.0
    signed = bits.astype(np.float32) * 2.0 - 1.0
    mean_abs = np.mean(np.abs(embeddings), axis=0).astype(np.float32)
    balance = (1.0 - np.abs(np.mean(signed, axis=0))).clip(0.0, 1.0).astype(np.float32)

    mismatch_count = np.zeros(bits.shape[1], dtype=np.float64)
    pair_count = 0
    by_user: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        by_user.setdefault(record.user_id, []).append(index)
    for indices in by_user.values():
        if len(indices) < 2:
            continue
        for pos, i in enumerate(indices[:-1]):
            group_tail = indices[pos + 1 :]
            if not group_tail:
                continue
            mismatch_count += np.sum(bits[i][None, :] != bits[group_tail], axis=0)
            pair_count += len(group_tail)

    intra_flip = (mismatch_count / float(max(pair_count, 1))).astype(np.float32)
    confidence_scale = float(np.percentile(mean_abs, 95))
    if confidence_scale <= 1e-6:
        confidence_scale = float(np.max(mean_abs) + 1e-6)
    confidence_norm = np.clip(mean_abs / confidence_scale, 0.0, 1.0).astype(np.float32)
    score = (1.0 - intra_flip) * (0.25 + 0.75 * confidence_norm) * (0.25 + 0.75 * balance)
    score = score.astype(np.float32, copy=False)
    return {
        "score_kind": "reliability",
        "score": score,
        "intra_flip": intra_flip,
        "mean_abs": mean_abs,
        "balance": balance,
        "num_records": int(len(records)),
        "num_users": int(len(by_user)),
        "num_pairs": int(pair_count),
    }


def compute_bit_discriminability_scores(embeddings_path: Path) -> dict[str, np.ndarray | float | int]:
    """Score bits by same-key protocol separation: impostor flip minus genuine flip."""
    records = load_embedding_records(Path(embeddings_path), max_records=0)
    if not records:
        raise ValueError(f"no records in {embeddings_path}")

    embeddings = np.stack([record.embedding for record in records]).astype(np.float32, copy=False)
    bits = embeddings >= 0.0
    signed = bits.astype(np.float32) * 2.0 - 1.0
    mean_abs = np.mean(np.abs(embeddings), axis=0).astype(np.float32)
    balance = (1.0 - np.abs(np.mean(signed, axis=0))).clip(0.0, 1.0).astype(np.float32)

    by_user: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        by_user.setdefault(record.user_id, []).append(index)
    by_user = {
        user_id: sorted(indices, key=lambda item: int(records[item].impression_id))
        for user_id, indices in sorted(by_user.items())
        if len(indices) >= 2
    }

    genuine_mismatch = np.zeros(bits.shape[1], dtype=np.float64)
    genuine_count = 0
    impostor_mismatch = np.zeros(bits.shape[1], dtype=np.float64)
    impostor_count = 0
    users = sorted(by_user)
    for target_user in users:
        enroll_index = by_user[target_user][0]
        target_tail = by_user[target_user][1:]
        if target_tail:
            genuine_mismatch += np.sum(bits[enroll_index][None, :] != bits[target_tail], axis=0)
            genuine_count += len(target_tail)

        for other_user in users:
            if other_user == target_user:
                continue
            other_tail = by_user[other_user][1:]
            if not other_tail:
                continue
            impostor_mismatch += np.sum(bits[enroll_index][None, :] != bits[other_tail], axis=0)
            impostor_count += len(other_tail)

    genuine_flip = (genuine_mismatch / float(max(genuine_count, 1))).astype(np.float32)
    impostor_flip = (impostor_mismatch / float(max(impostor_count, 1))).astype(np.float32)
    separation = np.maximum(impostor_flip - genuine_flip, 0.0).astype(np.float32)

    confidence_scale = float(np.percentile(mean_abs, 95))
    if confidence_scale <= 1e-6:
        confidence_scale = float(np.max(mean_abs) + 1e-6)
    confidence_norm = np.clip(mean_abs / confidence_scale, 0.0, 1.0).astype(np.float32)
    score = separation * (0.25 + 0.75 * confidence_norm) * (0.25 + 0.75 * balance)
    score = score.astype(np.float32, copy=False)

    return {
        "score_kind": "discriminability",
        "score": score,
        "genuine_flip": genuine_flip,
        "impostor_flip": impostor_flip,
        "separation": separation,
        "mean_abs": mean_abs,
        "balance": balance,
        "num_records": int(len(records)),
        "num_users": int(len(by_user)),
        "num_genuine_pairs": int(genuine_count),
        "num_impostor_pairs": int(impostor_count),
    }


def load_selector_scores(
    score_path: Path | None,
    train_embeddings_path: Path | None,
    score_kind: str = "reliability",
) -> dict[str, Any] | None:
    score_kind = str(score_kind)
    if score_path is not None and Path(score_path).exists():
        with np.load(Path(score_path), allow_pickle=False) as data:
            return {
                "score_kind": str(data["score_kind"][0]) if "score_kind" in data else "unknown",
                "score": data["score"].astype(np.float32, copy=False),
                "intra_flip": data["intra_flip"].astype(np.float32, copy=False) if "intra_flip" in data else None,
                "genuine_flip": data["genuine_flip"].astype(np.float32, copy=False) if "genuine_flip" in data else None,
                "impostor_flip": data["impostor_flip"].astype(np.float32, copy=False) if "impostor_flip" in data else None,
                "separation": data["separation"].astype(np.float32, copy=False) if "separation" in data else None,
                "mean_abs": data["mean_abs"].astype(np.float32, copy=False) if "mean_abs" in data else None,
                "balance": data["balance"].astype(np.float32, copy=False) if "balance" in data else None,
                "source": str(score_path),
            }
    if train_embeddings_path is None:
        return None
    if score_kind == "reliability":
        scores = compute_bit_reliability_scores(Path(train_embeddings_path))
    elif score_kind == "discriminability":
        scores = compute_bit_discriminability_scores(Path(train_embeddings_path))
    else:
        raise ValueError("selector_score_kind must be reliability or discriminability")
    if score_path is not None:
        Path(score_path).parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "score_kind": np.asarray([scores["score_kind"]], dtype=np.str_),
            "score": np.asarray(scores["score"], dtype=np.float32),
            "mean_abs": np.asarray(scores["mean_abs"], dtype=np.float32),
            "balance": np.asarray(scores["balance"], dtype=np.float32),
            "num_records": np.asarray([scores["num_records"]], dtype=np.int64),
            "num_users": np.asarray([scores["num_users"]], dtype=np.int64),
        }
        for name in ("intra_flip", "genuine_flip", "impostor_flip", "separation"):
            if name in scores:
                payload[name] = np.asarray(scores[name], dtype=np.float32)
        for name in ("num_pairs", "num_genuine_pairs", "num_impostor_pairs"):
            if name in scores:
                payload[name] = np.asarray([scores[name]], dtype=np.int64)
        np.savez_compressed(Path(score_path), **payload)
    scores["source"] = str(train_embeddings_path)
    return scores


def hamming_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean(a != b))


def confidence_hamming_distance(a, b) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        a_bits = np.asarray(a["bits"])
        b_bits = np.asarray(b["bits"])
        weights = np.minimum(
            np.asarray(a["confidence"], dtype=np.float32),
            np.asarray(b["confidence"], dtype=np.float32),
        )
    else:
        return hamming_distance(a, b)
    if a_bits.shape != b_bits.shape:
        raise ValueError(f"shape mismatch: {a_bits.shape} vs {b_bits.shape}")
    weights = weights.reshape(a_bits.shape).astype(np.float32, copy=False)
    mismatch = (a_bits != b_bits).astype(np.float32, copy=False)
    return float(np.sum(mismatch * weights) / (np.sum(weights) + 1e-6))


def summarize_bit_flip_rates(rates: np.ndarray) -> dict[str, float | int]:
    rates = np.asarray(rates, dtype=np.float32)
    summary = summarize_values(rates)
    if rates.size == 0:
        summary["top10_percent_mean"] = float("nan")
    else:
        top_count = max(1, int(np.ceil(0.10 * int(rates.size))))
        summary["top10_percent_mean"] = float(np.mean(np.sort(rates)[-top_count:]))
    return summary


def load_bit_weights(weight_path: Path | None, total_bits: int) -> np.ndarray | None:
    if weight_path is None:
        return None
    weight_path = Path(weight_path)
    if not weight_path.exists():
        raise FileNotFoundError(f"bit weight file not found: {weight_path}")
    with np.load(weight_path, allow_pickle=False) as data:
        if "weights" not in data:
            raise ValueError(f"{weight_path} does not contain a 'weights' array")
        weights = data["weights"].astype(np.float32, copy=False)
    if int(weights.shape[0]) != int(total_bits):
        raise ValueError(f"bit weight length {weights.shape[0]} does not match total_bits={total_bits}")
    weights = np.clip(weights, a_min=1e-6, a_max=None).astype(np.float32, copy=False)
    return weights / float(np.mean(weights) + 1e-6)


class KCNCTCTMTemplateBuilder:
    def __init__(
        self,
        model,
        device: torch.device,
        key_dim: int,
        chaos_master_key: str,
        ctm_master_key: str,
        version_id: str,
        select_bits: int,
        use_normalized_embedding: bool = True,
        sort_indices: bool = True,
        template_mode: str = "nct_binary",
        distance_mode: str = "hamming",
        selector_mode: str = "random",
        selector_scores: np.ndarray | None = None,
        selector_pool_factor: float = 2.0,
        confidence_power: float = 1.0,
        bit_weights: np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.key_dim = int(key_dim)
        self.chaos_master_key = str(chaos_master_key)
        self.ctm_master_key = str(ctm_master_key)
        self.version_id = str(version_id)
        self.select_bits = int(select_bits)
        self.use_normalized_embedding = bool(use_normalized_embedding)
        self.sort_indices = bool(sort_indices)
        self.template_mode = str(template_mode)
        self.distance_mode = str(distance_mode)
        self.selector_mode = str(selector_mode)
        self.selector_scores = selector_scores
        self.selector_pool_factor = float(selector_pool_factor)
        self.confidence_power = float(confidence_power)
        self.bit_weights = None if bit_weights is None else np.asarray(bit_weights, dtype=np.float32)
        self.cache: dict[tuple[str, str, str, str, str], np.ndarray] = {}

    def _raw_binary(self, record) -> np.ndarray:
        cache_key = (str(record.image_path), "", "", "", "raw_binary")
        if cache_key not in self.cache:
            z_np = np.asarray(_record_embedding(record, self.use_normalized_embedding), dtype=np.float32)
            self.cache[cache_key] = (z_np >= 0.0).astype(np.uint8, copy=False)
        return self.cache[cache_key]

    def _raw_confidence(self, record) -> np.ndarray:
        cache_key = (str(record.image_path), "", "", "", "raw_confidence")
        if cache_key not in self.cache:
            z_np = np.asarray(record.embedding, dtype=np.float32)
            confidence = np.abs(z_np).astype(np.float32, copy=False)
            self.cache[cache_key] = np.clip(confidence, a_min=1e-6, a_max=None)
        return self.cache[cache_key]

    def _nct_binary(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        cache_key = (str(record.image_path), str(user_id), str(version_id), str(chaos_master_key), "nct_binary")
        if cache_key not in self.cache:
            chaos_keygen = HashKeyGenerator(key_dim=self.key_dim, master_key=chaos_master_key)
            z_np = _record_embedding(record, self.use_normalized_embedding)
            key_np = chaos_keygen.key(user_id, version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(self.device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(z, key_vec, return_trajectory=False)
            binary = outputs["binary_template"].squeeze(0).detach().cpu().numpy()
            self.cache[cache_key] = (binary > 0).astype(np.uint8, copy=False)
        return self.cache[cache_key]

    def _key_mask(self, total_bits: int, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        cache_key = ("__key_mask__", str(user_id), str(version_id), str(chaos_master_key), str(total_bits))
        if cache_key not in self.cache:
            chaos_keygen = HashKeyGenerator(key_dim=self.key_dim, master_key=chaos_master_key)
            key_np = chaos_keygen.key(user_id, version_id)
            z = torch.zeros((1, int(self.model.cfg.embed_dim)), dtype=torch.float32, device=self.device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(z, key_vec, return_trajectory=False)
            mask = (outputs["binary_template"].squeeze(0).detach().cpu().numpy() > 0).astype(np.uint8, copy=False)
            if int(mask.shape[0]) != int(total_bits):
                raise ValueError(
                    f"key mask length {mask.shape[0]} does not match raw bit length {total_bits}; "
                    "use a checkpoint whose --template-dim matches the raw hash length."
                )
            self.cache[cache_key] = mask
        return self.cache[cache_key]

    def _base_binary(self, record, user_id: str, version_id: str, chaos_master_key: str) -> np.ndarray:
        if self.template_mode == "nct_binary":
            return self._nct_binary(record, user_id, version_id, chaos_master_key)
        if self.template_mode == "raw_binary":
            return self._raw_binary(record)
        if self.template_mode == "raw_xor_key_mask":
            raw = self._raw_binary(record)
            mask = self._key_mask(int(raw.shape[0]), user_id, version_id, chaos_master_key)
            return np.bitwise_xor(raw, mask).astype(np.uint8, copy=False)
        if self.template_mode == "raw_xor_nct_mask":
            raw = self._raw_binary(record)
            mask = self._nct_binary(record, user_id, version_id, chaos_master_key)
            if int(mask.shape[0]) != int(raw.shape[0]):
                raise ValueError(
                    f"NCT mask length {mask.shape[0]} does not match raw bit length {raw.shape[0]}; "
                    "use matching --template-dim."
                )
            return np.bitwise_xor(raw, mask).astype(np.uint8, copy=False)
        raise ValueError(
            f"unknown template_mode={self.template_mode}; "
            "choose one of: nct_binary, raw_binary, raw_xor_key_mask, raw_xor_nct_mask"
        )

    def __call__(self, record, user_id: str, version_id: str, master_key: str) -> np.ndarray:
        # The protocol passes master_key dynamically. Use it as the chaos key, and
        # derive the CTM selector key from the same user/version namespace.
        del master_key
        binary = self._base_binary(record, user_id, version_id, self.chaos_master_key)
        indices = generate_ctm_key_indices(
            user_id=user_id,
            version_id=version_id,
            total_bits=int(binary.shape[0]),
            select_bits=self.select_bits,
            master_key=self.ctm_master_key,
            sort_indices=self.sort_indices,
            selector_mode=self.selector_mode,
            selector_scores=self.selector_scores,
            selector_pool_factor=self.selector_pool_factor,
        )
        selected_bits = binary[indices]
        if self.distance_mode == "hamming":
            return selected_bits
        if self.distance_mode == "confidence_hamming":
            if self.template_mode in {"raw_binary", "raw_xor_key_mask", "raw_xor_nct_mask"}:
                confidence = self._raw_confidence(record)
                if int(confidence.shape[0]) != int(binary.shape[0]):
                    raise ValueError(
                        f"confidence length {confidence.shape[0]} does not match binary length {binary.shape[0]}"
                    )
                selected_confidence = confidence[indices]
                if self.confidence_power != 1.0:
                    selected_confidence = np.power(
                        np.clip(selected_confidence, a_min=1e-6, a_max=None),
                        self.confidence_power,
                    )
                if self.bit_weights is not None:
                    if int(self.bit_weights.shape[0]) != int(binary.shape[0]):
                        raise ValueError(
                            f"bit weight length {self.bit_weights.shape[0]} does not match binary length {binary.shape[0]}"
                        )
                    selected_confidence = selected_confidence * self.bit_weights[indices]
            else:
                selected_confidence = np.ones_like(selected_bits, dtype=np.float32)
            return {
                "bits": selected_bits,
                "confidence": selected_confidence.astype(np.float32, copy=False),
            }
        raise ValueError(f"unknown distance_mode={self.distance_mode}; choose hamming or confidence_hamming")

    def with_keys(self, chaos_master_key: str, ctm_master_key: str):
        clone = KCNCTCTMTemplateBuilder(
            model=self.model,
            device=self.device,
            key_dim=self.key_dim,
            chaos_master_key=chaos_master_key,
            ctm_master_key=ctm_master_key,
            version_id=self.version_id,
            select_bits=self.select_bits,
            use_normalized_embedding=self.use_normalized_embedding,
            sort_indices=self.sort_indices,
            template_mode=self.template_mode,
            distance_mode=self.distance_mode,
            selector_mode=self.selector_mode,
            selector_scores=self.selector_scores,
            selector_pool_factor=self.selector_pool_factor,
            confidence_power=self.confidence_power,
            bit_weights=self.bit_weights,
        )
        clone.cache = self.cache
        return clone


def evaluate_ctm_one_space(
    grouped,
    builder: KCNCTCTMTemplateBuilder,
    version_id: str,
    revocation_version_id: str,
    master_key: str,
) -> dict[str, object]:
    distance_fn = confidence_hamming_distance if builder.distance_mode == "confidence_hamming" else hamming_distance
    genuine, impostor = evaluate_same_version_matching(
        grouped=grouped,
        template_builder=builder,
        distance_fn=distance_fn,
        version_id=version_id,
        master_key=master_key,
    )
    unknown = evaluate_unknown_key_attack(
        grouped=grouped,
        template_builder=builder.with_keys(
            chaos_master_key=f"{builder.chaos_master_key}::unknown",
            ctm_master_key=f"{builder.ctm_master_key}::unknown",
        ),
        distance_fn=distance_fn,
        version_id=version_id,
        master_key=master_key,
    )
    stolen = evaluate_stolen_key_attack(
        grouped=grouped,
        template_builder=builder,
        distance_fn=distance_fn,
        version_id=version_id,
        master_key=master_key,
    )
    revocation = evaluate_cross_version_linkability(
        grouped=grouped,
        template_builder=builder,
        distance_fn=distance_fn,
        version_a=version_id,
        version_b=revocation_version_id,
        master_key=master_key,
    )
    return {
        "basic_ctm": evaluate_basic_ctm_matching(
            grouped=grouped,
            builder=builder,
            version_id=version_id,
            master_key=master_key,
        ),
        "same_key": compare_distance_sets(genuine, impostor, negative_name="impostor"),
        "unknown_key": compare_distance_sets(genuine, unknown, negative_name="attack"),
        "stolen_key": compare_distance_sets(genuine, stolen, negative_name="attack"),
        "revocation": revocation,
        "selected_bit_flip": evaluate_selected_genuine_bit_flip(
            grouped=grouped,
            builder=builder,
            version_id=version_id,
            master_key=master_key,
        ),
    }


def evaluate_selected_genuine_bit_flip(
    grouped,
    builder: KCNCTCTMTemplateBuilder,
    version_id: str,
    master_key: str,
) -> dict[str, object]:
    """Unweighted genuine flip rates over the actual CTM-selected bit pool."""
    del master_key
    bit_rates: list[np.ndarray] = []
    num_genuine_pairs = 0
    for user_id, items in grouped.items():
        if len(items) < 2:
            continue
        enroll_binary = builder._base_binary(items[0], user_id, version_id, builder.chaos_master_key)
        indices = generate_ctm_key_indices(
            user_id=user_id,
            version_id=version_id,
            total_bits=int(enroll_binary.shape[0]),
            select_bits=builder.select_bits,
            master_key=builder.ctm_master_key,
            sort_indices=builder.sort_indices,
            selector_mode=builder.selector_mode,
            selector_scores=builder.selector_scores,
            selector_pool_factor=builder.selector_pool_factor,
        )
        mismatch_count = np.zeros(int(indices.shape[0]), dtype=np.float64)
        pair_count = 0
        for probe in items[1:]:
            probe_binary = builder._base_binary(probe, user_id, version_id, builder.chaos_master_key)
            mismatch_count += (enroll_binary[indices] != probe_binary[indices]).astype(np.float64)
            pair_count += 1
        if pair_count <= 0:
            continue
        bit_rates.append((mismatch_count / float(pair_count)).astype(np.float32))
        num_genuine_pairs += int(pair_count)

    rates = np.concatenate(bit_rates, axis=0).astype(np.float32, copy=False) if bit_rates else np.asarray([], dtype=np.float32)
    output = summarize_bit_flip_rates(rates)
    output["num_genuine_pairs"] = int(num_genuine_pairs)
    output["num_selected_bit_instances"] = int(rates.size)
    output["note"] = "Unweighted genuine flip rate over selected actual bit indices; confidence weights are ignored."
    return output


def evaluate_basic_ctm_matching(
    grouped,
    builder: KCNCTCTMTemplateBuilder,
    version_id: str,
    master_key: str,
) -> dict[str, object]:
    """Basic CTM protocol: every record is protected with its own user key."""
    distance_fn = confidence_hamming_distance if builder.distance_mode == "confidence_hamming" else hamming_distance
    records = [record for items in grouped.values() for record in items]
    templates = [
        builder(record, record.user_id, version_id, master_key)
        for record in records
    ]
    genuine: list[float] = []
    impostor: list[float] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            dist = distance_fn(templates[i], templates[j])
            if records[i].user_id == records[j].user_id:
                genuine.append(dist)
            else:
                impostor.append(dist)
    return compare_distance_sets(
        np.asarray(genuine, dtype=np.float32),
        np.asarray(impostor, dtype=np.float32),
        negative_name="impostor",
    )


def evaluate_kcnct_ctm_checkpoint(
    checkpoint: Path,
    embeddings_path: Path | None,
    select_bits: int,
    chaos_master_key: str,
    ctm_master_key: str,
    version_id: str,
    revocation_version_id: str,
    device: torch.device | None = None,
    max_records: int = 0,
    template_mode: str = "nct_binary",
    distance_mode: str = "hamming",
    selector_mode: str = "random",
    selector_score_path: Path | None = None,
    selector_train_embeddings_path: Path | None = None,
    selector_score_kind: str = "reliability",
    selector_pool_factor: float = 2.0,
    confidence_power: float = 1.0,
    bit_weight_path: Path | None = None,
) -> dict[str, object]:
    model, payload, runtime_device = build_model_from_checkpoint(checkpoint, device=device)
    embedding_cfg = payload.get("embedding_config", {})
    if embeddings_path is None:
        from bio.chaotic_system_cui_3_v1.config import EmbeddingConfig

        embeddings_path = Path(embedding_cfg.get("test_embeddings_path", EmbeddingConfig().test_embeddings_path))

    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)
    model_cfg = payload["model_config"]
    template_dim = int(model_cfg["template_dim"])
    if select_bits > template_dim:
        raise ValueError(
            f"select_bits={select_bits} exceeds checkpoint template_dim={template_dim}; "
            "train with --template-dim 1024 for CTM G=512 if needed."
        )

    selector_info = load_selector_scores(
        selector_score_path,
        selector_train_embeddings_path,
        score_kind=selector_score_kind,
    )
    selector_scores = None if selector_info is None else np.asarray(selector_info["score"], dtype=np.float32)
    bit_weights = load_bit_weights(bit_weight_path, total_bits=template_dim)

    builder = KCNCTCTMTemplateBuilder(
        model=model,
        device=runtime_device,
        key_dim=int(model_cfg["key_dim"]),
        chaos_master_key=chaos_master_key,
        ctm_master_key=ctm_master_key,
        version_id=version_id,
        select_bits=select_bits,
        use_normalized_embedding=bool(embedding_cfg.get("use_normalized_embedding", True)),
        template_mode=template_mode,
        distance_mode=distance_mode,
        selector_mode=selector_mode,
        selector_scores=selector_scores,
        selector_pool_factor=selector_pool_factor,
        confidence_power=confidence_power,
        bit_weights=bit_weights,
    )
    ctm = evaluate_ctm_one_space(
        grouped=grouped,
        builder=builder,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
        master_key=chaos_master_key,
    )
    return {
        "checkpoint": str(checkpoint),
        "stage": payload.get("stage_name"),
        "epoch": payload.get("epoch"),
        "best_metric": payload.get("best_metric"),
        "embeddings_path": str(embeddings_path),
        "num_records": int(len(records)),
        "num_users": int(len(grouped)),
        "template_dim": int(template_dim),
        "select_bits": int(select_bits),
        "template_mode": str(template_mode),
        "distance_mode": str(distance_mode),
        "selector_mode": str(selector_mode),
        "selector_score_kind": str(selector_score_kind),
        "selector_pool_factor": float(selector_pool_factor),
        "confidence_power": float(confidence_power),
        "bit_weight_path": None if bit_weight_path is None else str(bit_weight_path),
        "selector_score_source": None if selector_info is None else str(selector_info.get("source", "")),
        "chaos_master_key": str(chaos_master_key),
        "ctm_master_key": str(ctm_master_key),
        "ctm": ctm,
        "distance_note": (
            f"template_mode={template_mode}, distance_mode={distance_mode}, selector_mode={selector_mode}: "
            "build a binary pool, then CTM user/version-specific bit selection and matching."
        ),
        "distance_summary": {
            "basic_ctm_genuine": ctm["basic_ctm"]["positive"],
            "basic_ctm_impostor": ctm["basic_ctm"]["impostor"],
            "same_key_genuine": ctm["same_key"]["positive"],
            "same_key_impostor": ctm["same_key"]["impostor"],
            "unknown_attack": ctm["unknown_key"]["attack"],
            "stolen_attack": ctm["stolen_key"]["attack"],
        },
    }
