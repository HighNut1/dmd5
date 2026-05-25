"""Week11B R1 failure attribution and targeted literature triage.

This phase is no-training. It rebuilds Week11A R0/R1 holdout evidence from
frozen artifacts, then explains why the R1 minimal head reduced genuine flip
while causing a secure-template FAR explosion. DB1 final is diagnostic-only and
DB2 remains forbidden.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.dont_write_bytecode = True


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK10C = BIO_ROOT / "newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1"
WEEK10E = BIO_ROOT / "newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1"
WEEK11A = BIO_ROOT / "newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1"

FOLDS = 3
BIT_DIM = 768
SECURITY_BITS = 32
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\", " db2")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week11B root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return _rel(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_json_safe(value), sort_keys=True)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key, "")) for key in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _load_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W11A = _load_module(WEEK11A / "src/week11a.py", "week11a_for_week11b")
W10B = W11A.W10B


def _load_r1_head(fold: int) -> Any:
    ckpt_path = WEEK11A / f"checkpoints/fold{fold}_R1_MINIMAL_A2_STE_STABLE.pt"
    _assert_no_db2(ckpt_path)
    model = W11A.StableHead()
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _anchor_logits(bundle: dict[str, Any], split: str) -> np.ndarray:
    z = bundle["data"][split]["z"]
    head = bundle["head"]
    return (W10B._standardize(z, head["mean"], head["std"]) @ head["weight"] + head["bias"][None, :]).astype(np.float32)


@torch.no_grad()
def _r1_logits(model: Any, z: np.ndarray) -> np.ndarray:
    x = torch.as_tensor(z.astype(np.float32), dtype=torch.float32)
    return model(x).detach().cpu().numpy().astype(np.float32)


def _decode_bits(bits: dict[str, np.ndarray], pairs: dict[str, Any], reliability: np.ndarray, split: str) -> dict[str, Any]:
    rep_count = BIT_DIM // SECURITY_BITS
    helper_bits = SECURITY_BITS * rep_count
    transformed: dict[str, np.ndarray] = {}
    positions: np.ndarray | None = None
    for key, value in bits.items():
        transformed[key], pos = W10B._keyed_transform(value, helper_bits, KEY_SEED)
        if positions is None:
            positions = pos
    if positions is None:
        raise RuntimeError("no key positions generated")
    weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32)
    accept, score = W10B._decode_accept(
        transformed[split],
        transformed[split],
        pairs[split],
        SECURITY_BITS,
        rep_count,
        weights,
        W10B.REPLAY_DECODER,
    )
    return {"accept": accept, "score": score, "metric": W11A._metric_from_accept(pairs[split]["labels"], accept)}


def _identity(split: str, finger: str) -> str:
    if split.startswith("current"):
        return f"current::{finger}"
    if split.startswith("db1"):
        return f"db1::{finger}"
    return f"{split}::{finger}"


def _identity_tokens(identity: str) -> set[str]:
    parts = identity.split("::")
    tokens = {identity}
    if parts:
        tokens.add(parts[-1])
    if len(parts) >= 2:
        tokens.add("::".join(parts[1:]))
    return tokens


def _pair_key(left: str, right: str) -> str:
    return "||".join(sorted([left, right]))


def _mean(values: list[float]) -> float:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else math.nan


def _q(values: list[float], quantile: float) -> float:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.quantile(clean, quantile)) if clean else math.nan


def _metric_from_rows(rows: list[dict[str, Any]], run_prefix: str) -> dict[str, Any]:
    genuine = [r for r in rows if int(r["label"]) == 1]
    impostor = [r for r in rows if int(r["label"]) == 0]
    gar = sum(bool(r[f"{run_prefix}_accept"]) for r in genuine) / max(len(genuine), 1)
    far = sum(bool(r[f"{run_prefix}_accept"]) for r in impostor) / max(len(impostor), 1)
    return {"genuine_pairs": len(genuine), "impostor_pairs": len(impostor), "GAR": gar, "FAR": far}


def _resource_audit() -> dict[str, Any]:
    files = [
        _file_record(WEEK11A / "results/week11a_decision.json", "week11a_decision"),
        _file_record(WEEK11A / "results/r0_replay_summary.json", "week11a_r0_summary"),
        _file_record(WEEK11A / "results/r1_cv_eval_summary.json", "week11a_r1_summary"),
        _file_record(WEEK11A / "results/r1_fold_eval_summary.csv", "week11a_r1_fold_eval"),
        _file_record(WEEK11A / "results/r1_training_log.csv", "week11a_r1_training_log"),
        _file_record(WEEK11A / "checkpoints/fold0_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold0_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold1_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold1_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold2_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold2_r1_checkpoint"),
        _file_record(WEEK10C / "results/hard_negative_pairs.csv", "week10c_hard_negative_pairs"),
        _file_record(WEEK10C / "results/per_identity_error_map.csv", "week10c_per_identity_error_map"),
        _file_record(WEEK10C / "results/domain_drift_summary.csv", "week10c_domain_drift_summary"),
        _file_record(WEEK10C / "results/week10c_decision.json", "week10c_decision"),
        _file_record(WEEK10E / "results/r0_r1_registry.json", "week10e_r0_r1_registry"),
        _file_record(WEEK10E / "results/conditional_trigger_registry.json", "week10e_conditional_trigger_registry"),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_fold_manifest"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "week7a_current_a2_embeddings"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "week7a_db1_a2_embeddings"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table_diagnostic_only"),
    ]
    week11a_decision = _read_json(WEEK11A / "results/week11a_decision.json")
    payload = {
        "phase": "week11b_r1_failure_attribution_audit",
        "timestamp_utc": _now(),
        "training_run": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "external_download": False,
        "raw_biometric_bits_written": False,
        "protected_templates_written": False,
        "helper_metadata_written": False,
        "literature_search_scope": "targeted_failure_mode_only",
        "candidate_selection_split": "Week9F native identity-disjoint CV holdout",
        "r1_signal_grade_from_week11a": week11a_decision.get("r1_signal_grade"),
        "allow_week11b_r2_from_week11a": week11a_decision.get("allow_week11b_r2"),
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files)
        or week11a_decision.get("r1_signal_grade") != "fail",
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11B resource audit failed")
    return payload


def _rebuild_evidence() -> dict[str, Any]:
    pair_rows: list[dict[str, Any]] = []
    fold_payloads: dict[int, dict[str, Any]] = {}
    r1_bits_by_fold: dict[int, dict[str, np.ndarray]] = {}
    r1_logits_by_fold: dict[int, dict[str, np.ndarray]] = {}
    r0_logits_by_fold: dict[int, dict[str, np.ndarray]] = {}

    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        model = _load_r1_head(fold)
        data = bundle["data"]
        pairs = bundle["pairs"]
        r1_bits = {split: W11A._predict_bits(model, data[split]["z"], torch.device("cpu")) for split in data}
        reliability = W11A._train_reliability(r1_bits, pairs)
        r1_logits = {split: _r1_logits(model, data[split]["z"]) for split in data}
        r0_logits = {split: _anchor_logits(bundle, split) for split in data}
        fold_payloads[fold] = bundle
        r1_bits_by_fold[fold] = r1_bits
        r1_logits_by_fold[fold] = r1_logits
        r0_logits_by_fold[fold] = r0_logits

        for split in ("current_holdout", "db1_holdout"):
            r0_score = W10B.score_split(bundle, split)
            r1_score = _decode_bits(r1_bits, pairs, reliability, split)
            split_pairs = pairs[split]
            split_data = data[split]
            for idx, label in enumerate(split_pairs["labels"]):
                li = int(split_pairs["left"][idx])
                ri = int(split_pairs["right"][idx])
                r0_accept = bool(r0_score["accept"][idx])
                r1_accept = bool(r1_score["accept"][idx])
                transition = (
                    f"R0_{'accept' if r0_accept else 'reject'}_"
                    f"R1_{'accept' if r1_accept else 'reject'}"
                )
                left_finger = str(split_data["fingers"][li])
                right_finger = str(split_data["fingers"][ri])
                left_identity = _identity(split, left_finger)
                right_identity = _identity(split, right_finger)
                pair_rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "pair_id": str(split_pairs["pair_id"][idx]) if "pair_id" in split_pairs else f"{split}_{li}_{ri}",
                        "source_context": "current" if split.startswith("current") else "db1",
                        "left_index": li,
                        "right_index": ri,
                        "left_identity": left_identity,
                        "right_identity": right_identity,
                        "identity_pair": _pair_key(left_identity, right_identity),
                        "label": int(label),
                        "R0_accept": r0_accept,
                        "R1_accept": r1_accept,
                        "transition": transition,
                        "R0_block_ratio": float(r0_score["score"][idx]),
                        "R1_block_ratio": float(r1_score["score"][idx]),
                        "R0_reject_R1_accept_impostor": bool(int(label) == 0 and (not r0_accept) and r1_accept),
                        "R1_false_accept": bool(int(label) == 0 and r1_accept),
                        "R1_rejected_genuine": bool(int(label) == 1 and not r1_accept),
                    }
                )
    _write_csv(RESULTS / "r0_r1_pair_transition_audit.csv", pair_rows)
    return {
        "pair_rows": pair_rows,
        "fold_payloads": fold_payloads,
        "r1_bits_by_fold": r1_bits_by_fold,
        "r1_logits_by_fold": r1_logits_by_fold,
        "r0_logits_by_fold": r0_logits_by_fold,
    }


def _false_accept_overlap(pair_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    hard_rows = _read_csv(WEEK10C / "results/hard_negative_pairs.csv")
    identity_rows = _read_csv(WEEK10C / "results/per_identity_error_map.csv")
    hard_tokens: set[str] = set()
    hard_pair_tokens: set[str] = set()
    for row in hard_rows:
        left = str(row.get("left_finger") or row.get("left") or "")
        right = str(row.get("right_finger") or row.get("right") or "")
        if left:
            hard_tokens.add(left)
        if right:
            hard_tokens.add(right)
        if left and right:
            hard_pair_tokens.add(_pair_key(left, right))
            hard_pair_tokens.add(_pair_key(f"current::{left}", f"current::{right}"))
            hard_pair_tokens.add(_pair_key(f"db1::{left}", f"db1::{right}"))
    top_tail = identity_rows[: max(1, math.ceil(len(identity_rows) * 0.10))]
    tail_tokens = {row.get("identity_key", "") for row in top_tail} | {row.get("identity", "") for row in top_tail}
    false_accepts = [r for r in pair_rows if r["R1_false_accept"]]
    new_false_accepts = [r for r in pair_rows if r["R0_reject_R1_accept_impostor"]]

    endpoint_counter: Counter[str] = Counter()
    pair_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    hard_overlap = 0
    tail_overlap = 0
    for row in false_accepts:
        left_tokens = _identity_tokens(str(row["left_identity"]))
        right_tokens = _identity_tokens(str(row["right_identity"]))
        endpoint_counter[str(row["left_identity"])] += 1
        endpoint_counter[str(row["right_identity"])] += 1
        pair_counter[str(row["identity_pair"])] += 1
        source_counter[str(row["source_context"])] += 1
        if (left_tokens | right_tokens) & hard_tokens or str(row["identity_pair"]) in hard_pair_tokens:
            hard_overlap += 1
        if (left_tokens | right_tokens) & tail_tokens:
            tail_overlap += 1

    total = max(len(false_accepts), 1)
    top5_share = sum(count for _, count in endpoint_counter.most_common(5)) / max(sum(endpoint_counter.values()), 1)
    rows: list[dict[str, Any]] = [
        {
            "section": "summary",
            "metric": "r1_false_accept_count",
            "value": len(false_accepts),
            "share": "",
            "details": "",
        },
        {
            "section": "summary",
            "metric": "r0_reject_r1_accept_impostor_count",
            "value": len(new_false_accepts),
            "share": len(new_false_accepts) / max(len([r for r in pair_rows if int(r["label"]) == 0]), 1),
            "details": "",
        },
        {
            "section": "summary",
            "metric": "week10c_hard_negative_overlap",
            "value": hard_overlap,
            "share": hard_overlap / total,
            "details": "identity or identity-pair token overlap",
        },
        {
            "section": "summary",
            "metric": "tail_identity_overlap",
            "value": tail_overlap,
            "share": tail_overlap / total,
            "details": "top 10pct Week10C endpoint identities",
        },
        {
            "section": "summary",
            "metric": "top5_false_accept_endpoint_share",
            "value": sum(count for _, count in endpoint_counter.most_common(5)),
            "share": top5_share,
            "details": "",
        },
    ]
    for identity, count in endpoint_counter.most_common(20):
        rows.append({"section": "top_endpoint_identity", "metric": identity, "value": count, "share": count / max(sum(endpoint_counter.values()), 1), "details": ""})
    for pair, count in pair_counter.most_common(20):
        rows.append({"section": "top_identity_pair", "metric": pair, "value": count, "share": count / max(sum(pair_counter.values()), 1), "details": ""})
    for source, count in source_counter.most_common():
        rows.append({"section": "source_context", "metric": source, "value": count, "share": count / total, "details": ""})
    _write_csv(RESULTS / "false_accept_overlap_audit.csv", rows)
    summary = {
        "r1_false_accept_count": len(false_accepts),
        "r0_reject_r1_accept_impostor_count": len(new_false_accepts),
        "hard_negative_overlap_share": hard_overlap / total,
        "tail_identity_overlap_share": tail_overlap / total,
        "top5_false_accept_endpoint_share": top5_share,
        "top_identity_pair": pair_counter.most_common(1)[0][0] if pair_counter else "",
    }
    return rows, summary


def _bit_stats(bits: np.ndarray) -> dict[str, float]:
    x = bits.astype(np.float32)
    p = x.mean(axis=0)
    eps = 1e-8
    entropy = -(p * np.log2(p + eps) + (1.0 - p) * np.log2(1.0 - p + eps))
    near_constant = int(((p < 0.05) | (p > 0.95)).sum())
    signed = x * 2.0 - 1.0
    centered = signed - signed.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(signed.shape[0] - 1, 1)
    diag = np.sqrt(np.clip(np.diag(cov), 1e-8, None))
    corr = cov / (diag[:, None] * diag[None, :])
    offdiag = corr[~np.eye(corr.shape[0], dtype=bool)]
    eigvals = np.linalg.eigvalsh(np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0))
    eigvals = np.clip(eigvals, 0.0, None)
    if eigvals.sum() > 0:
        prob = eigvals / eigvals.sum()
        effective_rank = float(np.exp(-(prob * np.log(prob + 1e-12)).sum()))
    else:
        effective_rank = 0.0
    return {
        "bit_entropy_mean": float(entropy.mean()),
        "bit_entropy_min": float(entropy.min()),
        "near_constant_bit_count": near_constant,
        "mean_abs_offdiag_correlation": float(np.mean(np.abs(offdiag))),
        "max_abs_offdiag_correlation": float(np.max(np.abs(offdiag))),
        "effective_rank_proxy": effective_rank,
    }


def _flip_distribution(bits: np.ndarray, pairs: dict[str, np.ndarray], label_value: int) -> dict[str, float]:
    labels = pairs["labels"]
    mask = labels == label_value
    if not mask.any():
        return {"flip_mean": math.nan, "flip_q10": math.nan, "flip_q50": math.nan, "flip_q90": math.nan}
    diffs = np.logical_xor(bits[pairs["left"][mask]], bits[pairs["right"][mask]]).mean(axis=1)
    return {
        "flip_mean": float(diffs.mean()),
        "flip_q10": float(np.quantile(diffs, 0.10)),
        "flip_q50": float(np.quantile(diffs, 0.50)),
        "flip_q90": float(np.quantile(diffs, 0.90)),
    }


def _bit_entropy_audit(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold, bundle in evidence["fold_payloads"].items():
        for split in ("current_holdout", "db1_holdout"):
            pairs = bundle["pairs"][split]
            for run_name, bits in (("R0", bundle["bits"][split]), ("R1", evidence["r1_bits_by_fold"][fold][split])):
                stats = _bit_stats(bits)
                same = _flip_distribution(bits, pairs, 1)
                imp = _flip_distribution(bits, pairs, 0)
                row = {"fold": fold, "split": split, "run": run_name}
                row.update(stats)
                row.update({f"same_{k}": v for k, v in same.items()})
                row.update({f"impostor_{k}": v for k, v in imp.items()})
                rows.append(row)
    combined: dict[str, dict[str, float]] = {}
    for run_name in ("R0", "R1"):
        subset = [r for r in rows if r["run"] == run_name]
        combined[run_name] = {
            "bit_entropy_mean": _mean([r["bit_entropy_mean"] for r in subset]),
            "mean_abs_offdiag_correlation": _mean([r["mean_abs_offdiag_correlation"] for r in subset]),
            "effective_rank_proxy": _mean([r["effective_rank_proxy"] for r in subset]),
            "near_constant_bit_count": _mean([r["near_constant_bit_count"] for r in subset]),
            "impostor_flip_mean": _mean([r["impostor_flip_mean"] for r in subset]),
        }
    _write_csv(RESULTS / "bit_entropy_correlation_audit.csv", rows)
    return rows, combined


def _soft_hamming(logits: np.ndarray, pairs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.asarray([], dtype=np.float32)
    soft = np.tanh(2.0 * logits)
    corr = (soft[pairs["left"][mask]] * soft[pairs["right"][mask]]).mean(axis=1)
    return ((1.0 - corr) / 2.0).astype(np.float32)


def _cosine_pairs(logits: np.ndarray, pairs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.asarray([], dtype=np.float32)
    x = logits[pairs["left"][mask]]
    y = logits[pairs["right"][mask]]
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return ((x * y).sum(axis=1) / np.clip(denom, 1e-8, None)).astype(np.float32)


def _geometry_drift_audit(evidence: dict[str, Any], pair_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    transition_by_key = {
        (int(r["fold"]), str(r["split"]), str(r["pair_id"])): r
        for r in pair_rows
    }
    rows: list[dict[str, Any]] = []
    for fold, bundle in evidence["fold_payloads"].items():
        for split in ("current_holdout", "db1_holdout"):
            pairs = bundle["pairs"][split]
            labels = pairs["labels"]
            pair_ids = np.asarray(pairs["pair_id"]).astype(str)
            categories = {
                "same": labels == 1,
                "impostor_all": labels == 0,
                "r1_false_accept": np.asarray([
                    bool(transition_by_key[(fold, split, pid)]["R1_false_accept"]) for pid in pair_ids
                ]),
                "r0_reject_r1_accept_impostor": np.asarray([
                    bool(transition_by_key[(fold, split, pid)]["R0_reject_R1_accept_impostor"]) for pid in pair_ids
                ]),
            }
            r0_logits = evidence["r0_logits_by_fold"][fold][split]
            r1_logits = evidence["r1_logits_by_fold"][fold][split]
            for category, mask in categories.items():
                r0_h = _soft_hamming(r0_logits, pairs, mask)
                r1_h = _soft_hamming(r1_logits, pairs, mask)
                r0_c = _cosine_pairs(r0_logits, pairs, mask)
                r1_c = _cosine_pairs(r1_logits, pairs, mask)
                rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "category": category,
                        "pair_count": int(mask.sum()),
                        "R0_soft_hamming_mean": float(r0_h.mean()) if r0_h.size else math.nan,
                        "R1_soft_hamming_mean": float(r1_h.mean()) if r1_h.size else math.nan,
                        "soft_hamming_delta_R1_minus_R0": float(r1_h.mean() - r0_h.mean()) if r0_h.size and r1_h.size else math.nan,
                        "R0_cosine_mean": float(r0_c.mean()) if r0_c.size else math.nan,
                        "R1_cosine_mean": float(r1_c.mean()) if r1_c.size else math.nan,
                        "cosine_delta_R1_minus_R0": float(r1_c.mean() - r0_c.mean()) if r0_c.size and r1_c.size else math.nan,
                    }
                )
    _write_csv(RESULTS / "pairwise_geometry_drift_audit.csv", rows)
    new_false = [r for r in rows if r["category"] == "r0_reject_r1_accept_impostor" and int(r["pair_count"]) > 0]
    impostor = [r for r in rows if r["category"] == "impostor_all" and int(r["pair_count"]) > 0]
    summary = {
        "new_false_accept_soft_hamming_delta_mean": _mean([r["soft_hamming_delta_R1_minus_R0"] for r in new_false]),
        "impostor_soft_hamming_delta_mean": _mean([r["soft_hamming_delta_R1_minus_R0"] for r in impostor]),
        "new_false_accept_cosine_delta_mean": _mean([r["cosine_delta_R1_minus_R0"] for r in new_false]),
    }
    return rows, summary


def _block_accept_audit(pair_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_name, score_col, accept_col in (("R0", "R0_block_ratio", "R0_accept"), ("R1", "R1_block_ratio", "R1_accept")):
        for label_name, label_value in (("genuine", 1), ("impostor", 0)):
            subset = [r for r in pair_rows if int(r["label"]) == label_value]
            scores = [float(r[score_col]) for r in subset]
            rows.append(
                {
                    "run": run_name,
                    "label": label_name,
                    "pair_count": len(subset),
                    "accept_rate": sum(bool(r[accept_col]) for r in subset) / max(len(subset), 1),
                    "score_mean": _mean(scores),
                    "score_q50": _q(scores, 0.50),
                    "score_q90": _q(scores, 0.90),
                    "score_q95": _q(scores, 0.95),
                    "score_q99": _q(scores, 0.99),
                }
            )
    for transition in sorted(set(str(r["transition"]) for r in pair_rows)):
        subset = [r for r in pair_rows if str(r["transition"]) == transition and int(r["label"]) == 0]
        scores = [float(r["R1_block_ratio"]) for r in subset]
        rows.append(
            {
                "run": "R1",
                "label": f"impostor_{transition}",
                "pair_count": len(subset),
                "accept_rate": sum(bool(r["R1_accept"]) for r in subset) / max(len(subset), 1),
                "score_mean": _mean(scores),
                "score_q50": _q(scores, 0.50),
                "score_q90": _q(scores, 0.90),
                "score_q95": _q(scores, 0.95),
                "score_q99": _q(scores, 0.99),
            }
        )
    _write_csv(RESULTS / "block_accept_distribution_audit.csv", rows)
    r0_imp = next(r for r in rows if r["run"] == "R0" and r["label"] == "impostor")
    r1_imp = next(r for r in rows if r["run"] == "R1" and r["label"] == "impostor")
    summary = {
        "R0_impostor_accept_rate": r0_imp["accept_rate"],
        "R1_impostor_accept_rate": r1_imp["accept_rate"],
        "impostor_accept_rate_delta": r1_imp["accept_rate"] - r0_imp["accept_rate"],
        "R0_impostor_score_mean": r0_imp["score_mean"],
        "R1_impostor_score_mean": r1_imp["score_mean"],
        "impostor_score_mean_delta": r1_imp["score_mean"] - r0_imp["score_mean"],
        "R0_impostor_score_q95": r0_imp["score_q95"],
        "R1_impostor_score_q95": r1_imp["score_q95"],
        "impostor_score_q95_delta": r1_imp["score_q95"] - r0_imp["score_q95"],
    }
    return rows, summary


def _identity_error_concentration(pair_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    accepted_counter: Counter[str] = Counter()
    new_counter: Counter[str] = Counter()
    rejected_genuine_counter: Counter[str] = Counter()
    for row in pair_rows:
        identities = [str(row["left_identity"]), str(row["right_identity"])]
        if bool(row["R1_false_accept"]):
            for identity in identities:
                accepted_counter[identity] += 1
        if bool(row["R0_reject_R1_accept_impostor"]):
            for identity in identities:
                new_counter[identity] += 1
        if bool(row["R1_rejected_genuine"]):
            for identity in identities:
                rejected_genuine_counter[identity] += 1
    all_identities = sorted(set(accepted_counter) | set(new_counter) | set(rejected_genuine_counter))
    rows = [
        {
            "identity": identity,
            "r1_false_accept_endpoint_count": accepted_counter[identity],
            "r0_reject_r1_accept_endpoint_count": new_counter[identity],
            "r1_rejected_genuine_endpoint_count": rejected_genuine_counter[identity],
        }
        for identity in all_identities
    ]
    rows.sort(key=lambda r: (r["r1_false_accept_endpoint_count"], r["r0_reject_r1_accept_endpoint_count"], r["r1_rejected_genuine_endpoint_count"]), reverse=True)
    _write_csv(RESULTS / "fold_identity_error_concentration.csv", rows)
    total = sum(accepted_counter.values())
    top5_share = sum(count for _, count in accepted_counter.most_common(5)) / max(total, 1)
    top10pct_n = max(1, math.ceil(len(rows) * 0.10))
    rejected_total = sum(rejected_genuine_counter.values())
    top10_rejected_share = sum(r["r1_rejected_genuine_endpoint_count"] for r in rows[:top10pct_n]) / max(rejected_total, 1)
    summary = {
        "top5_false_accept_endpoint_share": top5_share,
        "top10pct_rejected_genuine_endpoint_share": top10_rejected_share,
        "top_false_accept_identity": rows[0]["identity"] if rows else "",
    }
    return rows, summary


def _training_loss_diagnostic() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    logs = _read_csv(WEEK11A / "results/r1_training_log.csv")
    by_fold: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in logs:
        by_fold[str(row["fold"])].append(row)
    rows: list[dict[str, Any]] = []
    for fold, items in sorted(by_fold.items(), key=lambda kv: int(kv[0])):
        items.sort(key=lambda r: int(r["step"]))
        first = items[0]
        last = items[-1]
        same_first = float(first["L_same"])
        same_last = float(last["L_same"])
        imp_last = float(last["L_imp"])
        a2_last = float(last["L_A2"])
        rows.append(
            {
                "fold": fold,
                "first_step": int(first["step"]),
                "last_step": int(last["step"]),
                "loss_total_first": float(first["loss_total"]),
                "loss_total_last": float(last["loss_total"]),
                "L_same_first": same_first,
                "L_same_last": same_last,
                "L_same_relative_drop": (same_first - same_last) / max(abs(same_first), 1e-12),
                "L_imp_last": imp_last,
                "L_ent_last": float(last["L_ent"]),
                "L_q_last": float(last["L_q"]),
                "L_A2_last": a2_last,
                "L_same_to_L_imp_last_ratio": same_last / max(imp_last, 1e-12),
                "L_same_to_L_A2_last_ratio": same_last / max(a2_last, 1e-12),
            }
        )
    _write_csv(RESULTS / "training_loss_diagnostic.csv", rows)
    summary = {
        "L_same_relative_drop_mean": _mean([r["L_same_relative_drop"] for r in rows]),
        "L_imp_last_mean": _mean([r["L_imp_last"] for r in rows]),
        "L_A2_last_mean": _mean([r["L_A2_last"] for r in rows]),
        "L_same_to_L_imp_last_ratio_mean": _mean([r["L_same_to_L_imp_last_ratio"] for r in rows]),
    }
    return rows, summary


def _literature_matrix() -> list[dict[str, Any]]:
    rows = [
        {
            "bucket": "deep supervised hashing trivial solution / high bit correlation",
            "paper": "On Trivial Solution and High Correlation Problems in Deep Supervised Hashing",
            "problem_addressed": "Deep hashing objectives can converge to highly correlated or degenerate bits.",
            "mechanism": "Analyzes trivial solutions and proposes constraints against high bit correlation.",
            "which_Week11A_symptom_it_explains": "R1 impostor flip is too low and FAR explodes despite genuine flip reduction.",
            "evidence_required_from_our_audit": "R1 mean_abs_offdiag_correlation rises or effective_rank drops versus R0.",
            "possible_R1b_implication": "Strengthen bit decorrelation/effective-rank regularization before adding new branches.",
            "risk_why_not_directly_adopt": "General image retrieval hashing objective, not KOST block-level security.",
            "priority": "high",
            "source_url": "https://ojs.aaai.org/index.php/AAAI/article/view/11855",
        },
        {
            "bucket": "deep supervised hashing trivial solution / high bit correlation",
            "paper": "Deep Supervised Discrete Hashing",
            "problem_addressed": "Joint feature/hash learning with discrete optimization and pairwise supervision.",
            "mechanism": "Optimizes binary codes directly and includes balance/decorrelation constraints.",
            "which_Week11A_symptom_it_explains": "Naive pair losses can improve same pairs but require explicit code constraints.",
            "evidence_required_from_our_audit": "R1 bit balance, entropy, or correlation worsens versus R0.",
            "possible_R1b_implication": "Use discrete-code constraints as guardrails around STE/tanh head training.",
            "risk_why_not_directly_adopt": "Retrieval labels differ from biometric open-set impostor control.",
            "priority": "medium",
            "source_url": "https://papers.nips.cc/paper_files/paper/2017/hash/91ad15e8d2dd83b1b1e91d4e1f3f2460-Abstract.html",
        },
        {
            "bucket": "bit balance, entropy, decorrelation, anti-collapse hashing",
            "paper": "Deep Polarized Network for Supervised Learning of Accurate Binary Hashing Codes",
            "problem_addressed": "Near-zero logits cause unstable hash bits.",
            "mechanism": "Polarization pushes outputs away from 0 while preserving semantics.",
            "which_Week11A_symptom_it_explains": "R1 reduced genuine flip but may still need safer quantization without collapsing impostors.",
            "evidence_required_from_our_audit": "Near-constant bits or weak margin appears together with FAR increase.",
            "possible_R1b_implication": "Retune L_q jointly with stronger impostor/decorrelation constraints.",
            "risk_why_not_directly_adopt": "Polarization alone may further increase same-code collapse if L_imp is weak.",
            "priority": "medium",
            "source_url": "https://www.ijcai.org/proceedings/2020/115",
        },
        {
            "bucket": "bit balance, entropy, decorrelation, anti-collapse hashing",
            "paper": "Deep Cauchy Hashing for Hamming Space Retrieval",
            "problem_addressed": "Mismatch between continuous similarity objectives and Hamming-space retrieval.",
            "mechanism": "Uses Cauchy distribution based loss to shape Hamming distances.",
            "which_Week11A_symptom_it_explains": "R1 training objective may not match secure-template Hamming/block behavior.",
            "evidence_required_from_our_audit": "Bit-level improvement coexists with worse block accept distribution.",
            "possible_R1b_implication": "Consider a Hamming/block-aware impostor surrogate instead of pure soft correlation.",
            "risk_why_not_directly_adopt": "Retrieval loss is not a security proof and does not model keyed transform.",
            "priority": "medium",
            "source_url": "https://openaccess.thecvf.com/content_cvpr_2018/html/Cao_Deep_Cauchy_Hashing_CVPR_2018_paper.html",
        },
        {
            "bucket": "hard-negative mining and false-accept constrained metric learning",
            "paper": "Deep Adversarial Metric Learning",
            "problem_addressed": "Metric models can ignore hard negatives under ordinary sampling.",
            "mechanism": "Generates/adapts hard negative examples for metric learning.",
            "which_Week11A_symptom_it_explains": "R1 may be trained mostly against easy impostors, leaving false accepts concentrated.",
            "evidence_required_from_our_audit": "R0_reject_R1_accept pairs overlap Week10C hard-negative identities.",
            "possible_R1b_implication": "Use safer hard-impostor sampling within R1 only if concentration is confirmed.",
            "risk_why_not_directly_adopt": "Adversarial generation is outside current R1 scope and may overfit small folds.",
            "priority": "high",
            "source_url": "https://openaccess.thecvf.com/content_cvpr_2018/html/Duan_Deep_Adversarial_Metric_CVPR_2018_paper.html",
        },
        {
            "bucket": "hard-negative mining and false-accept constrained metric learning",
            "paper": "Sampling Matters in Deep Embedding Learning",
            "problem_addressed": "Naive sampling can produce poor metric-learning gradients.",
            "mechanism": "Distance-weighted sampling balances informative positive and negative pairs.",
            "which_Week11A_symptom_it_explains": "R1 L_imp may see too many easy impostors, so impostor separation is weak.",
            "evidence_required_from_our_audit": "Training loss diagnostic shows weak L_imp while holdout hard negatives fail.",
            "possible_R1b_implication": "Replace random impostor sampling with constrained distance/score-aware sampling.",
            "risk_why_not_directly_adopt": "Distance weighting must be adapted to identity-disjoint and KOST block metrics.",
            "priority": "high",
            "source_url": "https://openaccess.thecvf.com/content_ICCV_2017/html/Wu_Sampling_Matters_in_ICCV_2017_paper.html",
        },
        {
            "bucket": "pairwise geometry preserving distillation / relational distillation",
            "paper": "Relational Knowledge Distillation",
            "problem_addressed": "Student models can lose teacher pairwise geometry under sample-wise distillation.",
            "mechanism": "Distills pairwise distances and angles rather than only point-wise outputs.",
            "which_Week11A_symptom_it_explains": "R1 sample-level A2 preserve may not protect impostor pair separation.",
            "evidence_required_from_our_audit": "A2/R0 pairwise impostor geometry drifts strongly in R1 false accepts.",
            "possible_R1b_implication": "Add pairwise A2 geometry preserve for same/impostor/hard-negative pairs.",
            "risk_why_not_directly_adopt": "Teacher-student framing must remain internal A2-preserve, not external teacher.",
            "priority": "high",
            "source_url": "https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html",
        },
        {
            "bucket": "pairwise geometry preserving distillation / relational distillation",
            "paper": "Similarity-Preserving Knowledge Distillation",
            "problem_addressed": "Student networks can lose example-to-example similarity structure.",
            "mechanism": "Matches pairwise similarity matrices between teacher and student representations.",
            "which_Week11A_symptom_it_explains": "R1 logits may preserve individual anchors but distort impostor neighborhoods.",
            "evidence_required_from_our_audit": "R1 accepted impostor cosine rises versus R0/A2 anchor geometry.",
            "possible_R1b_implication": "Use pairwise similarity preservation on fold train/calibration pairs.",
            "risk_why_not_directly_adopt": "Needs careful weighting to avoid freezing R1 into replay with no stability gain.",
            "priority": "medium",
            "source_url": "https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html",
        },
        {
            "bucket": "biometric hashing / template protection similarity leakage",
            "paper": "BioDeepHash: A Deep Learning Approach to Biometric Template Protection",
            "problem_addressed": "Stable biometric code should precede cryptographic hashing.",
            "mechanism": "Learns stable code and applies hash protection instead of relying on heavy helper data.",
            "which_Week11A_symptom_it_explains": "R1 shows stable-code learning can reduce genuine flip but must also control impostors.",
            "evidence_required_from_our_audit": "Genuine flip reduction exists but impostor flip/entropy is unsafe.",
            "possible_R1b_implication": "Keep stable-code goal, but add explicit impostor/security-aware constraints.",
            "risk_why_not_directly_adopt": "Face/iris setting; not directly single-fingerprint KOST block decoder.",
            "priority": "medium",
            "source_url": "https://arxiv.org/abs/2408.03704",
        },
        {
            "bucket": "biometric hashing / template protection similarity leakage",
            "paper": "Deep Secure Quantization: On Secure Biometric Hashing Against Similarity-Based Attacks",
            "problem_addressed": "Protected biometric hashes can leak similarity structure.",
            "mechanism": "Quantization/protection design considers similarity-based attacks.",
            "which_Week11A_symptom_it_explains": "R1 may make different fingers too similar after protection.",
            "evidence_required_from_our_audit": "R1 protected/block scores shift upward for impostors.",
            "possible_R1b_implication": "Audit protected-space similarity during training, not only raw bit stability.",
            "risk_why_not_directly_adopt": "Different setup and not a drop-in KOST decoder loss.",
            "priority": "medium",
            "source_url": "https://www.sciencedirect.com/science/article/abs/pii/S0165168418302974",
        },
        {
            "bucket": "block-level or security-aware training objective ideas",
            "paper": "AuthNet: Constrained Biometric Authentication and Presentation Attack Detection",
            "problem_addressed": "Authentication systems need constraints on false accepts, not only representation quality.",
            "mechanism": "Constrained learning view for biometric authentication objectives.",
            "which_Week11A_symptom_it_explains": "R1 improves GAR but violates FAR constraint.",
            "evidence_required_from_our_audit": "FAR explosion is confirmed while security gates remain key-separated.",
            "possible_R1b_implication": "Introduce FAR-aware/block-level surrogate as a constraint, not a calibration module.",
            "risk_why_not_directly_adopt": "Task formulation differs and may need careful protocol adaptation.",
            "priority": "medium",
            "source_url": "https://openaccess.thecvf.com/content_cvpr_2018_workshops/w13/html/George_AuthNet_Constrained_Biometric_CVPR_2018_paper.html",
        },
        {
            "bucket": "block-level or security-aware training objective ideas",
            "paper": "Focal Loss for Dense Object Detection",
            "problem_addressed": "Easy examples dominate loss under class imbalance.",
            "mechanism": "Downweights easy examples so hard failures drive gradients.",
            "which_Week11A_symptom_it_explains": "R1 L_imp may be dominated by easy impostors while false accepts remain hard.",
            "evidence_required_from_our_audit": "False accepts concentrate in hard identities and L_imp remains weak.",
            "possible_R1b_implication": "Use a focal-style impostor/block surrogate for R1b, not full R2.",
            "risk_why_not_directly_adopt": "Detection loss is only an analogy; biometric security thresholds differ.",
            "priority": "low",
            "source_url": "https://openaccess.thecvf.com/content_ICCV_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html",
        },
        {
            "bucket": "bit balance, entropy, decorrelation, anti-collapse hashing",
            "paper": "HashNet: Deep Learning to Hash by Continuation",
            "problem_addressed": "Binary optimization mismatch and imbalanced similarity labels in deep hashing.",
            "mechanism": "Continuation method and weighted pairwise loss for imbalanced data.",
            "which_Week11A_symptom_it_explains": "R1 may suffer from objective imbalance between same stability and impostor control.",
            "evidence_required_from_our_audit": "Loss diagnostic shows same-loss dominance plus FAR growth.",
            "possible_R1b_implication": "Reweight pair objectives and schedule binarization more carefully.",
            "risk_why_not_directly_adopt": "Retrieval mAP target differs from secure-template GAR/FAR.",
            "priority": "medium",
            "source_url": "https://openaccess.thecvf.com/content_ICCV_2017/html/Cao_HashNet_Deep_Learning_ICCV_2017_paper.html",
        },
        {
            "bucket": "biometric hashing / template protection similarity leakage",
            "paper": "Fuzzy Commitments Offer Insufficient Protection to Biometric Templates Produced by Deep Learning",
            "problem_addressed": "Helper/ECC protection can fail when deep biometric templates have insufficient entropy.",
            "mechanism": "Attacks and entropy analysis against protected deep biometric templates.",
            "which_Week11A_symptom_it_explains": "Lower impostor flip and higher similarity would make helper-heavy fixes dangerous.",
            "evidence_required_from_our_audit": "R1 bit entropy/effective-rank falls or protected-space impostor similarity rises.",
            "possible_R1b_implication": "Fix code entropy/separation before any helper consideration.",
            "risk_why_not_directly_adopt": "This is a warning paper, not a training method.",
            "priority": "high",
            "source_url": "https://arxiv.org/abs/2003.04487",
        },
    ]
    _write_csv(RESULTS / "literature_triage_matrix.csv", rows)
    return rows


def _make_decision(
    resource: dict[str, Any],
    pair_rows: list[dict[str, Any]],
    false_summary: dict[str, Any],
    bit_summary: dict[str, dict[str, float]],
    geom_summary: dict[str, Any],
    block_summary: dict[str, Any],
    identity_summary: dict[str, Any],
    loss_summary: dict[str, Any],
) -> dict[str, Any]:
    week11a = _read_json(WEEK11A / "results/week11a_decision.json")
    r1_summary = _read_json(WEEK11A / "results/r1_cv_eval_summary.json")
    r0_metric = _metric_from_rows(pair_rows, "R0")
    r1_metric = _metric_from_rows(pair_rows, "R1")
    recompute_tolerance_pass = (
        abs(r0_metric["GAR"] - BASELINE_GAR) <= 1e-6
        and abs(r0_metric["FAR"] - BASELINE_FAR) <= 1e-6
        and abs(r1_metric["GAR"] - float(r1_summary["holdout_GAR"])) <= 1e-6
        and abs(r1_metric["FAR"] - float(r1_summary["holdout_FAR"])) <= 1e-6
    )
    far_explosion = bool(float(r1_summary["holdout_FAR"]) > BASELINE_FAR * 3.0)
    training_eval_mismatch = bool(
        float(r1_summary.get("holdout_genuine_flip_relative_reduction", 0.0)) >= 0.10
        and float(r1_summary["holdout_FAR"]) > BASELINE_FAR
        and block_summary["impostor_accept_rate_delta"] > 0.05
    )
    same_loss_overdominance = bool(
        loss_summary["L_same_relative_drop_mean"] > 0.70
        and float(r1_summary["holdout_FAR"]) > BASELINE_FAR
    )
    hard_negative_concentration = bool(
        false_summary["hard_negative_overlap_share"] >= 0.25
        or identity_summary["top5_false_accept_endpoint_share"] >= 0.50
    )
    bit_collapse = bool(
        bit_summary["R1"]["impostor_flip_mean"] < 0.45
        or bit_summary["R1"]["mean_abs_offdiag_correlation"] > bit_summary["R0"]["mean_abs_offdiag_correlation"] + 0.02
        or bit_summary["R1"]["effective_rank_proxy"] < bit_summary["R0"]["effective_rank_proxy"] * 0.90
    )
    a2_drift = bool(
        geom_summary["impostor_soft_hamming_delta_mean"] < -0.03
        or geom_summary["new_false_accept_soft_hamming_delta_mean"] < -0.05
        or geom_summary["new_false_accept_cosine_delta_mean"] > 0.05
    )
    block_mismatch = bool(
        block_summary["impostor_accept_rate_delta"] > 0.05
        or block_summary["impostor_score_mean_delta"] > 0.03
        or block_summary["impostor_score_q95_delta"] > 0.03
    )
    week10c_decision = _read_json(WEEK10C / "results/week10c_decision.json")
    source_shortcut = bool(
        week10c_decision.get("binary_source_auc", 0.0) and float(week10c_decision.get("binary_source_auc", 0.0)) > 0.80
    )
    fold_instability = bool(
        float(r1_summary.get("fold_GAR_std", 0.0)) > 0.03
        or float(r1_summary.get("fold_FAR_std", 0.0)) > 0.005
    )
    mode_flags = {
        "bit_collapse": bit_collapse,
        "hard_negative_concentration": hard_negative_concentration,
        "a2_geometry_drift": a2_drift,
        "block_level_mismatch": block_mismatch,
        "training_eval_objective_mismatch": training_eval_mismatch,
    }
    active_modes = [name for name, value in mode_flags.items() if value]
    dominant = "mixed" if len(active_modes) >= 2 else (active_modes[0] if active_modes else "mixed")
    allow_r1b = bool(bit_collapse or hard_negative_concentration or a2_drift or block_mismatch or training_eval_mismatch)
    allowed_changes: list[str] = []
    if hard_negative_concentration:
        allowed_changes.append("stronger L_imp or safer impostor sampling")
    if a2_drift:
        allowed_changes.append("pairwise A2 geometry preserve")
    if bit_collapse:
        allowed_changes.append("bit entropy / effective-rank regularization")
    if block_mismatch or training_eval_mismatch:
        allowed_changes.append("block-level FAR-aware surrogate")
    decision = {
        "phase": "week11b_r1_failure_attribution_audit",
        "execution_pass": bool(resource and recompute_tolerance_pass),
        "candidate_pass": False,
        "r1_signal_grade": "fail",
        "far_explosion_confirmed": far_explosion,
        "dominant_failure_mode": dominant,
        "active_failure_modes": active_modes,
        "training_eval_objective_mismatch": training_eval_mismatch,
        "same_loss_overdominance": same_loss_overdominance,
        "hard_negative_concentration": hard_negative_concentration,
        "bit_collapse_or_high_correlation": bit_collapse,
        "a2_geometry_drift": a2_drift,
        "block_level_mismatch": block_mismatch,
        "source_shortcut_amplification": source_shortcut,
        "fold_instability": fold_instability,
        "diagnostic_db1_final_used_for_decision": False,
        "literature_search_scope": "targeted_failure_mode_only",
        "allow_week11b_r2": False,
        "allow_week11b_r3_r4": False,
        "allow_r1b_design": allow_r1b,
        "r1b_allowed_scope": {
            "allowed": allow_r1b,
            "allowed_changes": allowed_changes,
            "forbidden_changes": [
                "R2/R3/R4",
                "teacher branch",
                "DB2",
                "DB1 final selection",
                "full RASH-KOST",
                "local ridge branch",
                "source consistency loss",
                "ranking auxiliary",
                "dynamic stored mask",
                "helper metadata",
            ],
        },
        "recommended_next_action": "R1_fix_plan" if allow_r1b else "paper_pack",
        "rebuild_path": "recomputed_score_block_ratio",
        "rebuild_metric_tolerance": 1e-6,
        "rebuild_identical_pair_counts_required": True,
        "rebuild_tolerance_pass": recompute_tolerance_pass,
        "rebuilt_R0_GAR": r0_metric["GAR"],
        "rebuilt_R0_FAR": r0_metric["FAR"],
        "rebuilt_R1_GAR": r1_metric["GAR"],
        "rebuilt_R1_FAR": r1_metric["FAR"],
        "week11a_R1_GAR": r1_summary.get("holdout_GAR"),
        "week11a_R1_FAR": r1_summary.get("holdout_FAR"),
        "week11a_allow_week11b_r2": week11a.get("allow_week11b_r2", False),
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
    }
    _write_json(RESULTS / "week11b_decision.json", decision)
    return decision


def _write_attribution_report(
    decision: dict[str, Any],
    false_summary: dict[str, Any],
    bit_summary: dict[str, dict[str, float]],
    geom_summary: dict[str, Any],
    block_summary: dict[str, Any],
    identity_summary: dict[str, Any],
    loss_summary: dict[str, Any],
) -> None:
    lines = [
        "# Week11B R1 Failure Attribution Report",
        "",
        "## Scope / Safety",
        "- training_run: False",
        f"- candidate_pass: {decision['candidate_pass']}",
        f"- r1_signal_grade: {decision['r1_signal_grade']}",
        f"- DB2_accessed: {decision['DB2_accessed']}",
        f"- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}",
        f"- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}",
        f"- diagnostic_db1_final_used_for_decision: {decision['diagnostic_db1_final_used_for_decision']}",
        f"- allow_week11b_r2: {decision['allow_week11b_r2']}",
        f"- allow_week11b_r3_r4: {decision['allow_week11b_r3_r4']}",
        "- no R2/R3/R4, teacher branch, helper metadata, or DB2 gate is unlocked.",
        "",
        "## Rebuild Sanity",
        f"- rebuilt R0 GAR/FAR: {_fmt(decision['rebuilt_R0_GAR'])} / {_fmt(decision['rebuilt_R0_FAR'])}",
        f"- rebuilt R1 GAR/FAR: {_fmt(decision['rebuilt_R1_GAR'])} / {_fmt(decision['rebuilt_R1_FAR'])}",
        f"- rebuild_tolerance_pass: {decision['rebuild_tolerance_pass']}",
        "",
        "## Failure Decision",
        f"- far_explosion_confirmed: {decision['far_explosion_confirmed']}",
        f"- dominant_failure_mode: {decision['dominant_failure_mode']}",
        f"- active_failure_modes: `{json.dumps(decision['active_failure_modes'])}`",
        f"- training_eval_objective_mismatch: {decision['training_eval_objective_mismatch']}",
        f"- same_loss_overdominance: {decision['same_loss_overdominance']}",
        f"- hard_negative_concentration: {decision['hard_negative_concentration']}",
        f"- bit_collapse_or_high_correlation: {decision['bit_collapse_or_high_correlation']}",
        f"- a2_geometry_drift: {decision['a2_geometry_drift']}",
        f"- block_level_mismatch: {decision['block_level_mismatch']}",
        f"- source_shortcut_amplification: {decision['source_shortcut_amplification']}",
        f"- fold_instability: {decision['fold_instability']}",
        "",
        "## Evidence Highlights",
        f"- R1 false accepts: {false_summary['r1_false_accept_count']}",
        f"- R0 reject -> R1 accept impostors: {false_summary['r0_reject_r1_accept_impostor_count']}",
        f"- Week10C hard-negative overlap share: {_fmt(false_summary['hard_negative_overlap_share'])}",
        f"- top5 false-accept endpoint share: {_fmt(identity_summary['top5_false_accept_endpoint_share'])}",
        f"- R0/R1 impostor flip mean: {_fmt(bit_summary['R0']['impostor_flip_mean'])} / {_fmt(bit_summary['R1']['impostor_flip_mean'])}",
        f"- R0/R1 bit corr mean abs offdiag: {_fmt(bit_summary['R0']['mean_abs_offdiag_correlation'])} / {_fmt(bit_summary['R1']['mean_abs_offdiag_correlation'])}",
        f"- R0/R1 effective rank proxy: {_fmt(bit_summary['R0']['effective_rank_proxy'])} / {_fmt(bit_summary['R1']['effective_rank_proxy'])}",
        f"- impostor block accept-rate delta: {_fmt(block_summary['impostor_accept_rate_delta'])}",
        f"- impostor block score mean delta: {_fmt(block_summary['impostor_score_mean_delta'])}",
        f"- new false-accept soft-Hamming delta: {_fmt(geom_summary['new_false_accept_soft_hamming_delta_mean'])}",
        f"- L_same relative drop mean: {_fmt(loss_summary['L_same_relative_drop_mean'])}",
        "",
        "## R1b Scope",
        f"- allow_r1b_design: {decision['allow_r1b_design']}",
        f"- allowed_changes: `{json.dumps(decision['r1b_allowed_scope']['allowed_changes'])}`",
        f"- forbidden_changes: `{json.dumps(decision['r1b_allowed_scope']['forbidden_changes'])}`",
        f"- recommended_next_action: {decision['recommended_next_action']}",
    ]
    path = REPORTS / "week11b_r1_failure_attribution_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_literature_report(rows: list[dict[str, Any]], decision: dict[str, Any]) -> None:
    lines = [
        "# Week11B Literature Triage Report",
        "",
        "## Scope",
        f"- literature_search_scope: {decision['literature_search_scope']}",
        "- This is targeted failure-mode triage, not a broad related-work survey.",
        "- Literature is supporting evidence only, not validation.",
        "",
    ]
    buckets = sorted(set(str(r["bucket"]) for r in rows))
    for bucket in buckets:
        lines.extend([f"## {bucket}", "", "| paper | evidence required | R1b implication | priority | source |", "| --- | --- | --- | --- | --- |"])
        for row in [r for r in rows if r["bucket"] == bucket]:
            lines.append(
                f"| {row['paper']} | {row['evidence_required_from_our_audit']} | {row['possible_R1b_implication']} | {row['priority']} | {row['source_url']} |"
            )
        lines.append("")
    path = REPORTS / "week11b_literature_triage_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    resource = _resource_audit()
    evidence = _rebuild_evidence()
    pair_rows = evidence["pair_rows"]
    _, false_summary = _false_accept_overlap(pair_rows)
    _, bit_summary = _bit_entropy_audit(evidence)
    _, geom_summary = _geometry_drift_audit(evidence, pair_rows)
    _, block_summary = _block_accept_audit(pair_rows)
    _, identity_summary = _identity_error_concentration(pair_rows)
    _, loss_summary = _training_loss_diagnostic()
    literature_rows = _literature_matrix()
    decision = _make_decision(
        resource,
        pair_rows,
        false_summary,
        bit_summary,
        geom_summary,
        block_summary,
        identity_summary,
        loss_summary,
    )
    _write_attribution_report(decision, false_summary, bit_summary, geom_summary, block_summary, identity_summary, loss_summary)
    _write_literature_report(literature_rows, decision)
    return decision


if __name__ == "__main__":
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))
