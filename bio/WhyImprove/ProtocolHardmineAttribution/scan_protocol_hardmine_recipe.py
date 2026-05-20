from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


EXPERIMENT_ROOT = Path(__file__).resolve().parent
BIO_ROOT = EXPERIMENT_ROOT.parents[1]
REPO_ROOT = BIO_ROOT.parent
RESULTS_DIR = EXPERIMENT_ROOT / "results"
SCAN_JSON = RESULTS_DIR / "protocol_hardmine_recipe_scan.json"
START_CHECKPOINT = BIO_ROOT / "checkpoints" / "best_hashing_model.pth"

V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_PROTOCOL_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1"

SEARCH_ROOTS = [
    V2_ROOT,
    BIO_ROOT / "WhyImprove" / "CStageAttribution",
    BIO_ROOT / "WhyImprove" / "PreE1Attribution",
]

RESOLVE_ROOTS = [
    V2_ROOT,
    V1_PROTOCOL_ROOT,
    V1_ROOT,
    BIO_ROOT / "WhyImprove" / "CStageAttribution",
    BIO_ROOT / "WhyImprove" / "PreE1Attribution",
    BIO_ROOT / "checkpoints",
]

ITER2_NAME = "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
APLUS_NAME = "v1_protocol_hardmine_Aplus_iter3mix_continue_lr5e7"
C_NAME = "v1_softsame_C_l050_g6to12_anchor05_short"
E3_NAME = "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
ROUND1_NAME = "v1_protocol_hardmine_te_l020_m030_pa05_pb8"
STANDARD_PAIRS = "protocol_hard_pairs_G768_p2_s8_top24.npz"

KEYWORDS = [
    ITER2_NAME,
    APLUS_NAME,
    "iter2_mix",
    "Aplus",
    "iter3mix",
    "protocol_hardmine",
    "protocol-hardmine",
    "hard_pairs",
    "hardmine_pairs",
    STANDARD_PAIRS,
    "pair_anchor",
    "pa05",
    "pb8",
    "te_l020",
    "m030",
    "lr1e6",
    "lr5e7",
    "history.json",
    "history.csv",
    "config.json",
    "test_embeddings.npz",
    "train_embeddings.npz",
    "best.pth",
    "last.pth",
    "source_checkpoint",
    "start_checkpoint",
]


def assert_inside_experiment(path: Path) -> None:
    resolved = Path(path).resolve()
    root = EXPERIMENT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside ProtocolHardmineAttribution: {resolved}")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: Path) -> None:
    assert_inside_experiment(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(obj), handle, ensure_ascii=False, indent=2)


def load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {"value": payload}
    except Exception as exc:
        return {"_load_error": f"{type(exc).__name__}: {exc}"}


def iter_files() -> list[Path]:
    roots = list(dict.fromkeys([*SEARCH_ROOTS, *[root for root in RESOLVE_ROOTS if root.exists()]]))
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(path for path in root.rglob("*") if path.is_file())
    return sorted(set(files))


def find_by_name(files: list[Path], needle: str, suffix: str | None = None) -> list[Path]:
    out = [path for path in files if needle in str(path)]
    if suffix is not None:
        out = [path for path in out if path.name.endswith(suffix)]
    return sorted(out)


def prefer(paths: list[Path], name: str | None = None) -> Path | None:
    if not paths:
        return None
    if name:
        for path in paths:
            if str(path).startswith(str(V2_ROOT)) and name in str(path):
                return path
        for path in paths:
            if str(path).startswith(str(V1_PROTOCOL_ROOT)) and name in str(path):
                return path
    for path in paths:
        if str(path).startswith(str(V2_ROOT)):
            return path
    return paths[0]


def recipe_name_from_checkpoint(path_str: str | None) -> str | None:
    if not path_str:
        return None
    name = Path(str(path_str)).name
    for suffix in ("_best.pth", "_last.pth", ".pth"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(str(path_str)).parent.name or None


def path_candidates(configured_path: str | None) -> list[Path]:
    if not configured_path:
        return []
    raw = Path(str(configured_path))
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend([REPO_ROOT / raw, BIO_ROOT / raw])
    return candidates


def resolve_path(files: list[Path], configured_path: str | None) -> str | None:
    for candidate in path_candidates(configured_path):
        if candidate.exists():
            return str(candidate.resolve())
    if configured_path:
        basename = Path(str(configured_path)).name
        for path in files:
            if path.name == basename:
                return str(path)
    return None


def find_embedding_for_recipe(files: list[Path], name: str | None) -> Path | None:
    if not name:
        return None
    return prefer(find_by_name(files, f"results/embeddings/{name}/test_embeddings.npz"), name)


def metric_excerpt(path: Path | None) -> dict[str, Any]:
    payload = load_json(path)
    raw_hamming = payload.get("raw_hamming", {}) if isinstance(payload.get("raw_hamming"), dict) else {}
    same_key = payload.get("same_key", {}) if isinstance(payload.get("same_key"), dict) else {}
    return {
        "path": str(path) if path else None,
        "raw_eer": payload.get("raw_eer"),
        "raw_hamming_eer": payload.get("raw_hamming_eer"),
        "raw_hamming_positive_mean": raw_hamming.get("positive", {}).get("mean") if isinstance(raw_hamming.get("positive"), dict) else None,
        "raw_hamming_impostor_mean": raw_hamming.get("impostor", {}).get("mean") if isinstance(raw_hamming.get("impostor"), dict) else None,
        "normalized_eer": same_key.get("eer"),
    }


def keyword_hits(files: list[Path], limit: int = 30) -> dict[str, list[str]]:
    suffixes = {".py", ".json", ".csv", ".md", ".txt", ".yaml", ".yml"}
    out: dict[str, list[str]] = {}
    for keyword in KEYWORDS:
        hits: list[str] = []
        low = keyword.lower()
        for path in files:
            if low in str(path).lower():
                hits.append(str(path))
                if len(hits) >= limit:
                    break
        if len(hits) < limit:
            for path in files:
                if path.suffix.lower() not in suffixes or str(path) in hits:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if low in text.lower():
                    hits.append(str(path))
                    if len(hits) >= limit:
                        break
        out[keyword] = hits
    return out


def mined_pair_type(path_str: str | None) -> str:
    name = Path(str(path_str)).name if path_str else ""
    if "mix_r1_iter2_iter3" in name:
        return "mixed_round1_iter2_iter3"
    if "mix_round1_iter2_sameprefix" in name:
        return "mixed_round1_iter2_sameprefix"
    if "mix" in name:
        return "mixed"
    if name:
        return "single_source"
    return "none"


def extract_recipe(name: str | None, files: list[Path]) -> dict[str, Any]:
    if not name:
        return {"name": None, "checkpoint_found": False, "config": {}}
    checkpoint = prefer(find_by_name(files, name, "_best.pth"), name)
    last_checkpoint = prefer(find_by_name(files, name, "_last.pth"), name)
    history_json = prefer(find_by_name(files, name, "_history.json"), name)
    history_csv = prefer(find_by_name(files, name, "_history.csv"), name)
    embedding = find_embedding_for_recipe(files, name)
    train_embedding = prefer(find_by_name(files, f"results/embeddings/{name}/train_embeddings.npz"), name)
    raw_report = prefer(find_by_name(files, f"results/embeddings/{name}/raw_embedding_report.json"), name)
    report_10seed = prefer(find_by_name(files, f"{name}_G768_p2_10seed.json"), name)

    payload = load_json(history_json)
    config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
    source_checkpoint = resolve_path(files, config.get("source_checkpoint"))
    source_name = recipe_name_from_checkpoint(source_checkpoint or config.get("source_checkpoint"))
    source_embedding = find_embedding_for_recipe(files, source_name)
    mined_pairs = resolve_path(files, config.get("mined_pairs"))

    return {
        "name": name,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_found": checkpoint is not None,
        "last_checkpoint": str(last_checkpoint) if last_checkpoint else None,
        "embedding": str(embedding) if embedding else None,
        "train_embedding": str(train_embedding) if train_embedding else None,
        "history": str(history_json) if history_json else None,
        "history_csv": str(history_csv) if history_csv else None,
        "config": config,
        "source_checkpoint_from_history": config.get("source_checkpoint"),
        "source_checkpoint_resolved": source_checkpoint,
        "source_checkpoint_found": source_checkpoint is not None,
        "source_name": source_name,
        "source_embedding": str(source_embedding) if source_embedding else None,
        "mined_pairs_from_history": config.get("mined_pairs"),
        "mined_pairs_resolved": mined_pairs,
        "mined_pair_type": mined_pair_type(mined_pairs or config.get("mined_pairs")),
        "uses_mixed_pairs": "mixed" in mined_pair_type(mined_pairs or config.get("mined_pairs")),
        "uses_protocol_hardmine": bool(
            float(config.get("lambda_protocol_hard", 0.0) or 0.0) > 0.0
            or float(config.get("lambda_protocol_pair_anchor", 0.0) or 0.0) > 0.0
        ),
        "uses_pair_anchor": float(config.get("lambda_protocol_pair_anchor", 0.0) or 0.0) > 0.0,
        "uses_softsame": float(config.get("lambda_soft_same", 0.0) or 0.0) > 0.0,
        "uses_proto": float(config.get("lambda_soft_proto_same", 0.0) or 0.0) > 0.0,
        "uses_anchor": float(config.get("lambda_anchor", 0.0) or 0.0) > 0.0,
        "lambda_protocol_hard": config.get("lambda_protocol_hard"),
        "lambda_protocol_pair_anchor": config.get("lambda_protocol_pair_anchor"),
        "lambda_soft_same": config.get("lambda_soft_same"),
        "lambda_soft_proto_same": config.get("lambda_soft_proto_same"),
        "lambda_anchor": config.get("lambda_anchor"),
        "gamma_start": config.get("soft_same_gamma_start"),
        "gamma_end": config.get("soft_same_gamma_end"),
        "gamma_schedule": "linear" if config.get("soft_same_gamma_start") != config.get("soft_same_gamma_end") else "fixed",
        "lr": config.get("learning_rate"),
        "epochs": config.get("epochs"),
        "batch_size": config.get("batch_size"),
        "protocol_batch_size": config.get("protocol_batch_size"),
        "max_train_samples": config.get("max_train_samples"),
        "seed": config.get("seed"),
        "best_loss": payload.get("best_loss"),
        "final_loss": payload.get("history", [])[-1].get("loss") if isinstance(payload.get("history"), list) and payload.get("history") else None,
        "last_history_row": payload.get("history", [])[-1] if isinstance(payload.get("history"), list) and payload.get("history") else None,
        "raw_embedding_report": str(raw_report) if raw_report else None,
        "historical_raw_embedding_metrics": metric_excerpt(raw_report),
        "historical_ctm_report_10seed": str(report_10seed) if report_10seed else None,
    }


def scan_protocol_hardmine_recipe(write: bool = True) -> dict[str, Any]:
    files = iter_files()
    iter2 = extract_recipe(ITER2_NAME, files)
    aplus = extract_recipe(APLUS_NAME, files)
    iter2_source = extract_recipe(iter2.get("source_name"), files)
    aplus_source = extract_recipe(aplus.get("source_name"), files)
    c = extract_recipe(C_NAME, files)
    e3 = extract_recipe(E3_NAME, files)
    round1 = extract_recipe(ROUND1_NAME, files)
    standard_pairs = prefer(find_by_name(files, STANDARD_PAIRS), STANDARD_PAIRS)

    scan_failure = not iter2.get("checkpoint_found") or not aplus.get("checkpoint_found")
    report = {
        "mode": "protocol_hardmine_attribution_recipe_scan",
        "searched_roots": [str(root) for root in SEARCH_ROOTS],
        "resolve_roots": [str(root) for root in RESOLVE_ROOTS],
        "target_names": {
            "iter2": ITER2_NAME,
            "Aplus": APLUS_NAME,
            "C": C_NAME,
            "E3": E3_NAME,
            "round1_source": ROUND1_NAME,
        },
        "keyword_hits": keyword_hits(files),
        "historical_iter2_checkpoint": iter2.get("checkpoint"),
        "historical_iter2_embedding": iter2.get("embedding"),
        "historical_iter2_source_checkpoint": iter2.get("source_checkpoint_from_history"),
        "historical_iter2_source_checkpoint_resolved": iter2.get("source_checkpoint_resolved"),
        "historical_iter2_source_checkpoint_found": iter2.get("source_checkpoint_found"),
        "historical_iter2_source_embedding": iter2.get("source_embedding"),
        "historical_iter2_config": iter2.get("config", {}),
        "historical_iter2_history": iter2.get("history"),
        "historical_Aplus_checkpoint": aplus.get("checkpoint"),
        "historical_Aplus_embedding": aplus.get("embedding"),
        "historical_Aplus_source_checkpoint": aplus.get("source_checkpoint_from_history"),
        "historical_Aplus_source_checkpoint_resolved": aplus.get("source_checkpoint_resolved"),
        "historical_Aplus_source_checkpoint_found": aplus.get("source_checkpoint_found"),
        "historical_Aplus_source_embedding": aplus.get("source_embedding"),
        "historical_Aplus_config": aplus.get("config", {}),
        "historical_Aplus_history": aplus.get("history"),
        "hardmine_pairs_standard": str(standard_pairs) if standard_pairs else None,
        "iter2_hardmine_pairs": iter2.get("mined_pairs_resolved"),
        "Aplus_hardmine_pairs": aplus.get("mined_pairs_resolved"),
        "iter2_mined_pair_type": iter2.get("mined_pair_type"),
        "Aplus_mined_pair_type": aplus.get("mined_pair_type"),
        "iter2_uses_mixed_pairs": iter2.get("uses_mixed_pairs"),
        "Aplus_uses_mixed_pairs": aplus.get("uses_mixed_pairs"),
        "iter2_lambda_protocol_hard": iter2.get("lambda_protocol_hard"),
        "iter2_lambda_protocol_pair_anchor": iter2.get("lambda_protocol_pair_anchor"),
        "Aplus_lambda_protocol_hard": aplus.get("lambda_protocol_hard"),
        "Aplus_lambda_protocol_pair_anchor": aplus.get("lambda_protocol_pair_anchor"),
        "iter2": iter2,
        "iter2_source": iter2_source,
        "Aplus": aplus,
        "Aplus_source": aplus_source,
        "round1_source": round1,
        "C": c,
        "E3": e3,
        "historical_C_checkpoint": c.get("checkpoint"),
        "historical_C_embedding": c.get("embedding"),
        "historical_E3_checkpoint": e3.get("checkpoint"),
        "historical_E3_embedding": e3.get("embedding"),
        "scan_failure": scan_failure,
        "scan_diagnostics": [] if not scan_failure else [
            "historical iter2 or Aplus checkpoint was not found; training matrix should not run.",
        ],
    }
    if write:
        save_json(report, SCAN_JSON)
    return report


def main() -> None:
    report = scan_protocol_hardmine_recipe(write=True)
    print(f"protocol_hardmine_recipe_scan: {SCAN_JSON}")
    print(f"iter2 checkpoint: {report.get('historical_iter2_checkpoint')}")
    print(f"iter2 source: {report.get('historical_iter2_source_checkpoint_resolved')}")
    print(f"Aplus checkpoint: {report.get('historical_Aplus_checkpoint')}")
    print(f"Aplus source: {report.get('historical_Aplus_source_checkpoint_resolved')}")
    print(f"iter2 pairs: {report.get('iter2_hardmine_pairs')}")
    print(f"Aplus pairs: {report.get('Aplus_hardmine_pairs')}")


if __name__ == "__main__":
    main()
