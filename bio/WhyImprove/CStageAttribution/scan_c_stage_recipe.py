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
RESULTS_DIR = EXPERIMENT_ROOT / "results"
SCAN_JSON = RESULTS_DIR / "c_stage_recipe_scan.json"
START_CHECKPOINT = BIO_ROOT / "checkpoints" / "best_hashing_model.pth"

SEARCH_ROOTS = [
    BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve",
    BIO_ROOT / "WhyImprove" / "PreE1Attribution",
    BIO_ROOT / "WhyImprove" / "E1E2Attribution",
    BIO_ROOT / "WhyImprove" / "ContinuationAttribution",
]

C_NAME = "v1_softsame_C_l050_g6to12_anchor05_short"
B_NAME = "v1_softsame_B_l030_g6to10_short"
D_NAME = "v1_softsame_D_l100_proto020_anchor025_g6to14_short"
D_CONT_NAME = "v1_softsame_D_continue_l080_proto020_g10to16_lr3e7"
E1_NAME = "v1_softsame_E1_l090_proto025_anchor015_g14to20_lr2e7"
E2_NAME = "v1_softsame_E2_l080_proto030_anchor010_g18to24_lr15e8"
E3_NAME = "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
MINED_NAME = "protocol_hard_pairs_G768_p2_s8_top24.npz"

KEYWORDS = [
    C_NAME,
    "v1_softsame_B",
    "v1_softsame_A",
    "C_l050",
    "g6to12",
    "anchor05",
    "source_checkpoint",
    "start_checkpoint",
    "history.json",
    "history.csv",
    "test_embeddings.npz",
    "train_embeddings.npz",
    "raw_embedding_report.json",
    "best.pth",
    "last.pth",
    "softsame",
    "soft_same",
    "anchor",
    "proto",
    "prototype",
    "hardmine",
    "protocol_hardmine",
    "protocol_hard",
    "gamma",
    "lr",
]


def assert_inside_experiment(path: Path) -> None:
    resolved = Path(path).resolve()
    root = EXPERIMENT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside CStageAttribution: {resolved}")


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
    files: list[Path] = []
    for root in SEARCH_ROOTS:
        if root.exists():
            files.extend(path for path in root.rglob("*") if path.is_file())
    return sorted(files)


def find_by_name(files: list[Path], needle: str, suffix: str | None = None) -> list[Path]:
    out = [path for path in files if needle in str(path)]
    if suffix is not None:
        out = [path for path in out if path.name.endswith(suffix)]
    return sorted(out)


def prefer_v2(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    for path in paths:
        if "chaotic_system_cui_3_v2_KC-NCT-improve" in str(path):
            return path
    return paths[0]


def find_by_basename(files: list[Path], basename: str) -> Path | None:
    for path in files:
        if path.name == basename:
            return path
    return None


def recipe_name_from_checkpoint(path_str: str | None) -> str | None:
    if not path_str:
        return None
    name = Path(str(path_str)).name
    for suffix in ("_best.pth", "_last.pth", ".pth"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(str(path_str)).parent.name or None


def resolve_allowed_path(files: list[Path], configured_path: str | None) -> str | None:
    if not configured_path:
        return None
    path = Path(str(configured_path))
    if path.is_absolute() and path.exists():
        resolved = path.resolve()
        for root in SEARCH_ROOTS:
            if root.exists() and (resolved == root.resolve() or root.resolve() in resolved.parents):
                return str(path)
    match = find_by_basename(files, path.name)
    return str(match) if match is not None else None


def same_path(a: str | None, b: Path) -> bool:
    if not a:
        return False
    try:
        return Path(a).resolve() == b.resolve()
    except Exception:
        return Path(a).name == b.name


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


def keyword_hits(files: list[Path], limit: int = 25) -> dict[str, list[str]]:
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


def extract_recipe(name: str | None, files: list[Path]) -> dict[str, Any]:
    if not name:
        return {"name": None, "checkpoint_found": False, "config": {}}
    checkpoint = prefer_v2(find_by_name(files, name, "_best.pth"))
    last_checkpoint = prefer_v2(find_by_name(files, name, "_last.pth"))
    history_json = prefer_v2(find_by_name(files, name, "_history.json"))
    history_csv = prefer_v2(find_by_name(files, name, "_history.csv"))
    embedding = prefer_v2(find_by_name(files, name + "/test_embeddings.npz"))
    train_embedding = prefer_v2(find_by_name(files, name + "/train_embeddings.npz"))
    raw_report = prefer_v2(find_by_name(files, name + "/raw_embedding_report.json"))
    report_10seed = prefer_v2(find_by_name(files, name + "_G768_p2_10seed.json"))

    payload = load_json(history_json)
    config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
    source_checkpoint = resolve_allowed_path(files, config.get("source_checkpoint"))
    source_name = recipe_name_from_checkpoint(source_checkpoint or config.get("source_checkpoint"))
    source_embedding = prefer_v2(find_by_name(files, f"{source_name}/test_embeddings.npz")) if source_name else None
    mined_pairs = resolve_allowed_path(files, config.get("mined_pairs"))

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
        "source_checkpoint_resolved_allowed": source_checkpoint,
        "source_name": source_name,
        "source_embedding": str(source_embedding) if source_embedding else None,
        "uses_softsame": float(config.get("lambda_soft_same", 0.0) or 0.0) > 0.0,
        "uses_proto": float(config.get("lambda_soft_proto_same", 0.0) or 0.0) > 0.0,
        "uses_anchor": float(config.get("lambda_anchor", 0.0) or 0.0) > 0.0,
        "uses_protocol_hardmine": bool(
            float(config.get("lambda_protocol_hard", 0.0) or 0.0) > 0.0
            or float(config.get("lambda_protocol_pair_anchor", 0.0) or 0.0) > 0.0
        ),
        "mined_pairs_from_history": config.get("mined_pairs"),
        "mined_pairs_resolved_allowed": mined_pairs,
        "lambda_soft_same": config.get("lambda_soft_same"),
        "lambda_soft_proto_same": config.get("lambda_soft_proto_same"),
        "lambda_anchor": config.get("lambda_anchor"),
        "lambda_protocol_hard": config.get("lambda_protocol_hard"),
        "lambda_protocol_pair_anchor": config.get("lambda_protocol_pair_anchor"),
        "gamma_start": config.get("soft_same_gamma_start"),
        "gamma_end": config.get("soft_same_gamma_end"),
        "gamma_schedule": "linear" if config.get("soft_same_gamma_start") != config.get("soft_same_gamma_end") else "fixed",
        "lr": config.get("learning_rate"),
        "epochs": config.get("epochs"),
        "batch_size": config.get("batch_size"),
        "protocol_batch_size": config.get("protocol_batch_size"),
        "max_train_samples": config.get("max_train_samples"),
        "best_loss": payload.get("best_loss"),
        "final_loss": payload.get("history", [])[-1].get("loss") if isinstance(payload.get("history"), list) and payload.get("history") else None,
        "last_history_row": payload.get("history", [])[-1] if isinstance(payload.get("history"), list) and payload.get("history") else None,
        "raw_embedding_report": str(raw_report) if raw_report else None,
        "historical_raw_embedding_metrics": metric_excerpt(raw_report),
        "historical_ctm_report_10seed": str(report_10seed) if report_10seed else None,
    }


def scan_c_stage_recipe(write: bool = True) -> dict[str, Any]:
    files = iter_files()
    c = extract_recipe(C_NAME, files)
    c_source_name = c.get("source_name")
    c_source = extract_recipe(c_source_name, files)
    b = extract_recipe(B_NAME, files)
    d = extract_recipe(D_NAME, files)
    d_continue = extract_recipe(D_CONT_NAME, files)
    e1 = extract_recipe(E1_NAME, files)
    e2 = extract_recipe(E2_NAME, files)
    e3 = extract_recipe(E3_NAME, files)
    mined_pairs = prefer_v2(find_by_name(files, MINED_NAME))
    mined_summary = None
    if mined_pairs is not None:
        summary_candidates = [
            Path(str(mined_pairs) + ".summary.json"),
            mined_pairs.with_suffix(mined_pairs.suffix + ".summary.json"),
        ]
        mined_summary = next((path for path in summary_candidates if path.exists()), None)

    c_source_checkpoint = c.get("source_checkpoint_resolved_allowed")
    c_source_is_old_best = same_path(c_source_checkpoint, START_CHECKPOINT)
    source_name_low = str(c_source_name or "").lower()
    c_source_is_b_or_a = ("softsame_b" in source_name_low) or ("softsame_a" in source_name_low)
    c_source_found = c_source_checkpoint is not None
    scan_failure = not c.get("checkpoint_found") or not c_source_found

    report = {
        "mode": "c_stage_attribution_recipe_scan",
        "searched_roots": [str(root) for root in SEARCH_ROOTS],
        "target_names": {
            "C": C_NAME,
            "B": B_NAME,
            "D": D_NAME,
            "D_continue": D_CONT_NAME,
            "E1": E1_NAME,
            "E2": E2_NAME,
            "E3": E3_NAME,
        },
        "keyword_hits": keyword_hits(files),
        "historical_C_checkpoint": c.get("checkpoint"),
        "historical_C_embedding": c.get("embedding"),
        "historical_C_history": c.get("history"),
        "historical_C_config": c.get("config", {}),
        "historical_C_checkpoint_found": c.get("checkpoint_found", False),
        "historical_C_source_checkpoint": c.get("source_checkpoint_from_history"),
        "historical_C_source_checkpoint_resolved_allowed": c_source_checkpoint,
        "historical_C_source_checkpoint_found": c_source_found,
        "historical_C_source_name": c_source_name,
        "historical_C_source_embedding": c.get("source_embedding"),
        "historical_C_source_is_old_best": c_source_is_old_best,
        "historical_C_source_is_B_or_A": c_source_is_b_or_a,
        "historical_C_source_is_other_continuation": bool(c_source_found and not c_source_is_old_best and not c_source_is_b_or_a),
        "historical_C_source_checkpoint_entry": c_source,
        "historical_C_source_config": c_source.get("config", {}),
        "historical_C_source_history": c_source.get("history"),
        "historical_C_source_own_source_checkpoint": c_source.get("source_checkpoint_from_history"),
        "historical_C_source_own_source_checkpoint_resolved_allowed": c_source.get("source_checkpoint_resolved_allowed"),
        "historical_B_checkpoint": b.get("checkpoint"),
        "historical_B_embedding": b.get("embedding"),
        "historical_B_history": b.get("history"),
        "historical_B_config": b.get("config", {}),
        "historical_D_checkpoint": d.get("checkpoint"),
        "historical_D_embedding": d.get("embedding"),
        "historical_D_history": d.get("history"),
        "historical_D_config": d.get("config", {}),
        "historical_D_continue_checkpoint": d_continue.get("checkpoint"),
        "historical_D_continue_embedding": d_continue.get("embedding"),
        "historical_D_continue_history": d_continue.get("history"),
        "historical_D_continue_config": d_continue.get("config", {}),
        "historical_E1_checkpoint": e1.get("checkpoint"),
        "historical_E1_embedding": e1.get("embedding"),
        "historical_E2_checkpoint": e2.get("checkpoint"),
        "historical_E2_embedding": e2.get("embedding"),
        "historical_E3_checkpoint": e3.get("checkpoint"),
        "historical_E3_embedding": e3.get("embedding"),
        "C": c,
        "C_source": c_source,
        "B": b,
        "D": d,
        "D_continue": d_continue,
        "E1": e1,
        "E2": e2,
        "E3": e3,
        "C_uses_softsame": c.get("uses_softsame"),
        "C_lambda_soft_same": c.get("lambda_soft_same"),
        "C_uses_proto": c.get("uses_proto"),
        "C_lambda_soft_proto_same": c.get("lambda_soft_proto_same"),
        "C_uses_anchor": c.get("uses_anchor"),
        "C_lambda_anchor": c.get("lambda_anchor"),
        "C_uses_protocol_hardmine": c.get("uses_protocol_hardmine"),
        "C_lambda_protocol_hard": c.get("lambda_protocol_hard"),
        "C_lambda_protocol_pair_anchor": c.get("lambda_protocol_pair_anchor"),
        "C_hardmine_pairs": c.get("mined_pairs_resolved_allowed"),
        "C_gamma_start": c.get("gamma_start"),
        "C_gamma_end": c.get("gamma_end"),
        "C_gamma_schedule": c.get("gamma_schedule"),
        "C_lr": c.get("lr"),
        "C_epochs": c.get("epochs"),
        "C_batch_size": c.get("batch_size"),
        "C_max_train_samples": c.get("max_train_samples"),
        "C_historical_final_loss": c.get("final_loss"),
        "C_historical_final_metrics": c.get("historical_raw_embedding_metrics"),
        "protocol_hard_pairs": str(mined_pairs) if mined_pairs else None,
        "protocol_hard_pairs_summary": str(mined_summary) if mined_summary else None,
        "protocol_hard_pairs_summary_payload": load_json(mined_summary),
        "scan_failure": scan_failure,
        "scan_diagnostics": [] if not scan_failure else [
            "historical C checkpoint or true source checkpoint was not found; training matrix should not run.",
        ],
    }
    if write:
        save_json(report, SCAN_JSON)
    return report


def main() -> None:
    report = scan_c_stage_recipe(write=True)
    print(f"c_stage_recipe_scan: {SCAN_JSON}")
    print(f"historical_C_checkpoint: {report.get('historical_C_checkpoint')}")
    print(f"C true source checkpoint: {report.get('historical_C_source_checkpoint_resolved_allowed')}")
    print(f"C true source name: {report.get('historical_C_source_name')}")
    print(f"C source is old best: {report.get('historical_C_source_is_old_best')}")
    print(f"C source own source: {report.get('historical_C_source_own_source_checkpoint_resolved_allowed')}")


if __name__ == "__main__":
    main()
