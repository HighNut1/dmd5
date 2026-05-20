from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float32)
    return {
        "num": int(values.shape[0]),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p10": float(np.percentile(values, 10)),
        "p20": float(np.percentile(values, 20)),
        "p30": float(np.percentile(values, 30)),
        "p50": float(np.percentile(values, 50)),
        "max": float(np.max(values)),
    }


def build_selection(distances: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    total = int(distances.shape[0])
    if args.mode == "tail_only":
        threshold = float(np.percentile(distances, float(args.tail_percentile)))
        return np.flatnonzero(distances <= threshold).astype(np.int64, copy=False)

    if args.mode != "tail_weighted":
        raise ValueError(f"unknown mode: {args.mode}")

    chunks = [np.arange(total, dtype=np.int64)]
    if int(args.duplicate_p30) > 0:
        threshold = float(np.percentile(distances, 30.0))
        tail = np.flatnonzero(distances <= threshold).astype(np.int64, copy=False)
        chunks.extend([tail] * int(args.duplicate_p30))
    if int(args.duplicate_p20) > 0:
        threshold = float(np.percentile(distances, 20.0))
        tail = np.flatnonzero(distances <= threshold).astype(np.int64, copy=False)
        chunks.extend([tail] * int(args.duplicate_p20))
    if int(args.duplicate_p10) > 0:
        threshold = float(np.percentile(distances, 10.0))
        tail = np.flatnonzero(distances <= threshold).astype(np.int64, copy=False)
        chunks.extend([tail] * int(args.duplicate_p10))
    if int(args.duplicate_p05) > 0:
        threshold = float(np.percentile(distances, 5.0))
        tail = np.flatnonzero(distances <= threshold).astype(np.int64, copy=False)
        chunks.extend([tail] * int(args.duplicate_p05))
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tail-focused mined pair set by filtering or duplicating hard pairs.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("tail_only", "tail_weighted"), default="tail_weighted")
    parser.add_argument("--tail-percentile", type=float, default=50.0)
    parser.add_argument("--duplicate-p30", type=int, default=1)
    parser.add_argument("--duplicate-p20", type=int, default=1)
    parser.add_argument("--duplicate-p10", type=int, default=1)
    parser.add_argument("--duplicate-p05", type=int, default=0)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as data:
        distances = data["reference_distances"].astype(np.float32, copy=False)
        selection = build_selection(distances, args)
        payload: dict[str, np.ndarray] = {}
        total = int(distances.shape[0])
        for key in data.files:
            array = data[key]
            if array.shape[:1] == (total,):
                payload[key] = array[selection]
            else:
                payload[key] = array

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    selected_distances = payload["reference_distances"].astype(np.float32, copy=False)
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "mode": str(args.mode),
        "tail_percentile": float(args.tail_percentile),
        "duplicate_p30": int(args.duplicate_p30),
        "duplicate_p20": int(args.duplicate_p20),
        "duplicate_p10": int(args.duplicate_p10),
        "duplicate_p05": int(args.duplicate_p05),
        "input_distance": summarize(distances),
        "output_distance": summarize(selected_distances),
    }
    with open(args.output.with_suffix(".summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

