from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]


def merge_pair_sets(inputs: list[Path], output: Path) -> None:
    if len(inputs) < 2:
        raise ValueError("at least two input pair sets are required")

    loaded = []
    for path in inputs:
        if not Path(path).exists():
            raise FileNotFoundError(path)
        loaded.append(np.load(Path(path), allow_pickle=False))

    try:
        common_keys = set(loaded[0].files)
        for data in loaded[1:]:
            common_keys &= set(data.files)
        if not common_keys:
            raise ValueError("input files have no common arrays")

        counts = [int(data["reference_distances"].shape[0]) for data in loaded]
        payload: dict[str, np.ndarray] = {}
        for key in sorted(common_keys):
            arrays = [data[key] for data in loaded]
            if arrays[0].shape[:1] == (counts[0],):
                payload[key] = np.concatenate(arrays, axis=0)
            else:
                payload[key] = arrays[0]

        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **payload)
    finally:
        for data in loaded:
            data.close()

    with np.load(output, allow_pickle=False) as merged:
        distances = merged["reference_distances"].astype(np.float32, copy=False)
        print(f"output={output}")
        print(f"num_pairs={distances.shape[0]}")
        print(f"distance_mean={float(np.mean(distances)):.6f}")
        print(f"distance_min={float(np.min(distances)):.6f}")
        print(f"distance_p05={float(np.percentile(distances, 5)):.6f}")
        print(f"distance_median={float(np.median(distances)):.6f}")
        print(f"distance_max={float(np.max(distances)):.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge mined protocol-hard pair npz files.")
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_pair_sets(inputs=list(args.input), output=Path(args.output))


if __name__ == "__main__":
    main()

