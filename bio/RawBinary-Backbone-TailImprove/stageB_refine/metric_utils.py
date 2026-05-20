from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SOURCE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/metric_utils.py")
_SPEC = importlib.util.spec_from_file_location("stageB_refine_stageb_metric_utils", str(_SOURCE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Stage B metric utils from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

LoadedEmbeddingSplit = _MODULE.LoadedEmbeddingSplit
load_embedding_npz = _MODULE.load_embedding_npz
hard_sign_binary = _MODULE.hard_sign_binary
summarize_array = _MODULE.summarize_array
compute_roc_eer_threshold = _MODULE.compute_roc_eer_threshold
grouped_indices = _MODULE.grouped_indices
build_frozen_eval_pairs = _MODULE.build_frozen_eval_pairs
build_all_pairs = _MODULE.build_all_pairs
pairwise_hamming_distances = _MODULE.pairwise_hamming_distances
summarize_distance_metrics = _MODULE.summarize_distance_metrics
evaluate_pair_pack = _MODULE.evaluate_pair_pack
compute_exact_per_bit_quality = _MODULE.compute_exact_per_bit_quality
sha256_file = _MODULE.sha256_file
