from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SOURCE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/dataset_adapter.py")
_SPEC = importlib.util.spec_from_file_location("stageB_refine_stageb_dataset_adapter", str(_SOURCE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Stage B dataset adapter from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

TRAIN_DIR = _MODULE.TRAIN_DIR
TEST_DIR = _MODULE.TEST_DIR
FingerprintPathDataset = _MODULE.FingerprintPathDataset
DatasetBundle = _MODULE.DatasetBundle
build_transform = _MODULE.build_transform
parse_user_id = _MODULE.parse_user_id
parse_order_id = _MODULE.parse_order_id
build_dataset_bundle = _MODULE.build_dataset_bundle
build_sequential_loader = _MODULE.build_sequential_loader
