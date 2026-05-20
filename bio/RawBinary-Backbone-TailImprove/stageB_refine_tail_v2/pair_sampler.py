from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SOURCE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/pair_sampler.py")
_SPEC = importlib.util.spec_from_file_location("stageB_freezebn_v3_stageb_pair_sampler", str(_SOURCE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Stage B pair sampler from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

IdentityBatchSampler = _MODULE.IdentityBatchSampler
build_batch_triplets = _MODULE.build_batch_triplets
