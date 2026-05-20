"""Resource loading helpers for CTM-Aware Joint Binary Retrain v2.

The main runner owns execution; this module is kept importable for audits and py_compile.
"""
from pathlib import Path
import json


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def existing(paths):
    return {str(path): Path(path).exists() for path in paths}
