from __future__ import annotations

def matplotlib_available():
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False
