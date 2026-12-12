"""Small schema checks shared by workflow compilers."""

from typing import Any


def _section(obj: Any, path: str, required: str, optional: str = "") -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must be a mapping")
    missing = set(required.split()) - obj.keys()
    allowed = (required + " " + optional).split()
    if missing:
        raise ValueError(f"{path} requires {', '.join(sorted(missing))}")
    if any(k not in allowed for k in obj):
        raise ValueError(f"Unknown field in {path}. Allowed fields: {', '.join(allowed)}")


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty string at {path}")
    return value
