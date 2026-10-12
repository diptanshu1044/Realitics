"""
utils/serialization.py — JSON serialisation helpers.

Converts DetectionResult and nested evidence objects to JSON-safe
Python dicts, including numpy → Python type coercion.
"""

import json
import os
from typing import Any


def _to_serialisable(obj: Any) -> Any:
    """Recursively convert numpy scalars and arrays to native Python types."""
    try:
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass

    if isinstance(obj, dict):
        return {k: _to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serialisable(v) for v in obj]
    return obj


def save_json(data: dict, path: str, indent: int = 2) -> None:
    """Save a dict to a JSON file, creating parent directories as needed."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_serialisable(data), f, indent=indent, ensure_ascii=False)


def to_json_string(data: dict, indent: int = 2) -> str:
    """Serialise a dict to a JSON string."""
    return json.dumps(_to_serialisable(data), indent=indent, ensure_ascii=False)
