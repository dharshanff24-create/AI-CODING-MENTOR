"""Thread-safe JSON persistence helpers."""

import json
from pathlib import Path
import threading
from typing import Any

_FILE_LOCK = threading.RLock()


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON from disk safely, returning default if file is missing."""
    with _FILE_LOCK:
        if not path.exists():
            return default
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)


def write_json(path: Path, data: Any) -> None:
    """Atomically write JSON data to disk with UTF-8 encoding."""
    with _FILE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        tmp_path.replace(path)
