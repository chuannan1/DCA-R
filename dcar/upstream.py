"""Verify the pinned external TaskAdapter dependency without importing it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def taskadapter_lock():
    return json.loads((ROOT / "taskadapter.lock.json").read_text(encoding="utf-8"))


def verify_taskadapter(directory: Path) -> Path:
    directory = Path(directory).resolve()
    for name, expected in taskadapter_lock()["files"].items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"missing TaskAdapter file: {path}; run python tools/fetch_taskadapter.py")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"TaskAdapter version mismatch: {path}; use the commit in taskadapter.lock.json")
    return directory
