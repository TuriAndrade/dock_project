import json
from pathlib import Path

from .config import (
    CUTOFFS,
    DECISION_TIME,
    MAX_CONFIRMATION_DELAY,
    PREDICTION_HORIZON,
)


def save_json(path, data):
    """Write JSON atomically, creating parent directories if necessary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def file_signature(path):
    """Return file metadata for artifact validation."""
    path = Path(path).resolve()
    stat = path.stat()

    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def eligible_cutoffs() -> list[int]:
    cutoffs = sorted(
        c
        for c in CUTOFFS
        if c + PREDICTION_HORIZON + MAX_CONFIRMATION_DELAY <= DECISION_TIME
    )

    if len(cutoffs) < 2:
        raise ValueError("At least two eligible cutoffs are required.")

    return cutoffs
