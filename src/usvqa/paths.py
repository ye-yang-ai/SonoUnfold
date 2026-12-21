"""Cross-platform helpers for paths stored in benchmark metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def repository_path(repo_root: Path, stored_path: Any) -> Path:
    """Resolve a repository path stored with POSIX or legacy separators."""
    normalized = Path(str(stored_path).replace("\\", "/"))
    return normalized if normalized.is_absolute() else repo_root / normalized
