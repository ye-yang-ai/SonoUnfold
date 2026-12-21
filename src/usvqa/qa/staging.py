"""Resolve an explicit isolated output path for generators that create media."""
from pathlib import Path


def require_staging_asset_root(repo_root: Path, asset_root: Path | None) -> Path:
    """Return a repo-relative path below outputs without creating any files."""
    if asset_root is None:
        raise ValueError("An explicit isolated asset_root below outputs/ is required")
    root = repo_root.resolve()
    destination = (root / asset_root).resolve()
    outputs = (root / "outputs").resolve()
    if not outputs.is_relative_to(root) or destination == outputs or not destination.is_relative_to(outputs):
        raise ValueError("asset_root must be a distinct directory below the repository outputs/")
    return destination.relative_to(root)
