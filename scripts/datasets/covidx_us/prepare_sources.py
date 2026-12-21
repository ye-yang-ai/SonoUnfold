"""Publish byte-identical COVIDx-US source metadata under data/sources."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

from common import DATASET_ID, DEFAULT_REPO_ROOT, MigrationError, PUBLIC_SOURCE_ROOT, SOURCE_ROOT, atomic_write_json, sha256_file


def _copy_immutable(source: Path, destination: Path) -> None:
    digest = sha256_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or sha256_file(destination) != digest:
            raise MigrationError(f"Refusing to overwrite changed source: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != digest:
            raise MigrationError(f"Source copy verification failed: {source}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    original_root = repo_root / SOURCE_ROOT
    public_root = repo_root / PUBLIC_SOURCE_ROOT
    files: list[dict[str, str]] = []
    candidates = [
        original_root / "README.md",
        original_root / "LICENSE",
        original_root / "missing_files.csv",
        original_root / "download_status.csv",
        *sorted((original_root / "labels").glob("*.csv")),
        *sorted((original_root / "labels").glob("*.xlsx")),
        *sorted((original_root / "utils").glob("*.csv")),
        *sorted((original_root / "utils").glob("*.xlsx")),
        *sorted((original_root / "utils").glob("*.txt")),
    ]
    for source in candidates:
        if not source.is_file():
            raise MigrationError(f"Missing source metadata: {source}")
        destination = public_root / source.relative_to(original_root)
        _copy_immutable(source, destination)
        files.append(
            {
                "path": destination.relative_to(repo_root).as_posix(),
                "original_path": source.relative_to(repo_root).as_posix(),
                "sha256": sha256_file(source),
                "role": "public_source_metadata",
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "source_kind": "public_metadata",
        "origin_root": SOURCE_ROOT.as_posix(),
        "files": files,
        "processing_rule": "Listed files are byte-identical copies and must not be edited in data/sources.",
        "license": "See LICENSE and per-source license notes in README.md; upstream sources have mixed terms.",
    }
    atomic_write_json(public_root / "source_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        result = prepare(args.repo_root)
    except MigrationError as exc:
        print(f"COVIDx-US source preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
