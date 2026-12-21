"""Publish byte-identical COVID-BLUES metadata under data/sources."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    MigrationError,
    PUBLIC_SOURCE_ROOT,
    SOURCE_ROOT,
    atomic_write_json,
    sha256_file,
)


SOURCE_FILES = (
    ("README.md", "README.md", "upstream_dataset_documentation"),
    ("severity.csv", "severity.csv", "video_level_annotation"),
    ("clinical_variables.csv", "clinical_variables.csv", "patient_level_annotation"),
)


def _copy_immutable(source: Path, destination: Path) -> None:
    source_hash = sha256_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or sha256_file(destination) != source_hash:
            raise MigrationError(f"Refusing to overwrite changed public source: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != source_hash:
            raise MigrationError(f"Source copy verification failed: {source}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    original_root = repo_root / SOURCE_ROOT
    public_root = repo_root / PUBLIC_SOURCE_ROOT
    files: list[dict[str, str]] = []
    for source_name, destination_name, role in SOURCE_FILES:
        source = original_root / source_name
        destination = public_root / destination_name
        if not source.is_file():
            raise MigrationError(f"Missing source metadata: {source}")
        _copy_immutable(source, destination)
        files.append(
            {
                "path": destination.relative_to(repo_root).as_posix(),
                "original_path": source.relative_to(repo_root).as_posix(),
                "sha256": sha256_file(source),
                "role": role,
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "source_kind": "public_metadata",
        "origin_root": SOURCE_ROOT.as_posix(),
        "files": files,
        "processing_rule": "Listed files are byte-identical copies and must not be edited in data/sources.",
        "license": "CC-BY-NC-ND-4.0",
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
        print(f"COVID-BLUES source preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
