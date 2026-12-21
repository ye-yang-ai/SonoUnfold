"""Publish immutable POCOVID POCUS source metadata under data/sources."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

from common import DATASET_ID, DEFAULT_REPO_ROOT, PipelineError, atomic_write_json, sha256_file


SOURCE_FILES = (
    ("README.md", "pocovid/README.md", "upstream_dataset_documentation"),
    ("dataset_metadata.csv", "pocovid/dataset_metadata.csv", "primary_public_metadata"),
    ("crop.json", "pocovid/crop.json", "upstream_preprocessing_provenance"),
    ("data_from_butterfly.json", "pocovid/data_from_butterfly.json", "upstream_selection_metadata"),
    ("pulselab/README.md", "pulselab/README.md", "pulselab_prefix_mapping_documentation"),
    ("PulseLab-COVID19/README.md", "pulselab/upstream_README.md", "pulselab_dataset_documentation"),
    (
        "pulselab_mask_export/pulselab_mask_manifest.csv",
        "pulselab/pulselab_mask_manifest.csv",
        "public_annotation_index",
    ),
    (
        "pulselab_mask_export/pulselab_prefix_mapping.csv",
        "pulselab/pulselab_prefix_mapping.csv",
        "public_prefix_index",
    ),
)


def _copy_immutable(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    if destination.exists():
        if not destination.is_file() or sha256_file(destination) != source_hash:
            raise PipelineError(f"Refusing to overwrite changed public source: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != source_hash:
            raise PipelineError(f"Source copy verification failed: {source}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    original_root = repo_root / "Ultrasound video dataset" / "POCOVID POCUS"
    public_root = repo_root / "data" / "sources" / DATASET_ID
    files: list[dict[str, str]] = []
    for original_relative, public_relative, role in SOURCE_FILES:
        source = original_root / original_relative
        destination = public_root / public_relative
        if not source.is_file():
            raise PipelineError(f"Missing source metadata: {source}")
        _copy_immutable(source, destination)
        digest = sha256_file(source)
        files.append(
            {
                "path": destination.relative_to(repo_root).as_posix(),
                "original_path": source.relative_to(repo_root).as_posix(),
                "sha256": digest,
                "role": role,
            }
        )
    descriptor: dict[str, Any] = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "source_kind": "public_metadata_and_annotation_index",
        "origin_root": "Ultrasound video dataset/POCOVID POCUS",
        "files": files,
        "processing_rule": (
            "Files listed above are byte-identical public source copies. Adapters read only "
            "from data/sources and apply corrections in memory without modifying these files."
        ),
        "license_note": (
            "Licenses are per-media and are recorded in dataset_metadata.csv. The excluded "
            "unlicensed/not-used item must not be promoted to data/raw."
        ),
    }
    atomic_write_json(public_root / "source_manifest.json", descriptor)
    return descriptor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        result = prepare(args.repo_root)
    except PipelineError as exc:
        print(f"POCOVID source preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
