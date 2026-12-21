"""Mirror Brachial Plexus US public annotation metadata into data/sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any


DATASET_ID = "brachial_plexus_us"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
ORIGIN_ROOT = Path("Ultrasound video dataset") / "Brachial Plexus US"
PUBLIC_ROOT = Path("data") / "sources" / DATASET_ID
DEVICES = ("Butterfly", "eSaote", "Sonosite")


class SourcePreparationError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_immutable(source: Path, destination: Path) -> str:
    source_hash = _sha256(source)
    if destination.exists():
        if not destination.is_file() or _sha256(destination) != source_hash:
            raise SourcePreparationError(f"Refusing to overwrite changed public source: {destination}")
        return source_hash
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        if _sha256(temporary) != source_hash:
            raise SourcePreparationError(f"Public source copy verification failed: {source}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return source_hash


def _source_specs(origin_root: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "origin": Path("README.md"),
            "destination": Path("README.md"),
            "role": "dataset_documentation",
        },
        {
            "origin": Path("other") / "Readme.md",
            "destination": Path("other") / "Readme.md",
            "role": "annotation_documentation",
        },
    ]
    for device in DEVICES:
        specs.append(
            {
                "origin": Path("data") / device / "subjects_data.csv",
                "destination": Path(device) / "subjects_data.csv",
                "role": "video_level_metadata",
            }
        )
        bbox_root = origin_root / "data" / device / "bb_annotations"
        for path in sorted(bbox_root.glob("*.txt"), key=lambda item: item.name.casefold()):
            specs.append(
                {
                    "origin": path.relative_to(origin_root),
                    "destination": Path(device) / "bb_annotations" / path.name,
                    "role": "frame_level_bbox_annotation",
                }
            )
    needle_root = origin_root / "data" / "Sonosite" / "needle"
    specs.append(
        {
            "origin": Path("data") / "Sonosite" / "needle" / "readme.md",
            "destination": Path("Sonosite") / "needle" / "readme.md",
            "role": "needle_annotation_documentation",
        }
    )
    for path in sorted((needle_root / "needle_coordinates").glob("*.txt"), key=lambda item: item.name.casefold()):
        if path.stem.casefold() == "readme":
            continue
        specs.append(
            {
                "origin": path.relative_to(origin_root),
                "destination": Path("Sonosite") / "needle" / "needle_coordinates" / path.name,
                "role": "frame_level_needle_coordinates",
            }
        )
    return specs


def prepare(repo_root: Path, write: bool) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    origin_root = repo_root / ORIGIN_ROOT
    public_root = repo_root / PUBLIC_ROOT
    specs = _source_specs(origin_root)
    files: list[dict[str, Any]] = []
    for spec in specs:
        source = origin_root / spec["origin"]
        destination = public_root / spec["destination"]
        if not source.is_file():
            raise SourcePreparationError(f"Missing source metadata: {source}")
        if write:
            source_hash = _copy_immutable(source, destination)
        else:
            source_hash = _sha256(source)
            if destination.exists() and _sha256(destination) != source_hash:
                raise SourcePreparationError(f"Existing public source hash mismatch: {destination}")
        files.append(
            {
                "path": (PUBLIC_ROOT / spec["destination"]).as_posix(),
                "original_path": (ORIGIN_ROOT / spec["origin"]).as_posix(),
                "role": spec["role"],
                "sha256": source_hash,
            }
        )
    descriptor = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "source_kind": "public_annotation_metadata",
        "origin_root": ORIGIN_ROOT.as_posix(),
        "files": files,
        "processing_rule": (
            "Files listed above are byte-identical public source copies. Evidence and annotation "
            "adapters must read source metadata only from data/sources/brachial_plexus_us and "
            "must not modify these files. Canonical frames and masks are read from data/raw."
        ),
        "license_note": (
            "The upstream README states that the deidentified videos are shared under a "
            "non-commercial data use agreement. Review the agreement before redistribution."
        ),
    }
    if write:
        public_root.mkdir(parents=True, exist_ok=True)
        temporary = public_root / f".source_manifest.{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_text(json.dumps(descriptor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, public_root / "source_manifest.json")
        finally:
            temporary.unlink(missing_ok=True)
    return {"mode": "write" if write else "dry_run", "dataset": DATASET_ID, "files": len(files), "manifest": descriptor}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    try:
        result = prepare(args.repo_root, write=args.write)
    except SourcePreparationError as exc:
        print(f"Brachial source preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
