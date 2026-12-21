"""Create a byte-for-byte public metadata mirror for IUGC2024."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_ID = "maternal_fetal_iugc2024"
ORIGIN_ROOT = Path("Ultrasound video dataset/Maternal-Fetal Ultrasound Video Dataset")
DESTINATION_ROOT = Path(f"data/sources/{DATASET_ID}")

SOURCE_FILES: tuple[dict[str, Any], ...] = (
    {
        "origin": "README_EN.md",
        "destination": "README_EN.md",
        "split": None,
        "roles": ["dataset_documentation", "field_semantics"],
    },
    {
        "origin": "README_CN.md",
        "destination": "README_CN.md",
        "split": None,
        "roles": ["dataset_documentation", "field_semantics"],
    },
    {
        "origin": "train-20251119T060603Z-1-001/train/train_info.csv",
        "destination": "train/train_info.csv",
        "split": "train",
        "roles": ["video_level_standard_plane_classification"],
    },
    {
        "origin": "train-20251119T060603Z-1-001/train/cls/class_label.csv",
        "destination": "train/class_label.csv",
        "split": "train",
        "roles": ["video_level_standard_plane_classification"],
    },
    {
        "origin": "train-20251119T060603Z-1-001/train/seg/seg_info.csv",
        "destination": "train/seg_info.csv",
        "split": "train",
        "roles": ["segmentation_frame_mapping"],
    },
    {
        "origin": "train-20251119T060603Z-1-001/train/seg/landmarks.json",
        "destination": "train/landmarks.json",
        "split": "train",
        "roles": ["landmarks", "hsd_aop_measurement"],
    },
    {
        "origin": "val-20251119T054616Z-1-001/val/val_info.csv",
        "destination": "val/val_info.csv",
        "split": "val",
        "roles": ["standard_plane_interval", "non_standard_plane_interval", "labeled_frame"],
    },
    {
        "origin": "val-20251119T054616Z-1-001/val/cls/cls_label.csv",
        "destination": "val/cls_label.csv",
        "split": "val",
        "roles": ["video_level_standard_plane_classification"],
    },
    {
        "origin": "val-20251119T054616Z-1-001/val/seg/seg_info.csv",
        "destination": "val/seg_info.csv",
        "split": "val",
        "roles": ["segmentation_frame_mapping"],
    },
    {
        "origin": "val-20251119T054616Z-1-001/val/seg/landmarks.json",
        "destination": "val/landmarks.json",
        "split": "val",
        "roles": ["landmarks", "hsd_aop_measurement"],
    },
    {
        "origin": "test-20251119T054614Z-1-001/test/test_info.csv",
        "destination": "test/test_info.csv",
        "split": "test",
        "roles": ["standard_plane_interval", "non_standard_plane_interval", "labeled_frame"],
    },
    {
        "origin": "test-20251119T054614Z-1-001/test/cls/cls_label.csv",
        "destination": "test/cls_label.csv",
        "split": "test",
        "roles": ["video_level_standard_plane_classification"],
    },
    {
        "origin": "test-20251119T054614Z-1-001/test/seg/seg_info.csv",
        "destination": "test/seg_info.csv",
        "split": "test",
        "roles": ["segmentation_frame_mapping"],
    },
    {
        "origin": "test-20251119T054614Z-1-001/test/seg/landmarks.json",
        "destination": "test/landmarks.json",
        "split": "test",
        "roles": ["landmarks", "hsd_aop_measurement"],
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_manifest(repo_root: Path) -> dict[str, Any]:
    origin_root = repo_root / ORIGIN_ROOT
    destination_root = repo_root / DESTINATION_ROOT
    files: list[dict[str, Any]] = []
    for specification in SOURCE_FILES:
        origin_path = origin_root / specification["origin"]
        destination_path = destination_root / specification["destination"]
        if not origin_path.is_file():
            raise FileNotFoundError(f"Missing IUGC source metadata: {origin_path}")
        if not destination_path.is_file():
            raise FileNotFoundError(f"Missing IUGC source mirror: {destination_path}")
        origin_hash = sha256(origin_path)
        destination_hash = sha256(destination_path)
        if origin_hash != destination_hash:
            raise RuntimeError(f"Source mirror hash mismatch: {destination_path}")
        files.append(
            {
                "path": (DESTINATION_ROOT / specification["destination"]).as_posix(),
                "original_path": (ORIGIN_ROOT / specification["origin"]).as_posix(),
                "split": specification["split"],
                "roles": specification["roles"],
                "sha256": destination_hash,
            }
        )
    return {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "source_kind": "public_annotation_metadata",
        "origin_root": ORIGIN_ROOT.as_posix(),
        "files": files,
        "processing_rule": (
            "Read IUGC annotation metadata only from data/sources; do not modify mirrored "
            "source files. Use canonical frames and masks from data/raw, and record all "
            "derived evidence separately under data/annotations."
        ),
        "license_note": (
            "This mirror preserves upstream public metadata for reproducibility and does not "
            "relicense the IUGC2024 dataset. Verify upstream redistribution terms before release."
        ),
    }


def migrate(repo_root: Path, *, write: bool) -> dict[str, Any]:
    origin_root = repo_root / ORIGIN_ROOT
    destination_root = repo_root / DESTINATION_ROOT
    summary = {"copied": 0, "verified_existing": 0, "files": len(SOURCE_FILES)}
    for specification in SOURCE_FILES:
        origin_path = origin_root / specification["origin"]
        destination_path = destination_root / specification["destination"]
        if not origin_path.is_file():
            raise FileNotFoundError(f"Missing IUGC source metadata: {origin_path}")
        origin_hash = sha256(origin_path)
        if destination_path.exists():
            if not destination_path.is_file() or sha256(destination_path) != origin_hash:
                raise RuntimeError(f"Refusing to overwrite a different source mirror: {destination_path}")
            summary["verified_existing"] += 1
            continue
        if write:
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin_path, destination_path)
            if sha256(destination_path) != origin_hash:
                raise RuntimeError(f"Copy verification failed: {destination_path}")
        summary["copied"] += 1
    if write:
        atomic_write_json(destination_root / "source_manifest.json", build_manifest(repo_root))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mirror public IUGC2024 annotation metadata into data/sources.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--write", action="store_true", help="Copy missing files and write source_manifest.json.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = migrate(args.repo_root.resolve(), write=args.write)
    print(json.dumps({"mode": "write" if args.write else "dry-run", **summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
