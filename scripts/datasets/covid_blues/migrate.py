"""Dry-run and migrate existing COVID-BLUES PNG frame sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    MigrationError,
    PUBLIC_SOURCE_ROOT,
    SOURCE_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    read_csv,
    read_jsonl,
    relative_posix,
    sha256_file,
    slug,
    verify_public_sources,
)


# Immutable upstream export directory retained only as a migration input.
LEGACY_ROOT = SOURCE_ROOT / "benchmark_v1.2"
EXPECTED_SIZE = (350, 350)
SHORT_VIDEO_THRESHOLD = 30


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _version(command: str) -> str | None:
    executable = shutil.which(command)
    if not executable:
        return None
    completed = __import__("subprocess").run(
        [executable, "-version"], capture_output=True, text=True, check=False
    )
    return completed.stdout.splitlines()[0] if completed.stdout else None


def build_inventory(repo_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_root = repo_root.resolve()
    dataset_root = repo_root / SOURCE_ROOT
    legacy_root = repo_root / LEGACY_ROOT
    videos_path = legacy_root / "manifests/videos.jsonl"
    frames_path = legacy_root / "manifests/frame_index.jsonl"
    public_hashes = verify_public_sources(repo_root)
    for path in (videos_path, frames_path):
        if not path.is_file():
            raise MigrationError(f"Missing legacy manifest: {path}")

    legacy_videos = read_jsonl(videos_path)
    legacy_frames = read_jsonl(frames_path)
    severity_rows = read_csv(repo_root / PUBLIC_SOURCE_ROOT / "severity.csv")
    clinical_rows = read_csv(repo_root / PUBLIC_SOURCE_ROOT / "clinical_variables.csv")
    severity = {row["video_file"].casefold(): row for row in severity_rows}
    clinical = {row["patient_id"].casefold(): row for row in clinical_rows}
    source_videos = sorted((dataset_root / "lus_videos").glob("*.mp4"), key=lambda path: path.name.casefold())
    source_by_stem = {path.stem.casefold(): path for path in source_videos}
    frame_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in legacy_frames:
        frame_groups[str(row.get("video_id", ""))].append(row)

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in sorted(legacy_videos, key=lambda item: str(item.get("video_id", ""))):
        source_name = Path(str(row.get("source_path", ""))).name
        stem = Path(source_name).stem
        video_id = f"{DATASET_ID}__lus__{slug(stem)}"
        if str(row.get("video_id")) != video_id:
            errors.append({"code": "legacy_video_id_mismatch", "legacy": row.get("video_id"), "expected": video_id})
        if video_id in seen_ids:
            errors.append({"code": "duplicate_video_id", "video_id": video_id})
            continue
        seen_ids.add(video_id)
        source = source_by_stem.get(stem.casefold())
        if source is None:
            errors.append({"code": "missing_source_video", "video_id": video_id, "filename": source_name})
            continue
        severity_row = severity.get(stem.casefold())
        if severity_row is None:
            errors.append({"code": "missing_severity_row", "video_id": video_id})
        patient_id = stem.split("_", 2)[1] if stem.casefold().startswith("patient_") else ""
        clinical_row = clinical.get(patient_id.casefold())
        if clinical_row is None:
            errors.append({"code": "missing_clinical_row", "video_id": video_id, "patient_id": patient_id})
        source_frames = legacy_root / str(row.get("frame_dir", ""))
        expected_count = int(row.get("num_frames", 0))
        actual_frames = sorted(source_frames.glob("*.png")) if source_frames.is_dir() else []
        expected_names = [f"{index:06d}.png" for index in range(expected_count)]
        if [path.name for path in actual_frames] != expected_names:
            errors.append({"code": "noncontiguous_legacy_frames", "video_id": video_id, "actual": len(actual_frames), "expected": expected_count})
        indexed = sorted(frame_groups.get(video_id, []), key=lambda item: int(item["frame_index"]))
        if [int(item["frame_index"]) for item in indexed] != list(range(expected_count)):
            errors.append({"code": "legacy_frame_index_mismatch", "video_id": video_id, "actual": len(indexed), "expected": expected_count})
        if source.stat().st_size != int(row.get("source_size_bytes", -1)):
            errors.append({"code": "source_size_mismatch", "video_id": video_id})
        if (int(row.get("width", 0)), int(row.get("height", 0))) != EXPECTED_SIZE:
            errors.append({"code": "unexpected_dimensions", "video_id": video_id, "size": [row.get("width"), row.get("height")]})
        timestamps = [item.get("timestamp_sec") for item in indexed]
        if len(timestamps) == expected_count and any(
            current is None or previous is None or float(current) <= float(previous)
            for previous, current in zip(timestamps, timestamps[1:])
        ):
            errors.append({"code": "nonmonotonic_timestamp", "video_id": video_id})
        if expected_count < SHORT_VIDEO_THRESHOLD:
            warnings.append({"code": "short_video", "video_id": video_id, "num_frames": expected_count, "duration_sec": row.get("duration_sec")})
        samples.append(
            {
                "video_id": video_id,
                "source": source,
                "source_frame_dir": source_frames,
                "source_sha256": sha256_file(source),
                "source_size_bytes": source.stat().st_size,
                "patient_id": patient_id,
                "severity_record": int(severity_row["_record_index"]) if severity_row else None,
                "severity_line": int(severity_row["_physical_line"]) if severity_row else None,
                "clinical_record": int(clinical_row["_record_index"]) if clinical_row else None,
                "clinical_line": int(clinical_row["_physical_line"]) if clinical_row else None,
                "timestamps": timestamps,
                "legacy": row,
            }
        )

    source_stems = set(source_by_stem)
    manifest_stems = {Path(str(row.get("source_path", ""))).stem.casefold() for row in legacy_videos}
    severity_stems = set(severity)
    for stem in sorted(source_stems - manifest_stems):
        errors.append({"code": "source_not_in_manifest", "stem": stem})
    for stem in sorted(severity_stems - source_stems):
        errors.append({"code": "severity_video_missing", "stem": stem})
    if len(clinical) != len(clinical_rows):
        errors.append({"code": "duplicate_clinical_patient_id"})
    if len(severity) != len(severity_rows):
        errors.append({"code": "duplicate_severity_video_file"})

    legacy_files = (
        videos_path,
        frames_path,
        legacy_root / "logs/extraction_log.jsonl",
        legacy_root / "logs/extraction_errors.jsonl",
    )
    legacy_hashes = {
        relative_posix(path, repo_root): sha256_file(path)
        for path in legacy_files
        if path.is_file()
    }
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "ready" if not errors else "blocked",
        "source_videos": len(source_videos),
        "manifest_videos": len(legacy_videos),
        "severity_rows": len(severity_rows),
        "clinical_rows": len(clinical_rows),
        "expected_frames": sum(int(sample["legacy"]["num_frames"]) for sample in samples),
        "width": EXPECTED_SIZE[0],
        "height": EXPECTED_SIZE[1],
        "fps_values": sorted({float(sample["legacy"]["fps"]) for sample in samples}),
        "short_video_warnings": len(warnings),
        "errors": len(errors),
        "warnings": len(warnings),
        "public_source_sha256": public_hashes,
        "legacy_artifact_sha256": legacy_hashes,
    }
    return report, samples, warnings + errors


def _stage_sequence(source_dir: Path, destination: Path, expected_count: int, expected_size: tuple[int, int]) -> str:
    destination.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    for index in range(expected_count):
        name = f"{index:06d}.png"
        source = source_dir / name
        target = destination / name
        shutil.copy2(source, target)
        try:
            with Image.open(target) as image:
                if image.format != "PNG" or image.size != expected_size:
                    raise MigrationError(f"Invalid staged frame format or size: {target}")
                image.verify()
        except (OSError, UnidentifiedImageError) as exc:
            raise MigrationError(f"Unreadable staged frame: {target}") from exc
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def run_dry_run(repo_root: Path, write_report: bool = True) -> dict[str, Any]:
    report, _samples, details = build_inventory(repo_root)
    if write_report:
        run_root = repo_root.resolve() / "data/manifests/frames_v1" / DATASET_ID / "runs"
        atomic_write_json(run_root / "dry_run.json", report)
        atomic_write_jsonl(run_root / "dry_run_details.jsonl", details)
    return report


def migrate(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    canonical_root = repo_root / "data/raw" / DATASET_ID
    if canonical_root.exists():
        raise MigrationError(f"Canonical destination already exists: {canonical_root}")
    report, samples, details = build_inventory(repo_root)
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    run_root = manifest_root / "runs"
    atomic_write_json(run_root / "dry_run.json", report)
    atomic_write_jsonl(run_root / "dry_run_details.jsonl", details)
    if report["status"] != "ready":
        raise MigrationError(f"Dry run reported {report['errors']} blocking errors")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    started_at = _iso_now()
    stage_root = repo_root / "data/raw/.staging" / DATASET_ID / run_id
    videos: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    source_hashes_before = {sample["video_id"]: sample["source_sha256"] for sample in samples}
    try:
        for number, sample in enumerate(samples, 1):
            legacy = sample["legacy"]
            video_id = sample["video_id"]
            sequence_hash = _stage_sequence(
                sample["source_frame_dir"],
                stage_root / "frames" / video_id,
                int(legacy["num_frames"]),
                (int(legacy["width"]), int(legacy["height"])),
            )
            videos.append(
                {
                    "video_id": video_id,
                    "dataset": DATASET_ID,
                    "split": "unassigned",
                    "frame_dir": f"data/raw/{DATASET_ID}/frames/{video_id}",
                    "media_type": "frame_sequence",
                    "num_frames": int(legacy["num_frames"]),
                    "width": int(legacy["width"]),
                    "height": int(legacy["height"]),
                    "fps": legacy.get("fps"),
                    "duration_sec": legacy.get("duration_sec"),
                    "time_basis": legacy.get("time_basis", "timestamp"),
                    "timestamp_source": legacy.get("timestamp_source", "pts"),
                    "source_path": relative_posix(sample["source"], repo_root),
                    "source_sha256": sample["source_sha256"],
                    "source_size_bytes": sample["source_size_bytes"],
                    "source_group": "lus",
                    "patient_id": sample["patient_id"],
                    "source_metadata": [
                        {
                            "file": "data/sources/covid_blues/severity.csv",
                            "selector": f"csv_record={sample['severity_record']}; physical_line={sample['severity_line']}; column=video_file",
                        },
                        {
                            "file": "data/sources/covid_blues/clinical_variables.csv",
                            "selector": f"csv_record={sample['clinical_record']}; physical_line={sample['clinical_line']}; column=patient_id",
                        },
                    ],
                    "codec": legacy.get("codec"),
                    "frame_sequence_sha256": sequence_hash,
                    "extraction_status": "complete",
                }
            )
            for frame_index, timestamp in enumerate(sample["timestamps"]):
                frames.append(
                    {
                        "video_id": video_id,
                        "frame_index": frame_index,
                        "source_frame_index": frame_index,
                        "timestamp_sec": timestamp,
                        "path": f"data/raw/{DATASET_ID}/frames/{video_id}/{frame_index:06d}.png",
                    }
                )
            print(f"staged {number}/{len(samples)}: {video_id} ({legacy['num_frames']} frames)", flush=True)

        source_hashes_after = {sample["video_id"]: sha256_file(sample["source"]) for sample in samples}
        if source_hashes_after != source_hashes_before:
            raise MigrationError("One or more source videos changed during migration")
        expected_frames = sum(int(sample["legacy"]["num_frames"]) for sample in samples)
        if len(list((stage_root / "frames").rglob("*.png"))) != expected_frames:
            raise MigrationError("Staged PNG count does not match inventory")

        os.replace(stage_root, canonical_root)
        atomic_write_jsonl(manifest_root / "videos.jsonl", videos)
        atomic_write_jsonl(manifest_root / "frame_index.jsonl", frames)
        inventory = {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "status": "complete",
            "run_id": run_id,
            "created_at": started_at,
            "videos": len(videos),
            "patients": len({video["patient_id"] for video in videos}),
            "frames": len(frames),
            "short_video_warnings": report["short_video_warnings"],
            "promoted_to": f"data/raw/{DATASET_ID}",
            "migration_method": "verified_copy_of_existing_png_extraction",
            "source_modified": False,
        }
        atomic_write_json(run_root / "inventory.json", inventory)
        atomic_write_jsonl(
            run_root / "migration_log.jsonl",
            [
                {
                    **inventory,
                    "started_at": started_at,
                    "completed_at": _iso_now(),
                    "stage_root": f"data/raw/.staging/{DATASET_ID}/{run_id}",
                    "python": sys.version.split()[0],
                    "pillow": Image.__version__,
                    "ffmpeg": _version("ffmpeg"),
                    "ffprobe": _version("ffprobe"),
                    "legacy_artifact_sha256": report["legacy_artifact_sha256"],
                }
            ],
        )
        return inventory
    except Exception as exc:
        atomic_write_json(
            run_root / f"migration_failed_{run_id}.json",
            {
                "schema_version": 1,
                "dataset": DATASET_ID,
                "run_id": run_id,
                "status": "failed",
                "started_at": started_at,
                "failed_at": _iso_now(),
                "stage_root": relative_posix(stage_root, repo_root),
                "source_modified": False,
                "error": str(exc),
            },
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        result = run_dry_run(args.repo_root) if args.dry_run else migrate(args.repo_root)
    except MigrationError as exc:
        print(f"COVID-BLUES migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in {"ready", "complete"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
