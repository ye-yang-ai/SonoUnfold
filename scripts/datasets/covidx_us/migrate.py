"""Dry-run and migrate all locally available COVIDx-US media to PNG frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from openpyxl import load_workbook

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    MigrationError,
    SOURCE_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    read_csv,
    read_jsonl,
    relative_posix,
    sha256_file,
    slug,
)

MEDIA_EXTENSIONS = {".avi", ".gif", ".mov", ".mp4", ".mpeg", ".wmv"}
# Immutable upstream export directory retained only as a migration input.
LEGACY_ROOT = SOURCE_ROOT / "benchmark_v1.2"
V15_METADATA_SOURCE = Path("data/sources/covidx_us/labels/CovidxUS1.5_metadata.xlsx")
EXCLUDED_VIDEO_TYPES = {"cardiac"}


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _tool_version(command: str) -> str | None:
    executable = shutil.which(command)
    if not executable:
        return None
    result = subprocess.run([executable, "-version"], capture_output=True, text=True, check=False)
    return result.stdout.splitlines()[0] if result.stdout else None


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fraction(value: Any) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        numerator, denominator = str(value).split("/", 1)
        result = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        return None
    return result if result > 0 else None


def probe_media(path: Path, ffprobe: str) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,duration:frame=best_effort_timestamp_time,pts_time",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise MigrationError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MigrationError(f"Invalid ffprobe JSON for {path}") from exc
    streams = payload.get("streams", [])
    if not streams:
        raise MigrationError(f"No video stream: {path}")
    stream = streams[0]
    raw = [_float(frame.get("best_effort_timestamp_time", frame.get("pts_time"))) for frame in payload.get("frames", [])]
    reliable = bool(raw) and all(value is not None for value in raw)
    numeric = [float(value) for value in raw if value is not None]
    reliable = reliable and all(current > previous for previous, current in zip(numeric, numeric[1:]))
    if reliable:
        origin = numeric[0]
        timestamps = [round(value - origin, 9) for value in numeric]
        time_basis = "timestamp"
        timestamp_source = "best_effort_timestamp_time"
    else:
        timestamps = [None] * len(raw)
        time_basis = "frame_index"
        timestamp_source = "unavailable_or_non_monotonic_pts"
    fps = _fraction(stream.get("avg_frame_rate")) or _fraction(stream.get("r_frame_rate"))
    duration = _float(stream.get("duration"))
    return {
        "codec": str(stream.get("codec_name") or "unknown"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 9) if fps else None,
        "duration_sec": round(duration, 9) if duration is not None else None,
        "num_frames": len(raw),
        "timestamps": timestamps,
        "time_basis": time_basis,
        "timestamp_source": timestamp_source,
    }


def _legacy_rows(repo_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, str]]:
    videos_path = repo_root / LEGACY_ROOT / "manifests/videos.jsonl"
    frames_path = repo_root / LEGACY_ROOT / "manifests/frame_index.jsonl"
    if not videos_path.is_file() or not frames_path.is_file():
        return {}, {}, {}
    videos = read_jsonl(videos_path)
    frames = read_jsonl(frames_path)
    video_by_stem = {Path(str(row["source_path"])).stem.casefold(): row for row in videos}
    frames_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frames:
        frames_by_id[str(row["video_id"])].append(row)
    artifacts = {
        relative_posix(path, repo_root): sha256_file(path)
        for path in (videos_path, frames_path, repo_root / LEGACY_ROOT / "logs/extraction_log.jsonl", repo_root / LEGACY_ROOT / "logs/extraction_errors.jsonl")
        if path.is_file()
    }
    return video_by_stem, frames_by_id, artifacts


def _v15_types(repo_root: Path) -> dict[str, str]:
    path = repo_root / V15_METADATA_SOURCE
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        rows = sheet.iter_rows(values_only=True)
        headers = [str(value).strip() if value is not None else "" for value in next(rows)]
        if "id" not in headers or "type" not in headers:
            raise MigrationError(f"Required id/type columns are missing from {path}")
        id_index = headers.index("id")
        type_index = headers.index("type")
        return {
            str(row[id_index]).strip().casefold(): str(row[type_index]).strip().casefold()
            for row in rows
            if row[id_index] is not None and str(row[id_index]).strip()
        }
    finally:
        workbook.close()


def build_inventory(repo_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_root = repo_root.resolve()
    dataset_root = repo_root / SOURCE_ROOT
    media_root = dataset_root / "data/video/original"
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise MigrationError("ffprobe is required")
    media = sorted((path for path in media_root.iterdir() if path.is_file() and path.suffix.casefold() in MEDIA_EXTENSIONS), key=lambda path: path.name.casefold())
    if not media:
        raise MigrationError(f"No media found under {media_root}")
    metadata = {row.get("id", "").casefold(): row for row in read_csv(dataset_root / "utils/video_metadata.csv")}
    labels = {row.get("id", "").casefold(): row for row in read_csv(dataset_root / "labels/COVIDx-US1.4_4class.csv")}
    luss = {row.get("id", "").casefold(): row for row in read_csv(dataset_root / "utils/LUSS_metadata.csv")}
    properties = {Path(row.get("filename", "")).stem.casefold(): row for row in read_csv(dataset_root / "utils/video_files_properties.csv")}
    v15_types = _v15_types(repo_root)
    legacy_by_stem, legacy_frames, legacy_artifacts = _legacy_rows(repo_root)
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for number, source in enumerate(media, 1):
        stem = source.stem
        video_id = f"{DATASET_ID}__v1_5__{slug(stem)}"
        if video_id in seen_ids:
            errors.append({"code": "duplicate_video_id", "video_id": video_id})
            continue
        seen_ids.add(video_id)
        key = stem.casefold()
        source_type = v15_types.get(key)
        if source_type in EXCLUDED_VIDEO_TYPES:
            warnings.append({
                "code": "excluded_non_target_type",
                "video_id": video_id,
                "filename": source.name,
                "source_type": source_type,
                "source_file": V15_METADATA_SOURCE.as_posix(),
                "reason": "cardiac echocardiography is outside the lung-ultrasound benchmark scope",
            })
            continue
        metadata_row = metadata.get(key)
        label_row = labels.get(key)
        luss_row = luss.get(key)
        if metadata_row is None:
            warnings.append({"code": "missing_video_metadata", "video_id": video_id, "filename": source.name})
        if label_row is None:
            warnings.append({"code": "missing_label_row", "video_id": video_id, "filename": source.name})
        if luss_row is None:
            warnings.append({"code": "missing_luss_row", "video_id": video_id, "filename": source.name})
        legacy = legacy_by_stem.get(key)
        legacy_dir = repo_root / LEGACY_ROOT / str(legacy.get("frame_dir", "")) if legacy else None
        legacy_ok = bool(legacy and legacy_dir and legacy_dir.is_dir())
        if legacy_ok:
            expected = int(legacy["num_frames"])
            names = [path.name for path in sorted(legacy_dir.glob("*.png"))]
            legacy_ok = names == [f"{index:06d}.png" for index in range(expected)]
            legacy_ok = legacy_ok and len(legacy_frames.get(str(legacy["video_id"]), [])) == expected
            if not legacy_ok:
                errors.append({"code": "invalid_legacy_frame_sequence", "video_id": video_id})
        probe = None
        if not legacy_ok:
            try:
                probe = probe_media(source, ffprobe)
            except MigrationError as exc:
                errors.append({"code": "unreadable_media", "video_id": video_id, "filename": source.name, "message": str(exc)})
                continue
        media_info = legacy or probe
        if int(media_info.get("num_frames", 0)) <= 0:
            errors.append({"code": "zero_frames", "video_id": video_id})
            continue
        source_group = (metadata_row or {}).get("source") or (label_row or {}).get("source") or "unknown"
        samples.append({
            "video_id": video_id,
            "source": source,
            "source_sha256": sha256_file(source),
            "source_size_bytes": source.stat().st_size,
            "legacy": legacy,
            "legacy_dir": legacy_dir,
            "probe": probe,
            "media_info": media_info,
            "metadata_row": metadata_row,
            "label_row": label_row,
            "luss_row": luss_row,
            "properties_row": properties.get(key),
            "source_group": slug(source_group),
        })
        if int(media_info["num_frames"]) < 30:
            warnings.append({"code": "short_video", "video_id": video_id, "num_frames": int(media_info["num_frames"])})
        if number % 25 == 0:
            print(f"inventory {number}/{len(media)}", flush=True)
    missing_files = read_csv(dataset_root / "missing_files.csv")
    local_names = {path.name.casefold() for path in media}
    missing_upstream = [row for row in missing_files if row.get("expected_file", "").casefold() not in local_names]
    for row in missing_upstream:
        warnings.append({"code": "missing_upstream_file", "filename": row.get("expected_file"), "source": row.get("source")})
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "ready" if not errors else "blocked",
        "local_media": len(media),
        "migratable_videos": len(samples),
        "excluded_non_target_videos": sum(1 for item in warnings if item.get("code") == "excluded_non_target_type"),
        "legacy_videos_reused": sum(1 for sample in samples if sample["legacy"]),
        "videos_to_extract": sum(1 for sample in samples if not sample["legacy"]),
        "expected_frames": sum(int(sample["media_info"]["num_frames"]) for sample in samples),
        "metadata_rows": len(metadata),
        "label_rows": len(labels),
        "luss_rows": len(luss),
        "missing_upstream_files": len(missing_upstream),
        "errors": len(errors),
        "warnings": len(warnings),
        "legacy_artifact_sha256": legacy_artifacts,
        "source_media_extensions": sorted({path.suffix.casefold() for path in media}),
    }
    return report, samples, warnings + errors


def _copy_or_extract(sample: dict[str, Any], destination: Path, ffmpeg: str) -> str:
    info = sample["media_info"]
    destination.mkdir(parents=True, exist_ok=False)
    if sample["legacy"]:
        source_dir = sample["legacy_dir"]
        for index in range(int(info["num_frames"])):
            shutil.copy2(source_dir / f"{index:06d}.png", destination / f"{index:06d}.png")
    else:
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(sample["source"]), "-fps_mode", "passthrough", str(destination / "%06d.png")]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise MigrationError(f"ffmpeg failed for {sample['source']}: {result.stderr.strip()}")
        extracted = sorted(destination.glob("*.png"))
        expected_names = [f"{index:06d}.png" for index in range(len(extracted))]
        for path, expected in zip(extracted, expected_names):
            if path.name != expected:
                path.rename(path.with_name(expected))
        if len(extracted) != int(info["num_frames"]):
            raise MigrationError(f"Frame count changed during extraction for {sample['source']}: {len(extracted)} != {info['num_frames']}")
    digest = hashlib.sha256()
    for index in range(int(info["num_frames"])):
        path = destination / f"{index:06d}.png"
        try:
            with Image.open(path) as image:
                image.load()
                if image.format != "PNG" or image.size != (int(info["width"]), int(info["height"])):
                    raise MigrationError(f"Invalid frame format or size: {path}")
        except (OSError, UnidentifiedImageError) as exc:
            raise MigrationError(f"Unreadable frame: {path}") from exc
        digest.update(path.name.encode("ascii"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _timestamps(sample: dict[str, Any]) -> list[float | None]:
    if sample["legacy"]:
        rows = sorted(sample["legacy_frames"], key=lambda row: int(row["frame_index"]))
        return [row.get("timestamp_sec") for row in rows]
    return sample["probe"]["timestamps"]


def run_dry_run(repo_root: Path) -> dict[str, Any]:
    report, _samples, details = build_inventory(repo_root)
    run_root = repo_root.resolve() / "data/manifests/frames_v1" / DATASET_ID / "runs"
    atomic_write_json(run_root / "dry_run.json", report)
    atomic_write_jsonl(run_root / "dry_run_details.jsonl", details)
    return report


def migrate(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    canonical_root = repo_root / "data/raw" / DATASET_ID
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    run_root = manifest_root / "runs"
    if canonical_root.exists():
        raise MigrationError(f"Canonical destination already exists: {canonical_root}")
    report, samples, details = build_inventory(repo_root)
    atomic_write_json(run_root / "dry_run.json", report)
    atomic_write_jsonl(run_root / "dry_run_details.jsonl", details)
    if report["status"] != "ready":
        raise MigrationError(f"Dry run reported {report['errors']} blocking errors")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise MigrationError("ffmpeg is required")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    stage_root = repo_root / "data/raw/.staging" / DATASET_ID / run_id
    started_at = _iso_now()
    videos: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    try:
        for number, sample in enumerate(samples, 1):
            legacy = sample["legacy"]
            info = sample["media_info"]
            sample["legacy_frames"] = []
            if legacy:
                _, frame_rows = _legacy_rows(repo_root)[0:2]
                sample["legacy_frames"] = sorted(frame_rows.get(str(legacy["video_id"]), []), key=lambda row: int(row["frame_index"]))
            sequence_hash = _copy_or_extract(sample, stage_root / "frames" / sample["video_id"], ffmpeg)
            timestamps = _timestamps(sample)
            if len(timestamps) != int(info["num_frames"]):
                timestamps = [None] * int(info["num_frames"])
            metadata_refs = []
            for filename, row in (("data/sources/covidx_us/utils/video_metadata.csv", sample["metadata_row"]), ("data/sources/covidx_us/labels/COVIDx-US1.4_4class.csv", sample["label_row"]), ("data/sources/covidx_us/utils/LUSS_metadata.csv", sample["luss_row"]), ("data/sources/covidx_us/utils/video_files_properties.csv", sample["properties_row"])):
                if row:
                    metadata_refs.append({"file": filename, "selector": f"record={row['_record_index']}; physical_line={row['_physical_line']}; id={row.get('id') or row.get('filename')}"})
            video = {
                "video_id": sample["video_id"],
                "dataset": DATASET_ID,
                "split": "unassigned",
                "frame_dir": f"data/raw/{DATASET_ID}/frames/{sample['video_id']}",
                "media_type": "frame_sequence",
                "num_frames": int(info["num_frames"]),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "fps": info.get("fps"),
                "duration_sec": info.get("duration_sec"),
                "time_basis": info.get("time_basis", "frame_index"),
                "timestamp_source": info.get("timestamp_source"),
                "source_path": relative_posix(sample["source"], repo_root),
                "source_sha256": sample["source_sha256"],
                "source_size_bytes": sample["source_size_bytes"],
                "source_group": sample["source_group"],
                "codec": info.get("codec"),
                "metadata": metadata_refs,
                "label": (sample["label_row"] or {}).get("class"),
                "probe": (sample["label_row"] or {}).get("probe"),
                "luss": (sample["luss_row"] or {}).get("LUSS"),
                "frame_sequence_sha256": sequence_hash,
                "migration_source": "legacy_png_extraction" if legacy else "ffmpeg_extraction",
                "extraction_status": "complete",
            }
            videos.append(video)
            for frame_index, timestamp in enumerate(timestamps):
                frames.append({"video_id": sample["video_id"], "frame_index": frame_index, "source_frame_index": frame_index, "timestamp_sec": timestamp, "path": f"data/raw/{DATASET_ID}/frames/{sample['video_id']}/{frame_index:06d}.png"})
            print(f"staged {number}/{len(samples)}: {sample['video_id']} ({info['num_frames']} frames)", flush=True)
        os.replace(stage_root, canonical_root)
        atomic_write_jsonl(manifest_root / "videos.jsonl", videos)
        atomic_write_jsonl(manifest_root / "frame_index.jsonl", frames)
        inventory = {"schema_version": 1, "dataset": DATASET_ID, "status": "complete", "run_id": run_id, "created_at": started_at, "videos": len(videos), "frames": len(frames), "legacy_videos_reused": report["legacy_videos_reused"], "videos_extracted": report["videos_to_extract"], "missing_upstream_files": report["missing_upstream_files"], "promoted_to": f"data/raw/{DATASET_ID}", "migration_method": "verified_copy_or_ffmpeg_extraction", "source_modified": False}
        atomic_write_json(run_root / "inventory.json", inventory)
        atomic_write_jsonl(run_root / "migration_log.jsonl", [{**inventory, "started_at": started_at, "completed_at": _iso_now(), "stage_root": f"data/raw/.staging/{DATASET_ID}/{run_id}", "python": sys.version.split()[0], "pillow": Image.__version__, "ffmpeg": _tool_version("ffmpeg"), "ffprobe": _tool_version("ffprobe"), "legacy_artifact_sha256": report["legacy_artifact_sha256"]}])
        return inventory
    except Exception as exc:
        atomic_write_json(run_root / f"migration_failed_{run_id}.json", {"schema_version": 1, "dataset": DATASET_ID, "run_id": run_id, "status": "failed", "started_at": started_at, "failed_at": _iso_now(), "stage_root": relative_posix(stage_root, repo_root), "source_modified": False, "error": str(exc)})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        result = run_dry_run(args.repo_root) if args.dry_run else migrate(args.repo_root)
    except MigrationError as exc:
        print(f"COVIDx-US migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in {"ready", "complete"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
