"""Remove non-lung COVIDx-US samples from canonical derived outputs."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from common import DATASET_ID, DEFAULT_REPO_ROOT, MigrationError, atomic_write_json, atomic_write_jsonl, read_jsonl

EXCEL_SOURCE = Path("data/sources/covidx_us/labels/CovidxUS1.5_metadata.xlsx")
EXCLUDED_VIDEO_TYPES = {"cardiac"}


def _excluded_stems(path: Path) -> dict[str, str]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.active.iter_rows(values_only=True)
        headers = [str(value).strip() if value is not None else "" for value in next(rows)]
        if "id" not in headers or "type" not in headers:
            raise MigrationError(f"Required id/type columns are missing from {path}")
        id_index = headers.index("id")
        type_index = headers.index("type")
        return {
            str(row[id_index]).strip().casefold(): str(row[type_index]).strip().casefold()
            for row in rows
            if row[id_index] is not None
            and str(row[id_index]).strip()
            and str(row[type_index] or "").strip().casefold() in EXCLUDED_VIDEO_TYPES
        }
    finally:
        workbook.close()


def exclude(repo_root: Path, apply: bool) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    frames_root = (repo_root / "data/raw" / DATASET_ID / "frames").resolve()
    evidence_path = repo_root / "data/annotations/benchmark_v1.4" / DATASET_ID / "evidence.jsonl"
    videos_path = manifest_root / "videos.jsonl"
    frame_index_path = manifest_root / "frame_index.jsonl"

    excluded = _excluded_stems(repo_root / EXCEL_SOURCE)
    videos = read_jsonl(videos_path)
    frames = read_jsonl(frame_index_path)
    evidence = read_jsonl(evidence_path) if evidence_path.is_file() else []
    target_videos = [row for row in videos if Path(str(row["source_path"])).stem.casefold() in excluded]
    target_ids = {str(row["video_id"]) for row in target_videos}
    target_frames = [row for row in frames if str(row["video_id"]) in target_ids]
    target_evidence = [row for row in evidence if str(row.get("video_id")) in target_ids]

    target_dirs: list[Path] = []
    for video in target_videos:
        frame_dir = (repo_root / str(video["frame_dir"])).resolve()
        if frame_dir.parent != frames_root:
            raise MigrationError(f"Refusing to remove frame directory outside {frames_root}: {frame_dir}")
        target_dirs.append(frame_dir)

    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "complete" if apply else "dry_run",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_file": EXCEL_SOURCE.as_posix(),
        "excluded_types": sorted(EXCLUDED_VIDEO_TYPES),
        "excluded_source_ids": sorted(excluded),
        "removed_video_ids": sorted(target_ids),
        "removed_videos": len(target_videos),
        "removed_frames": len(target_frames),
        "removed_evidence_records": len(target_evidence),
        "remaining_videos": len(videos) - len(target_videos),
        "remaining_frames": len(frames) - len(target_frames),
        "source_modified": False,
        "original_source_preserved": True,
    }
    if not apply:
        return report

    atomic_write_jsonl(videos_path, [row for row in videos if str(row["video_id"]) not in target_ids])
    atomic_write_jsonl(frame_index_path, [row for row in frames if str(row["video_id"]) not in target_ids])
    if evidence_path.is_file():
        atomic_write_jsonl(evidence_path, [row for row in evidence if str(row.get("video_id")) not in target_ids])
    for frame_dir in target_dirs:
        if frame_dir.is_dir():
            shutil.rmtree(frame_dir)
    atomic_write_json(manifest_root / "runs/non_target_exclusion.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--apply", action="store_true", help="Apply the exclusion; otherwise report a dry run")
    args = parser.parse_args()
    try:
        report = exclude(args.repo_root, args.apply)
    except (MigrationError, OSError, KeyError, ValueError) as exc:
        print(f"COVIDx-US exclusion failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
