"""Build public Thyroid metadata tables and benchmark evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable

import cv2
import numpy as np


DATASET_ID = "thyroid_cine_clip"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
BBOX_POLICY_ID = "thyroid_cine_clip_mask_bbox_v1"
REFERENCE_POLICY_ID = "thyroid_cine_clip_max_mask_area_earliest_v1"


class EvidenceBuildError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceBuildError(f"Could not read JSONL: {path}") from exc


def _load_source_manifest(repo_root: Path, source_root: Path) -> dict[str, Any]:
    manifest_path = source_root / "source_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceBuildError(f"Could not read source manifest: {manifest_path}") from exc
    if str(manifest.get("dataset")) != DATASET_ID:
        raise EvidenceBuildError(f"Source manifest dataset mismatch: {manifest_path}")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise EvidenceBuildError(f"Source manifest has no files: {manifest_path}")
    for item in files:
        relative_path = item.get("path")
        expected_hash = str(item.get("sha256", "")).lower()
        if not relative_path or len(expected_hash) != 64:
            raise EvidenceBuildError(f"Invalid source manifest entry: {manifest_path}")
        source_file = repo_root / str(relative_path).replace("\\", "/")
        if not source_file.is_file() or _sha256(source_file).lower() != expected_hash:
            raise EvidenceBuildError(f"Source hash mismatch: {relative_path}")
    return manifest


def _mask_stats(path: Path) -> dict[str, Any]:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise EvidenceBuildError(f"Unreadable mask: {path}")
    foreground = mask > 0
    area = int(foreground.sum())
    if area == 0:
        return {
            "mask_nonempty": False,
            "lesion_bbox_xywh": None,
            "mask_area_pixels": 0,
            "lesion_area_pixels": 0,
            "bbox_area_pixels": 0,
            "mask_fill_ratio": 0.0,
            "lesion_centroid_xy": None,
        }
    ys, xs = np.where(foreground)
    left, right = int(xs.min()), int(xs.max())
    top, bottom = int(ys.min()), int(ys.max())
    bbox = [left, top, right - left + 1, bottom - top + 1]
    bbox_area = bbox[2] * bbox[3]
    return {
        "mask_nonempty": True,
        "lesion_bbox_xywh": bbox,
        "mask_area_pixels": area,
        "lesion_area_pixels": area,
        "bbox_area_pixels": bbox_area,
        "mask_fill_ratio": round(area / bbox_area, 6),
        "lesion_centroid_xy": [round(float(xs.mean()), 3), round(float(ys.mean()), 3)],
    }


def _bbox_policy() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "policy_id": BBOX_POLICY_ID,
        "dataset": DATASET_ID,
        "status": "derived_not_original",
        "purpose": "Derive a lesion ROI bounding box and area statistics from each aligned lesion mask.",
        "source_annotation": "The source dataset provides a pixel mask, not an independent bbox file.",
        "foreground_rule": "mask_pixel_value > 0",
        "bbox_format": "[x, y, width, height]",
        "area_fields": {
            "area_pixels": "Backward-compatible alias for mask_area_pixels; it is not the bbox area.",
            "mask_area_pixels": "Count of pixels satisfying mask_pixel_value > 0.",
            "bbox_area_pixels": "bbox width multiplied by bbox height.",
            "mask_fill_ratio": "mask_area_pixels divided by bbox_area_pixels; zero when the mask is empty.",
        },
        "coordinate_system": "pixel coordinates with origin at top-left",
        "inclusive_rule": "x and y are minimum foreground coordinates; width = max_x - min_x + 1; height = max_y - min_y + 1",
        "empty_mask_rule": "bbox=null, area_pixels=0, mask_area_pixels=0, bbox_area_pixels=0, mask_fill_ratio=0.0, centroid=null",
        "anti_aliasing_note": "The source masks may contain grayscale edge values; all values greater than zero count as foreground.",
        "raw_masks_modified": False,
    }


def _max_area_reference(frame_stats: list[dict[str, Any]]) -> dict[str, Any] | None:
    nonempty = [row for row in frame_stats if row["mask_area_pixels"] > 0]
    if not nonempty:
        return None
    return max(nonempty, key=lambda row: (row["mask_area_pixels"], -row["frame_index"]))


def build(repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    repo_root = repo_root.resolve()
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    source_root = repo_root / "data" / "sources" / DATASET_ID
    source_manifest = _load_source_manifest(repo_root, source_root)
    videos = _read_jsonl(manifest_root / "videos.jsonl")
    canonical_frames = _read_jsonl(manifest_root / "frame_index.jsonl")
    source_sequences = _read_jsonl(source_root / "sequences.jsonl")
    source_frames = _read_jsonl(source_root / "frames.jsonl")
    video_by_id = {str(row["video_id"]): row for row in videos}
    sequence_by_annot = {str(row["annot_id"]): row for row in source_sequences}
    source_frame_by_key = {(str(row["video_id"]), int(row["frame_index"])): row for row in source_frames}
    if len(video_by_id) != len(videos):
        raise EvidenceBuildError("Duplicate video_id in videos.jsonl")
    if len(source_frame_by_key) != len(source_frames):
        raise EvidenceBuildError("Duplicate video/frame key in processed frames.jsonl")

    public_frames: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    stats_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in canonical_frames:
        video_id = str(frame["video_id"])
        video = video_by_id.get(video_id)
        if video is None:
            raise EvidenceBuildError(f"Frame references unknown video_id: {video_id}")
        canonical_mask = repo_root / str(frame["mask_path"]).replace("\\", "/")
        if not canonical_mask.is_file():
            raise EvidenceBuildError(f"Missing canonical mask: {canonical_mask}")
        stats = _mask_stats(canonical_mask)
        source_frame = source_frame_by_key.get((video_id, int(frame["frame_index"])), {})
        public_row = {
            **frame,
            **stats,
            "bbox_source": "derived_from_mask",
            "bbox_policy_id": BBOX_POLICY_ID,
            "raw_label_text": source_frame.get("raw_label_text"),
            "side": source_frame.get("side"),
            "plane": source_frame.get("plane"),
            "organ": source_frame.get("organ"),
            "region": source_frame.get("region"),
            "sweep_direction": source_frame.get("sweep_direction"),
            "view_index": source_frame.get("view_index"),
            "quality_flag": source_frame.get("quality_flag"),
            "text_bbox_xyxy": source_frame.get("text_bbox_xyxy"),
            "ocr_status": source_frame.get("ocr_status"),
            "text_bbox_source": "detected_for_text_removal",
            "needs_review": bool(source_frame.get("needs_review", False)),
        }
        public_frames.append(public_row)
        stats_by_video[video_id].append({
            **stats,
            "frame_index": int(frame["frame_index"]),
            "source_frame_index": int(frame["source_frame_index"]),
            "frame_path": frame["path"],
            "mask_path": frame["mask_path"],
        })
        evidence.append(
            {
                "evidence_id": f"{video_id}__segmentation__f{int(frame['frame_index']):06d}",
                "video_id": video_id,
                "evidence_type": "lesion_segmentation",
                "frame_start": int(frame["frame_index"]),
                "frame_end": int(frame["frame_index"]),
                "label": "lesion_roi_available" if stats["mask_nonempty"] else "lesion_roi_empty",
                "annotation": {
                    "mask_path": frame["mask_path"],
                    "bbox": stats["lesion_bbox_xywh"],
                    "bbox_format": "xywh",
                    "bbox_source": "derived_from_mask",
                    "bbox_policy_id": BBOX_POLICY_ID,
                    "area_pixels": stats["mask_area_pixels"],
                    "mask_area_pixels": stats["mask_area_pixels"],
                    "bbox_area_pixels": stats["bbox_area_pixels"],
                    "mask_fill_ratio": stats["mask_fill_ratio"],
                    "centroid_xy": stats["lesion_centroid_xy"],
                    "mask_nonempty": stats["mask_nonempty"],
                },
                "source": {
                    "file": frame["mask_path"],
                    "original_file": frame["source_mask_path"],
                    "selector": f"video_id={video_id}; frame_index={int(frame['frame_index'])}; source_frame_index={int(frame['source_frame_index'])}",
                },
            }
        )

    public_sequences: list[dict[str, Any]] = []
    for video in videos:
        video_id = str(video["video_id"])
        annot_id = str(video["source_sequence"]).removeprefix("annot-")
        source_sequence = sequence_by_annot.get(annot_id)
        if source_sequence is None:
            raise EvidenceBuildError(f"Missing processed sequence metadata for annot_id={annot_id}")
        sequence_stats = stats_by_video[video_id]
        areas = [int(row["lesion_area_pixels"]) for row in sequence_stats]
        nonempty = [row for row in sequence_stats if row["mask_nonempty"]]
        public_sequences.append(
            {
                **video,
                "raw_label_text": source_sequence.get("raw_label_text"),
                "side": source_sequence.get("side"),
                "plane": source_sequence.get("plane"),
                "organ": source_sequence.get("organ"),
                "region": source_sequence.get("region"),
                "sweep_direction": source_sequence.get("sweep_direction"),
                "view_index": source_sequence.get("view_index"),
                "quality_flag": source_sequence.get("quality_flag"),
                "ocr_status": source_sequence.get("ocr_status"),
                "view_label_provenance": "ocr_or_manual_review",
                "mask_nonempty_frames": len(nonempty),
                "mask_empty_frames": len(sequence_stats) - len(nonempty),
                "mask_nonempty_ratio": round(len(nonempty) / len(sequence_stats), 6) if sequence_stats else 0.0,
                "lesion_area_min_pixels": min(areas) if areas else 0,
                "lesion_area_median_pixels": int(median(areas)) if areas else 0,
                "lesion_area_max_pixels": max(areas) if areas else 0,
                "bbox_policy_id": BBOX_POLICY_ID,
            }
        )
        evidence.append(
            {
                "evidence_id": f"{video_id}__roi_summary",
                "video_id": video_id,
                "evidence_type": "lesion_roi_sequence_summary",
                "frame_start": None,
                "frame_end": None,
                "label": "lesion_segmentation_available",
                "annotation": {
                    "num_frames": len(sequence_stats),
                    "mask_nonempty_frames": len(nonempty),
                    "mask_empty_frames": len(sequence_stats) - len(nonempty),
                    "mask_nonempty_ratio": round(len(nonempty) / len(sequence_stats), 6) if sequence_stats else 0.0,
                    "lesion_area_min_pixels": min(areas) if areas else 0,
                    "lesion_area_median_pixels": int(median(areas)) if areas else 0,
                    "lesion_area_max_pixels": max(areas) if areas else 0,
                    "bbox_policy_id": BBOX_POLICY_ID,
                },
                "source": {
                    "file": "data/manifests/frames_v1/thyroid_cine_clip/frame_index.jsonl",
                    "selector": f"video_id={video_id}; field=mask_path; frame_count={len(sequence_stats)}",
                },
            }
        )
        reference = _max_area_reference(sequence_stats)
        if reference is not None:
            evidence.append(
                {
                    "evidence_id": f"{video_id}__max_area_reference",
                    "video_id": video_id,
                    "evidence_type": "lesion_max_area_reference_frame",
                    "frame_start": reference["frame_index"],
                    "frame_end": reference["frame_index"],
                    "label": "max_mask_area_reference_frame",
                    "annotation": {
                        "frame_path": reference["frame_path"],
                        "mask_path": reference["mask_path"],
                        "source_frame_index": reference["source_frame_index"],
                        "mask_area_pixels": reference["mask_area_pixels"],
                        "selection_policy_id": REFERENCE_POLICY_ID,
                        "tie_break": "earliest_frame_index",
                        "frames_compared": len(sequence_stats),
                    },
                    "source": {
                        "file": "data/manifests/frames_v1/thyroid_cine_clip/frame_index.jsonl",
                        "selector": f"video_id={video_id}; frame_index={reference['frame_index']}; field=mask_path",
                    },
                }
            )
        evidence.append(
            {
                "evidence_id": f"{video_id}__view_label",
                "video_id": video_id,
                "evidence_type": "acquisition_view_label",
                "frame_start": None,
                "frame_end": None,
                "label": "acquisition_view_metadata",
                "annotation": {
                    "raw_label_text": source_sequence.get("raw_label_text"),
                    "side": source_sequence.get("side"),
                    "plane": source_sequence.get("plane"),
                    "organ": source_sequence.get("organ"),
                    "region": source_sequence.get("region"),
                    "sweep_direction": source_sequence.get("sweep_direction"),
                    "view_index": source_sequence.get("view_index"),
                    "quality_flag": source_sequence.get("quality_flag"),
                    "provenance": "ocr_or_manual_review",
                },
                "source": {
                    "file": "data/sources/thyroid_cine_clip/sequences.jsonl",
                    "selector": f"annot_id={annot_id}; field=raw_label_text",
                },
            }
        )

    evidence.sort(key=lambda row: (str(row["video_id"]), row["frame_start"] is None, row["frame_start"] if row["frame_start"] is not None else -1, str(row["evidence_id"])))
    metadata = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "bbox_policy_id": BBOX_POLICY_ID,
        "videos": len(public_sequences),
        "frames": len(public_frames),
        "evidence": len(evidence),
        "source_videos_sha256": _sha256(manifest_root / "videos.jsonl"),
        "source_frame_index_sha256": _sha256(manifest_root / "frame_index.jsonl"),
        "source_sequences_sha256": _sha256(source_root / "sequences.jsonl"),
        "source_frames_sha256": _sha256(source_root / "frames.jsonl"),
        "source_manifest_sha256": _sha256(source_root / "source_manifest.json"),
        "source_manifest_path": "data/sources/thyroid_cine_clip/source_manifest.json",
        "source_manifest_files": len(source_manifest["files"]),
        "source_metadata_inputs": [
            "data/sources/thyroid_cine_clip/sequences.jsonl",
            "data/sources/thyroid_cine_clip/frames.jsonl",
        ],
    }
    return public_sequences, public_frames, evidence, metadata


def _validate_evidence(
    repo_root: Path,
    sequences: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    video_by_id = {str(row["video_id"]): row for row in sequences}
    evidence_ids = [str(row["evidence_id"]) for row in evidence]
    issues: list[str] = []
    if len(video_by_id) != len(sequences):
        issues.append("duplicate_video_id")
    if len(set(evidence_ids)) != len(evidence_ids):
        issues.append("duplicate_evidence_id")
    frame_evidence = 0
    mask_paths_checked = 0
    bbox_checked = 0
    area_fields_checked = 0
    segmentation_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    references_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence:
        video_id = str(row.get("video_id"))
        video = video_by_id.get(video_id)
        if video is None:
            issues.append(f"unknown_video:{row.get('evidence_id')}")
            continue
        start, end = row.get("frame_start"), row.get("frame_end")
        if (start is None) != (end is None):
            issues.append(f"half_null_frame_range:{row.get('evidence_id')}")
        if start is not None and (int(start) < 0 or int(end) < int(start) or int(end) >= int(video["num_frames"])):
            issues.append(f"invalid_frame_range:{row.get('evidence_id')}")
        if row.get("evidence_type") == "lesion_segmentation":
            frame_evidence += 1
            segmentation_by_video[video_id].append({
                "frame_index": start,
                "mask_area_pixels": (row.get("annotation") or {}).get("mask_area_pixels"),
                "mask_path": (row.get("annotation") or {}).get("mask_path"),
            })
            annotation = row.get("annotation") or {}
            mask_path = repo_root / str(annotation.get("mask_path", "")).replace("\\", "/")
            if not mask_path.is_file():
                issues.append(f"missing_mask:{row.get('evidence_id')}")
            mask_paths_checked += 1
            bbox = annotation.get("bbox")
            if bbox is not None:
                bbox_checked += 1
                if len(bbox) != 4 or bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= 0 or bbox[3] <= 0 or bbox[0] + bbox[2] > int(video["width"]) or bbox[1] + bbox[3] > int(video["height"]):
                    issues.append(f"invalid_bbox:{row.get('evidence_id')}")
            mask_area = annotation.get("mask_area_pixels")
            bbox_area = annotation.get("bbox_area_pixels")
            fill_ratio = annotation.get("mask_fill_ratio")
            expected_bbox_area = int(bbox[2]) * int(bbox[3]) if bbox is not None else 0
            valid_mask_area = type(mask_area) is int and mask_area >= 0
            expected_fill_ratio = round(mask_area / expected_bbox_area, 6) if expected_bbox_area and valid_mask_area else 0.0
            if (
                not valid_mask_area
                or annotation.get("area_pixels") != mask_area
                or bbox_area != expected_bbox_area
                or not isinstance(fill_ratio, (int, float))
                or abs(float(fill_ratio) - expected_fill_ratio) > 1e-9
            ):
                issues.append(f"invalid_area_fields:{row.get('evidence_id')}")
            area_fields_checked += 1
        elif row.get("evidence_type") == "lesion_max_area_reference_frame":
            references_by_video[video_id].append(row)
    for video_id in video_by_id:
        frames_for_video = segmentation_by_video[video_id]
        if len(frames_for_video) != int(video_by_id[video_id]["num_frames"]):
            issues.append(f"incomplete_segmentation:{video_id}")
            continue
        expected = _max_area_reference(frames_for_video)
        references = references_by_video[video_id]
        if len(references) != (1 if expected else 0):
            issues.append(f"invalid_reference_count:{video_id}")
            continue
        if expected:
            actual = references[0]
            annotation = actual.get("annotation") or {}
            if (
                actual["frame_start"] != expected["frame_index"]
                or actual["frame_end"] != expected["frame_index"]
                or annotation.get("mask_area_pixels") != expected["mask_area_pixels"]
                or annotation.get("mask_path") != expected["mask_path"]
                or annotation.get("selection_policy_id") != REFERENCE_POLICY_ID
                or annotation.get("frames_compared") != len(frames_for_video)
                or not (repo_root / str(annotation.get("frame_path", "")).replace("\\", "/")).is_file()
            ):
                issues.append(f"invalid_max_area_reference:{video_id}")
    return {
        "status": "complete" if not issues else "failed",
        "videos_checked": len(sequences),
        "frames_checked": len(frames),
        "evidence_checked": len(evidence),
        "frame_segmentation_evidence_checked": frame_evidence,
        "mask_paths_checked": mask_paths_checked,
        "nonempty_bboxes_checked": bbox_checked,
        "area_fields_checked": area_fields_checked,
        "max_area_references_checked": sum(map(len, references_by_video.values())),
        "issues": issues,
    }


def write_outputs(repo_root: Path, sequences: list[dict[str, Any]], frames: list[dict[str, Any]], evidence: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    benchmark_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    runs = benchmark_root / "runs"
    validation = _validate_evidence(repo_root, sequences, frames, evidence)
    if validation["status"] != "complete":
        raise EvidenceBuildError(f"Evidence validation failed: {validation['issues'][:3]}")
    _atomic_write_jsonl(benchmark_root / "evidence.jsonl", evidence)
    _atomic_write_json(benchmark_root / "bbox_generation_policy.json", _bbox_policy())
    _atomic_write_json(runs / "evidence_generation_report.json", {
        **metadata,
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "evidence_types": {
            "lesion_segmentation": sum(row["evidence_type"] == "lesion_segmentation" for row in evidence),
            "lesion_roi_sequence_summary": sum(row["evidence_type"] == "lesion_roi_sequence_summary" for row in evidence),
            "acquisition_view_label": sum(row["evidence_type"] == "acquisition_view_label" for row in evidence),
            "lesion_max_area_reference_frame": sum(row["evidence_type"] == "lesion_max_area_reference_frame" for row in evidence),
        },
        "max_area_reference_policy_id": REFERENCE_POLICY_ID,
        "area_fields": {
            "area_pixels": "Backward-compatible alias for mask_area_pixels; it is not the bbox area.",
            "mask_area_pixels": "Count of pixels satisfying mask_pixel_value > 0.",
            "bbox_area_pixels": "bbox width multiplied by bbox height.",
            "mask_fill_ratio": "mask_area_pixels divided by bbox_area_pixels; zero when the mask is empty.",
        },
        "bbox_policy_id": BBOX_POLICY_ID,
        "public_source_tables": True,
        "source_metadata_inputs": [
            "data/sources/thyroid_cine_clip/sequences.jsonl",
            "data/sources/thyroid_cine_clip/frames.jsonl",
        ],
    })
    _atomic_write_json(runs / "evidence_validation.json", {
        **validation,
        "dataset": DATASET_ID,
        "bbox_policy_id": BBOX_POLICY_ID,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    })
    _atomic_write_jsonl(runs / "evidence_generation_log.jsonl", [{
        "dataset": DATASET_ID,
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "videos": len(sequences),
        "frames": len(frames),
        "evidence": len(evidence),
        "bbox_policy_id": BBOX_POLICY_ID,
        "public_source_tables": True,
        "source_hashes": {
            "source_manifest_sha256": metadata["source_manifest_sha256"],
            "source_sequences_sha256": metadata["source_sequences_sha256"],
            "source_frames_sha256": metadata["source_frames_sha256"],
        },
        "source_metadata_inputs": metadata["source_metadata_inputs"],
        "source_modified": False,
    }])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        sequences, frames, evidence, metadata = build(args.repo_root.resolve())
        if not args.dry_run:
            write_outputs(args.repo_root.resolve(), sequences, frames, evidence, metadata)
        print(json.dumps({**metadata, "status": "dry_run" if args.dry_run else "complete"}, ensure_ascii=False, indent=2))
    except EvidenceBuildError as exc:
        print(f"Thyroid evidence build failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
