"""Build BUSV benchmark evidence from the canonical manifests.

The builder keeps the raw BUSV JSON files as the provenance authority while
using canonical video/frame ids from the migration manifests.  It emits one
record per valid normalized bbox, one record per video-level class, and one
compact trajectory summary per video/instance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DATASET_ID = "busv_breastvid"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_FILES = {
    "train": "data/sources/busv_breastvid/imagenet_vid_train_15frames.json",
    "val": "data/sources/busv_breastvid/imagenet_vid_val.json",
}


class EvidenceBuildError(RuntimeError):
    """Raised when the migrated BUSV manifests cannot support evidence."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvidenceBuildError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise EvidenceBuildError(f"Expected object at {path}:{line_number}")
            rows.append(row)
    return rows


def _atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _selector(row: dict[str, Any]) -> str:
    return (
        f"annotations[id={int(row['annotation_id'])}]; "
        f"image_id={int(row['source_image_id'])}; "
        f"video_id={int(row['source_video_id'])}; "
        f"frame_id={int(row['source_frame_index'])}"
    )


def _build(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    videos = _load_jsonl(manifest_root / "videos.jsonl")
    frames = _load_jsonl(manifest_root / "frame_index.jsonl")
    bbox_rows = _load_jsonl(annotation_root / "bbox_annotations.jsonl")
    if not videos or not frames:
        raise EvidenceBuildError("BUSV migration manifests are missing or empty")

    videos_by_id = {str(row["video_id"]): row for row in videos}
    if len(videos_by_id) != len(videos):
        raise EvidenceBuildError("Duplicate canonical video_id in videos.jsonl")
    frame_by_source: dict[tuple[str, int], dict[str, Any]] = {}
    frame_by_index: dict[tuple[str, int], dict[str, Any]] = {}
    for row in frames:
        key = (str(row["video_id"]), int(row["source_image_id"]))
        if key in frame_by_source:
            raise EvidenceBuildError(f"Duplicate source image mapping: {key}")
        frame_by_source[key] = row
        frame_by_index[(str(row["video_id"]), int(row["frame_index"]))] = row

    evidence: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    trajectory_rows: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    filtered = 0

    def add(record: dict[str, Any]) -> None:
        evidence_id = str(record["evidence_id"])
        if evidence_id in seen_ids:
            raise EvidenceBuildError(f"Duplicate evidence_id: {evidence_id}")
        seen_ids.add(evidence_id)
        evidence.append(record)

    for video in sorted(videos, key=lambda row: str(row["video_id"])):
        video_id = str(video["video_id"])
        category = str(video["category"])
        split = str(video["split"])
        source_file = SOURCE_FILES[split]
        source_sequence = str(video["source_sequence"])
        source_video_id = int(video["source_video_id"])
        add(
            {
                "evidence_id": f"{video_id}__video_label",
                "video_id": video_id,
                "evidence_type": "video_level_classification",
                "frame_start": None,
                "frame_end": None,
                "label": category,
                "annotation": {
                    "category": category,
                    "scope": "video",
                    "source_sequence": source_sequence,
                    "source_video_id": source_video_id,
                    "label_basis": "videos.name_category_prefix",
                },
                "source": {
                    "file": source_file,
                    "selector": (
                        f"videos[id={source_video_id}].name={source_sequence}; "
                        "category=sequence_name_prefix"
                    ),
                },
            }
        )

    for row in sorted(bbox_rows, key=lambda item: (str(item["video_id"]), int(item["source_frame_index"]), int(item["annotation_id"]))):
        video_id = str(row["video_id"])
        if video_id not in videos_by_id:
            raise EvidenceBuildError(f"BBox references unknown video: {video_id}")
        bbox = row.get("normalized_bbox")
        if bbox is None:
            filtered += 1
            continue
        frame = frame_by_source.get((video_id, int(row["source_image_id"])))
        if frame is None:
            raise EvidenceBuildError(
                f"BBox references unknown source image: {video_id}/{row['source_image_id']}"
            )
        frame_index = int(frame["frame_index"])
        if frame_index != int(row["source_frame_index"]):
            raise EvidenceBuildError(f"Frame index mismatch for annotation {row['annotation_id']}")
        x, y, width, height = (int(value) for value in bbox)
        video = videos_by_id[video_id]
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > int(video["width"]) or y + height > int(video["height"]):
            raise EvidenceBuildError(f"Out-of-bounds normalized bbox: {row['annotation_id']}")
        split = str(video["split"])
        source_file = SOURCE_FILES[split]
        evidence_id = f"{video_id}__lesion_roi__f{frame_index:06d}__a{int(row['annotation_id']):06d}"
        add(
            {
                "evidence_id": evidence_id,
                "video_id": video_id,
                "evidence_type": "lesion_roi",
                "frame_start": frame_index,
                "frame_end": frame_index,
                "label": "lesion_bbox",
                "annotation": {
                    "bbox": [x, y, width, height],
                    "bbox_format": "xywh",
                    "area": int(row["normalized_area"]),
                    "instance_id": int(row["instance_id"]),
                    "frame_path": str(frame["path"]),
                    "source_frame_index": int(row["source_frame_index"]),
                    "source_image_id": int(row["source_image_id"]),
                    "source_annotation_id": int(row["annotation_id"]),
                    "repair_action": str(row["action"]),
                },
                "source": {"file": source_file, "selector": _selector(row)},
            }
        )
        trajectory_rows[(video_id, int(row["instance_id"]))].append(
            {"frame_index": frame_index, "bbox": [x, y, width, height], "annotation_id": int(row["annotation_id"])}
        )

    for (video_id, instance_id), rows in sorted(trajectory_rows.items()):
        rows.sort(key=lambda item: item["frame_index"])
        indices = [int(item["frame_index"]) for item in rows]
        areas = [int(item["bbox"][2] * item["bbox"][3]) for item in rows]
        video = videos_by_id[video_id]
        split = str(video["split"])
        source_file = SOURCE_FILES[split]
        add(
            {
                "evidence_id": f"{video_id}__lesion_trajectory__i{instance_id:03d}",
                "video_id": video_id,
                "evidence_type": "lesion_roi_trajectory",
                "frame_start": min(indices),
                "frame_end": max(indices),
                "label": "lesion_trajectory",
                "annotation": {
                    "instance_id": instance_id,
                    "source_frame_indices": indices,
                    "source_annotation_ids": [item["annotation_id"] for item in rows],
                    "bbox_count": len(rows),
                    "frame_contiguous": indices == list(range(min(indices), max(indices) + 1)),
                    "area_min": min(areas),
                    "area_max": max(areas),
                },
                "source": {
                    "file": source_file,
                    "selector": (
                        f"annotations[video_id={int(video['source_video_id'])}; "
                        f"instance_id={instance_id}; bbox_present=true]"
                    ),
                },
            }
        )

    evidence.sort(key=lambda row: str(row["evidence_id"]))
    source_hashes = {
        split: _sha256(repo_root / relative_path) for split, relative_path in SOURCE_FILES.items()
    }
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "complete",
        "evidence_records": len(evidence),
        "video_label_records": len(videos),
        "lesion_roi_records": sum(1 for row in evidence if row["evidence_type"] == "lesion_roi"),
        "trajectory_records": sum(1 for row in evidence if row["evidence_type"] == "lesion_roi_trajectory"),
        "source_bbox_records": len(bbox_rows),
        "filtered_bbox_records_excluded": filtered,
        "source_json_sha256": source_hashes,
        "bbox_annotations_sha256": _sha256(annotation_root / "bbox_annotations.jsonl"),
        "repair_policy": "busv_breastvid_bbox_normalized_v1",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    return evidence, report


def build_evidence(repo_root: Path) -> dict[str, Any]:
    evidence, report = _build(repo_root)
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    manifest_run_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID / "runs"
    _atomic_write_jsonl(annotation_root / "evidence.jsonl", evidence)
    _atomic_write_json(annotation_root / "evidence_build_report.json", report)
    _atomic_write_jsonl(
        manifest_run_root / "evidence_build_log.jsonl",
        [{"dataset": DATASET_ID, "status": "complete", **report}],
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        report = build_evidence(args.repo_root.resolve())
    except EvidenceBuildError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
