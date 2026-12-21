"""Build reproducible Brachial Plexus US annotations and evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError


DATASET_ID = "brachial_plexus_us"
BBOX_POLICY_ID = "brachial_plexus_bbox_semantics_v1"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
PUBLIC_ROOT = Path("data") / "sources" / DATASET_ID
MANIFEST_ROOT = Path("data") / "manifests" / "frames_v1" / DATASET_ID
ANNOTATION_ROOT = Path("data") / "annotations" / "benchmark_v1.4" / DATASET_ID
DEVICES = ("Butterfly", "eSaote", "Sonosite")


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
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise EvidenceBuildError(f"JSONL row is not an object: {path}:{line_number}")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceBuildError(f"Could not read JSONL: {path}") from exc
    return rows


def _public_path(relative: Path) -> str:
    return (PUBLIC_ROOT / relative).as_posix()


def _repo_path(repo_root: Path, relative: str) -> Path:
    return repo_root / Path(relative.replace("\\", "/"))


def _load_source_manifest(repo_root: Path) -> dict[str, Any]:
    manifest_path = repo_root / PUBLIC_ROOT / "source_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceBuildError(f"Could not read source manifest: {manifest_path}") from exc
    if manifest.get("dataset") != DATASET_ID:
        raise EvidenceBuildError(f"Source manifest dataset mismatch: {manifest_path}")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise EvidenceBuildError(f"Source manifest has no files: {manifest_path}")
    for item in files:
        relative = str(item.get("path", ""))
        expected = str(item.get("sha256", "")).lower()
        source_file = _repo_path(repo_root, relative)
        if not relative.startswith(PUBLIC_ROOT.as_posix() + "/") or len(expected) != 64:
            raise EvidenceBuildError(f"Invalid source manifest entry: {item}")
        if not source_file.is_file() or _sha256(source_file).lower() != expected:
            raise EvidenceBuildError(f"Public source hash mismatch: {relative}")
    return manifest


def _load_subject_csv(path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    result: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for record_index, row in enumerate(reader):
                name = str(row.get("vid_name", "")).strip()
                if not name or name in result:
                    raise EvidenceBuildError(f"Invalid or duplicate vid_name in {path}: {name!r}")
                values = {str(key): str(value or "") for key, value in row.items()}
                record = {"record_index": record_index, "physical_line": record_index + 2, "values": values}
                result[name.casefold()] = record
                rows.append(record)
    except OSError as exc:
        raise EvidenceBuildError(f"Could not read subject metadata: {path}") from exc
    return result, rows


def _number(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceBuildError(f"BBox coordinate is not numeric: {value!r}")
    return int(value) if isinstance(value, int) or float(value).is_integer() else float(value)


def _parse_bbox_file(path: Path, video: dict[str, Any], public_file: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvidenceBuildError(f"Could not read bbox annotation: {path}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvidenceBuildError(f"Invalid bbox JSON: {path}:{line_number}") from exc
        if not isinstance(payload, dict) or len(payload) != 1:
            raise EvidenceBuildError(f"Unexpected bbox row: {path}:{line_number}")
        frame_key, annotation = next(iter(payload.items()))
        try:
            frame_index = int(frame_key)
        except ValueError as exc:
            raise EvidenceBuildError(f"Invalid bbox frame key: {path}:{line_number}") from exc
        if not 0 <= frame_index < int(video["num_frames"]):
            raise EvidenceBuildError(f"BBox frame out of range: {path}:{line_number}")
        if not isinstance(annotation, dict):
            raise EvidenceBuildError(f"Invalid bbox annotation: {path}:{line_number}")
        raw_boxes = annotation.get("bounding_boxes", "[]")
        if isinstance(raw_boxes, str):
            if raw_boxes.strip().casefold() == "none":
                boxes = []
            else:
                try:
                    boxes = json.loads(raw_boxes)
                except json.JSONDecodeError as exc:
                    raise EvidenceBuildError(f"Invalid bounding_boxes string: {path}:{line_number}") from exc
        else:
            boxes = raw_boxes
        if not isinstance(boxes, list):
            raise EvidenceBuildError(f"Bounding boxes are not a list: {path}:{line_number}")
        normalized: list[list[int | float]] = []
        for box in boxes:
            if not isinstance(box, list) or len(box) != 4:
                raise EvidenceBuildError(f"Invalid bbox shape: {path}:{line_number}")
            normalized.append([_number(value) for value in box])
        union = None
        if normalized:
            left = min(float(box[0]) for box in normalized)
            top = min(float(box[1]) for box in normalized)
            right = max(float(box[0]) + float(box[2]) for box in normalized)
            bottom = max(float(box[1]) + float(box[3]) for box in normalized)
            union = [_number(left), _number(top), _number(right - left), _number(bottom - top)]
        clipped = None
        if union is not None:
            width, height = float(video["width"]), float(video["height"])
            left = max(0.0, min(width, float(union[0])))
            top = max(0.0, min(height, float(union[1])))
            right = max(0.0, min(width, float(union[0]) + float(union[2])))
            bottom = max(0.0, min(height, float(union[1]) + float(union[3])))
            if right > left and bottom > top:
                clipped = [_number(left), _number(top), _number(right - left), _number(bottom - top)]
        records.append(
            {
                "dataset": DATASET_ID,
                "video_id": str(video["video_id"]),
                "frame_index": frame_index,
                "source_frame_index": frame_index,
                "tracker": annotation.get("tracker"),
                "boxes_xywh": normalized,
                "union_bbox_xywh": union,
                "union_bbox_clipped_xywh": clipped,
                "source": {"file": public_file, "selector": f"physical_line={line_number};frame_key={frame_key}"},
            }
        )
    return sorted(records, key=lambda row: int(row["frame_index"]))


def _parse_needle_file(path: Path, video: dict[str, Any], public_file: str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceBuildError(f"Invalid needle coordinate JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise EvidenceBuildError(f"Needle coordinates are not an object: {path}")
    records: list[dict[str, Any]] = []
    for frame_key, value in payload.items():
        frame_index = int(frame_key)
        if not 0 <= frame_index < int(video["num_frames"]):
            raise EvidenceBuildError(f"Needle frame out of range: {path}:{frame_key}")
        if not isinstance(value, dict) or not isinstance(value.get("start"), list) or not isinstance(value.get("stop"), list):
            raise EvidenceBuildError(f"Invalid needle coordinate record: {path}:{frame_key}")
        if len(value["start"]) != 2 or len(value["stop"]) != 2:
            raise EvidenceBuildError(f"Needle coordinate is not a point: {path}:{frame_key}")
        records.append(
            {
                "dataset": DATASET_ID,
                "video_id": str(video["video_id"]),
                "frame_index": frame_index,
                "source_frame_index": frame_index,
                "tip_start_xy": value["start"],
                "tail_stop_xy": value["stop"],
                "source": {"file": public_file, "selector": f"json_key={frame_key}"},
            }
        )
    return sorted(records, key=lambda row: int(row["frame_index"]))


def _source_for_frame(frame: dict[str, Any], key: str) -> dict[str, str]:
    path = frame.get(key)
    if not path:
        raise EvidenceBuildError(f"Missing canonical asset path for {frame['video_id']} frame {frame['frame_index']}: {key}")
    return {
        "file": str(path),
        "selector": f"video_id={frame['video_id']};frame_index={int(frame['frame_index'])};asset={key}",
    }


def _mask_nonempty(repo_root: Path, relative_path: str) -> bool:
    path = _repo_path(repo_root, relative_path)
    try:
        with Image.open(path) as image:
            image.load()
            return image.getbbox() is not None
    except (OSError, UnidentifiedImageError) as exc:
        raise EvidenceBuildError(f"Unreadable canonical mask: {relative_path}") from exc


def _bbox_consistency(bbox_state: str, mask_nonempty: bool) -> str:
    if bbox_state == "missing":
        return "bbox_missing"
    if bbox_state == "nonempty" and mask_nonempty:
        return "consistent_positive"
    if bbox_state == "explicit_empty" and not mask_nonempty:
        return "consistent_empty"
    return "bbox_mask_conflict"


def _bbox_policy() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "policy_id": BBOX_POLICY_ID,
        "dataset": DATASET_ID,
        "purpose": "Preserve source bbox states without inferring anatomical absence from an empty or missing annotation.",
        "bbox_format": "[x, y, width, height]",
        "bbox_annotation_states": {
            "nonempty": "The source TXT contains the frame key and at least one bbox.",
            "explicit_empty": "The source TXT contains the frame key and bounding_boxes is [] or None.",
            "missing": "The source TXT does not contain the frame key.",
        },
        "null_semantics": {
            "explicit_empty": "boxes_xywh=[] and union_bbox_xywh=null because the explicitly empty set has no union.",
            "missing": "boxes_xywh=null and union_bbox_xywh=null because no source bbox record exists.",
        },
        "ac_mask_states": {
            "nonempty": "The canonical active-contour mask contains at least one non-zero pixel.",
            "empty": "The canonical active-contour mask is entirely zero-valued.",
        },
        "annotation_consistency": {
            "consistent_positive": "The source bbox is nonempty and the active-contour mask is nonempty.",
            "consistent_empty": "The source bbox is explicitly empty and the active-contour mask is empty.",
            "bbox_missing": "No bbox record exists; the mask state is reported separately and no bbox absence is inferred.",
            "bbox_mask_conflict": "The source bbox and active-contour mask disagree on whether a target region is delineated.",
        },
        "interpretation_rule": (
            "States describe annotation availability and foreground, not anatomical presence or absence. "
            "Do not translate explicit_empty, missing, or an empty mask into 'the nerve does not exist'."
        ),
        "qa_rule": (
            "Only consistent_positive records are automatically eligible for bbox localization QA. "
            "consistent_empty, bbox_missing, and bbox_mask_conflict require a task-specific policy or review."
        ),
    }


def build(repo_root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    repo_root = repo_root.resolve()
    source_manifest = _load_source_manifest(repo_root)
    videos = _read_jsonl(repo_root / MANIFEST_ROOT / "videos.jsonl")
    frames = _read_jsonl(repo_root / MANIFEST_ROOT / "frame_index.jsonl")
    if len({str(row["video_id"]) for row in videos}) != len(videos):
        raise EvidenceBuildError("Duplicate video_id in videos.jsonl")
    video_by_id = {str(row["video_id"]): row for row in videos}
    frames_by_video: dict[str, list[dict[str, Any]]] = {video_id: [] for video_id in video_by_id}
    for frame in frames:
        video_id = str(frame["video_id"])
        if video_id not in video_by_id:
            raise EvidenceBuildError(f"Frame references unknown video_id: {video_id}")
        frames_by_video[video_id].append(frame)
    for video_id, video_frames in frames_by_video.items():
        video_frames.sort(key=lambda row: int(row["frame_index"]))
        expected = list(range(len(video_frames)))
        if [int(row["frame_index"]) for row in video_frames] != expected:
            raise EvidenceBuildError(f"Non-contiguous frame index for {video_id}")
        if len(video_frames) != int(video_by_id[video_id]["num_frames"]):
            raise EvidenceBuildError(f"Frame count mismatch for {video_id}")

    subject_by_device: dict[str, dict[str, dict[str, Any]]] = {}
    subject_files: dict[str, str] = {}
    for device in DEVICES:
        relative = Path(device) / "subjects_data.csv"
        public_file = _public_path(relative)
        subject_by_device[device], _ = _load_subject_csv(repo_root / PUBLIC_ROOT / relative)
        subject_files[device] = public_file

    outputs: dict[str, list[dict[str, Any]]] = {"bbox": [], "needle": [], "subject": [], "mask_index": [], "evidence": []}
    public_videos: list[dict[str, Any]] = []

    for video in sorted(videos, key=lambda row: str(row["video_id"])):
        video_id = str(video["video_id"])
        device = str(video["device"])
        stem = Path(str(video["source_path"])).stem
        metadata = subject_by_device[device].get(stem.casefold())
        if metadata is None:
            raise EvidenceBuildError(f"No public metadata row for {device}/{stem}")
        bbox_relative = Path(device) / "bb_annotations" / f"{stem}.txt"
        bbox_file = _public_path(bbox_relative)
        bbox_path = repo_root / PUBLIC_ROOT / bbox_relative
        bbox_records = _parse_bbox_file(bbox_path, video, bbox_file)
        bbox_by_frame = {int(row["frame_index"]): row for row in bbox_records}
        if len(bbox_by_frame) != len(bbox_records):
            raise EvidenceBuildError(f"Duplicate bbox frame key for {video_id}")
        outputs["bbox"].extend(bbox_records)
        needle_records: list[dict[str, Any]] = []
        needle_file = None
        if device == "Sonosite" and str(metadata["values"].get("needle", "")).strip().casefold() == "yes":
            needle_relative = Path("Sonosite") / "needle" / "needle_coordinates" / f"{stem}.txt"
            needle_file = _public_path(needle_relative)
            needle_records = _parse_needle_file(repo_root / PUBLIC_ROOT / needle_relative, video, needle_file)

        subject_source = {"file": subject_files[device], "selector": f"physical_line={metadata['physical_line']};vid_name={stem}"}
        outputs["subject"].append(
            {
                "dataset": DATASET_ID,
                "video_id": video_id,
                "device": device,
                "source": subject_source,
                "values": metadata["values"],
            }
        )
        public_video = dict(video)
        public_video.update(
            {
                "source_metadata_path": subject_files[device],
                "source_metadata_selector": subject_source["selector"],
                "bbox_annotation_path": bbox_file,
                "bbox_source_selector": f"file={bbox_file};video_id={video_id}",
                "needle_coordinate_path": needle_file,
                "needle_coordinate_count": len(needle_records),
            }
        )
        public_videos.append(public_video)

        outputs["mask_index"].append(
            {
                "dataset": DATASET_ID,
                "video_id": video_id,
                "mask_type": "ac_mask",
                "mask_dir": video["ac_mask_dir"],
                "num_masks": int(video["ac_mask_count"]),
                "frame_indices": {"min": 0, "max": int(video["num_frames"]) - 1, "contiguous": True},
                "source_format": "JPEG",
                "canonical_format": "PNG",
                "semantic": "active_contour_nerve_target",
                "source_kind": "canonical_converted_mask",
            }
        )
        if int(video.get("needle_mask_count", 0)):
            needle_frames = [frame for frame in frames_by_video[video_id] if frame.get("needle_mask_path")]
            indices = [int(frame["frame_index"]) for frame in needle_frames]
            outputs["mask_index"].append(
                {
                    "dataset": DATASET_ID,
                    "video_id": video_id,
                    "mask_type": "needle_mask",
                    "mask_dir": video["needle_mask_dir"],
                    "num_masks": len(indices),
                    "frame_indices": {"min": min(indices), "max": max(indices), "contiguous": indices == list(range(min(indices), max(indices) + 1)), "missing": sorted(set(range(int(video["num_frames"]))) - set(indices))},
                    "source_format": "JPEG",
                    "canonical_format": "PNG",
                    "semantic": "needle_trajectory",
                    "source_kind": "canonical_converted_mask",
                }
            )

        outputs["evidence"].append(
            {
                "evidence_id": f"{video_id}__metadata__acquisition",
                "video_id": video_id,
                "evidence_type": "video_metadata",
                "frame_start": None,
                "frame_end": None,
                "label": "brachial_plexus_acquisition_metadata",
                "annotation": {"scope": "sample", "device": device, "values": metadata["values"]},
                "source": subject_source,
            }
        )
        for frame in frames_by_video[video_id]:
            frame_index = int(frame["frame_index"])
            ac_source = _source_for_frame(frame, "ac_mask_path")
            ac_mask_nonempty = _mask_nonempty(repo_root, str(frame["ac_mask_path"]))
            ac_mask_state = "nonempty" if ac_mask_nonempty else "empty"
            bbox = bbox_by_frame.get(frame_index)
            if bbox is None:
                bbox_state = "missing"
                bbox_label = "nerve_target_bbox_annotation_missing"
                boxes = None
                union = None
                clipped_union = None
                tracker = None
                bbox_source = {
                    "file": bbox_file,
                    "selector": f"frame_key={frame_index};record_presence=missing",
                }
            else:
                boxes = bbox["boxes_xywh"]
                union = bbox["union_bbox_xywh"]
                clipped_union = bbox["union_bbox_clipped_xywh"]
                tracker = bbox["tracker"]
                bbox_source = dict(bbox["source"])
                if boxes:
                    bbox_state = "nonempty"
                    bbox_label = "nerve_target_bbox_nonempty"
                else:
                    bbox_state = "explicit_empty"
                    bbox_label = "nerve_target_bbox_explicit_empty"
            consistency = _bbox_consistency(bbox_state, ac_mask_nonempty)
            bbox_source.update(
                {
                    "corroborating_file": str(frame["ac_mask_path"]),
                    "corroborating_selector": ac_source["selector"],
                }
            )
            outputs["evidence"].append(
                {
                    "evidence_id": f"{video_id}__nerve_bbox__f{frame_index:06d}",
                    "video_id": video_id,
                    "evidence_type": "nerve_target_bbox_annotation",
                    "frame_start": frame_index,
                    "frame_end": frame_index,
                    "label": bbox_label,
                    "annotation": {
                        "bbox_policy_id": BBOX_POLICY_ID,
                        "bbox_annotation_state": bbox_state,
                        "boxes_xywh": boxes,
                        "union_bbox_xywh": union,
                        "union_bbox_clipped_xywh": clipped_union,
                        "bbox_format": "xywh",
                        "tracker": tracker,
                        "ac_mask_state": ac_mask_state,
                        "annotation_consistency": consistency,
                        "bbox_localization_qa_eligible": consistency == "consistent_positive",
                    },
                    "source": bbox_source,
                }
            )
            outputs["evidence"].append(
                {
                    "evidence_id": f"{video_id}__nerve_ac_mask__f{frame_index:06d}",
                    "video_id": video_id,
                    "evidence_type": "nerve_target_mask",
                    "frame_start": frame_index,
                    "frame_end": frame_index,
                    "label": f"nerve_target_mask_{ac_mask_state}",
                    "annotation": {
                        "mask_path": frame["ac_mask_path"],
                        "mask_type": "active_contour_nerve_target",
                        "mask_format": "PNG",
                        "mask_nonempty": ac_mask_nonempty,
                        "bbox_policy_id": BBOX_POLICY_ID,
                    },
                    "source": ac_source,
                }
            )
            if frame.get("needle_mask_path"):
                needle_source = _source_for_frame(frame, "needle_mask_path")
                outputs["evidence"].append(
                    {
                        "evidence_id": f"{video_id}__needle_mask__f{frame_index:06d}",
                        "video_id": video_id,
                        "evidence_type": "needle_trajectory_mask",
                        "frame_start": frame_index,
                        "frame_end": frame_index,
                        "label": "needle_trajectory_available",
                        "annotation": {"mask_path": frame["needle_mask_path"], "mask_type": "needle_trajectory", "mask_format": "PNG"},
                        "source": needle_source,
                    }
                )
        for needle in needle_records:
            frame_index = int(needle["frame_index"])
            outputs["needle"].append(needle)
            outputs["evidence"].append(
                {
                    "evidence_id": f"{video_id}__needle_coordinates__f{frame_index:06d}",
                    "video_id": video_id,
                    "evidence_type": "needle_tip_tail_coordinates",
                    "frame_start": frame_index,
                    "frame_end": frame_index,
                    "label": "needle_coordinates_available",
                    "annotation": {"tip_start_xy": needle["tip_start_xy"], "tail_stop_xy": needle["tail_stop_xy"], "coordinate_format": "xy"},
                    "source": needle["source"],
                }
            )

    outputs["evidence"].sort(key=lambda row: (str(row["video_id"]), -1 if row["frame_start"] is None else int(row["frame_start"]), str(row["evidence_id"])))
    evidence_ids = [str(row["evidence_id"]) for row in outputs["evidence"]]
    if len(set(evidence_ids)) != len(evidence_ids):
        raise EvidenceBuildError("Duplicate evidence_id")
    for record in outputs["evidence"]:
        source_file = str(record["source"]["file"])
        if not (source_file.startswith(PUBLIC_ROOT.as_posix() + "/") or source_file.startswith("data/raw/")):
            raise EvidenceBuildError(f"Evidence source is not public: {source_file}")
        if not _repo_path(repo_root, source_file).is_file():
            raise EvidenceBuildError(f"Evidence source file is missing: {source_file}")
        corroborating_file = record["source"].get("corroborating_file")
        if corroborating_file and not _repo_path(repo_root, str(corroborating_file)).is_file():
            raise EvidenceBuildError(f"Evidence corroborating file is missing: {corroborating_file}")
    summary = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "complete",
        "source_root": PUBLIC_ROOT.as_posix(),
        "source_manifest_sha256": _sha256(repo_root / PUBLIC_ROOT / "source_manifest.json"),
        "videos": len(public_videos),
        "frames": len(frames),
        "bbox_records": len(outputs["bbox"]),
        "bbox_evidence_records": sum(
            row["evidence_type"] == "nerve_target_bbox_annotation"
            for row in outputs["evidence"]
        ),
        "bbox_annotation_states": dict(
            sorted(
                Counter(
                    row["annotation"]["bbox_annotation_state"]
                    for row in outputs["evidence"]
                    if row["evidence_type"] == "nerve_target_bbox_annotation"
                ).items()
            )
        ),
        "bbox_mask_consistency": dict(
            sorted(
                Counter(
                    row["annotation"]["annotation_consistency"]
                    for row in outputs["evidence"]
                    if row["evidence_type"] == "nerve_target_bbox_annotation"
                ).items()
            )
        ),
        "needle_coordinate_records": len(outputs["needle"]),
        "mask_index_records": len(outputs["mask_index"]),
        "evidence_records": len(outputs["evidence"]),
        "evidence_by_type": dict(sorted(Counter(row["evidence_type"] for row in outputs["evidence"]).items())),
    }
    outputs["videos"] = public_videos
    return outputs, summary


def write(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    outputs, summary = build(repo_root)
    annotation_root = repo_root / ANNOTATION_ROOT
    manifest_root = repo_root / MANIFEST_ROOT
    _atomic_write_jsonl(manifest_root / "videos.jsonl", outputs["videos"])
    _atomic_write_jsonl(annotation_root / "bbox_annotations.jsonl", outputs["bbox"])
    _atomic_write_jsonl(annotation_root / "needle_annotations.jsonl", outputs["needle"])
    _atomic_write_jsonl(annotation_root / "mask_index.jsonl", outputs["mask_index"])
    _atomic_write_jsonl(annotation_root / "subject_metadata.jsonl", outputs["subject"])
    policy_path = annotation_root / "bbox_evidence_policy.json"
    _atomic_write_json(policy_path, _bbox_policy())
    evidence_path = annotation_root / "evidence.jsonl"
    _atomic_write_jsonl(evidence_path, outputs["evidence"])
    summary["bbox_policy"] = policy_path.relative_to(repo_root).as_posix()
    summary["bbox_policy_sha256"] = _sha256(policy_path)
    summary["output"] = evidence_path.relative_to(repo_root).as_posix()
    summary["output_sha256"] = _sha256(evidence_path)
    summary["built_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _atomic_write_json(repo_root / MANIFEST_ROOT / "runs" / "evidence_build.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        print(json.dumps(write(args.repo_root), ensure_ascii=False, indent=2))
    except (EvidenceBuildError, KeyError, ValueError) as exc:
        print(f"Brachial evidence build failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
