"""Run the BUSV migration preflight without copying frames or writing manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError


DATASET_ID = "busv_breastvid"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_SPECS = (
    ("train", "imagenet_vid_train_15frames.json"),
    ("val", "imagenet_vid_val.json"),
)
PNG_NAME = re.compile(r"^\d{6}\.png$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug or "unnamed"


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value is not an object")
    return payload


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def run_dry_run(
    repo_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    source_root = repo_root / "Ultrasound video dataset" / "BUSV"
    source_manifest_root = repo_root / "data" / "sources" / DATASET_ID
    frame_root = source_root / "rawframes"
    destination = repo_root / "data" / "raw" / DATASET_ID / "frames"
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    bbox_source_anomalies: list[dict[str, Any]] = []

    def issue(code: str, message: str, **context: Any) -> None:
        errors.append({"code": code, "message": message, **context})

    def warn(code: str, message: str, **context: Any) -> None:
        warnings.append({"code": code, "message": message, **context})

    if not frame_root.is_dir():
        issue("missing_frame_root", "BUSV rawframes directory does not exist", path=str(frame_root))

    all_video_names: set[str] = set()
    all_video_ids: set[str] = set()
    referenced_paths: set[Path] = set()
    expected_sequence_dirs: set[Path] = set()
    sample_decode_paths: set[Path] = set()
    split_summaries: dict[str, dict[str, Any]] = {}
    source_summaries: list[dict[str, Any]] = []
    class_videos: Counter[str] = Counter()
    class_frames: Counter[str] = Counter()
    dimension_frames: Counter[str] = Counter()
    total_videos = 0
    total_images = 0
    total_annotations = 0
    selected_training_frames = 0
    negative_train_frame_sentinels = 0
    bbox_source_invalid = 0
    bbox_endpoint_reordered = 0
    bbox_boundary_clipped = 0
    bbox_normalized = 0
    bbox_filtered = 0
    bbox_area_mismatches = 0

    for split, filename in SOURCE_SPECS:
        annotation_path = source_manifest_root / filename
        if not annotation_path.is_file():
            issue("missing_annotation_json", "Annotation JSON does not exist", split=split, path=str(annotation_path))
            continue
        try:
            payload = _load_json(annotation_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            issue("invalid_annotation_json", str(exc), split=split, path=str(annotation_path))
            continue

        categories = payload.get("categories", [])
        videos = payload.get("videos", [])
        images = payload.get("images", [])
        annotations = payload.get("annotations", [])
        if not all(isinstance(rows, list) for rows in (categories, videos, images, annotations)):
            issue("invalid_json_collections", "categories/videos/images/annotations must all be arrays", split=split)
            continue

        category_by_id: dict[int, str] = {}
        for category in categories:
            try:
                category_id = int(category["id"])
                category_name = str(category["name"])
            except (KeyError, TypeError, ValueError):
                issue("invalid_category", "Category lacks a valid id or name", split=split, category=category)
                continue
            if category_id in category_by_id:
                issue("duplicate_category_id", "Category id is duplicated", split=split, category_id=category_id)
            category_by_id[category_id] = category_name

        video_by_id: dict[int, dict[str, Any]] = {}
        video_class: dict[int, str] = {}
        images_by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
        image_by_id: dict[int, dict[str, Any]] = {}
        split_classes: Counter[str] = Counter()

        for video in videos:
            try:
                source_video_id = int(video["id"])
                sequence_name = str(video["name"]).replace("\\", "/").strip("/")
            except (KeyError, TypeError, ValueError):
                issue("invalid_video", "Video lacks a valid id or name", split=split, video=video)
                continue
            if source_video_id in video_by_id:
                issue("duplicate_source_video_id", "Source video id is duplicated within a split", split=split, source_video_id=source_video_id)
                continue
            parts = sequence_name.split("/")
            if len(parts) != 2 or not all(parts):
                issue("invalid_sequence_name", "Expected <class>/<sequence> video name", split=split, source_sequence=sequence_name)
                continue
            category_name = parts[0]
            if category_name not in category_by_id.values():
                issue("unknown_sequence_category", "Sequence path uses a category absent from categories", split=split, source_sequence=sequence_name)
            if sequence_name in all_video_names:
                issue("duplicate_sequence_across_splits", "Sequence occurs more than once across source JSON files", split=split, source_sequence=sequence_name)
            all_video_names.add(sequence_name)
            canonical_id = f"{DATASET_ID}__{_slug(split)}__{_slug(sequence_name)}"
            if canonical_id in all_video_ids:
                issue("duplicate_canonical_video_id", "Canonical video_id collision", split=split, video_id=canonical_id)
            all_video_ids.add(canonical_id)
            video_by_id[source_video_id] = video
            video_class[source_video_id] = category_name
            split_classes[category_name] += 1
            class_videos[category_name] += 1
            sequence_dir = frame_root.joinpath(*parts)
            expected_sequence_dirs.add(sequence_dir.resolve())
            if not sequence_dir.is_dir():
                issue("missing_sequence_dir", "Sequence directory does not exist", split=split, source_sequence=sequence_name)

            train_frames = video.get("vid_train_frames", [])
            if not isinstance(train_frames, list):
                issue("invalid_vid_train_frames", "vid_train_frames must be an array", split=split, source_sequence=sequence_name)
            else:
                selected_training_frames += sum(isinstance(value, int) and value >= 0 for value in train_frames)
                negative_train_frame_sentinels += sum(isinstance(value, int) and value < 0 for value in train_frames)

        for image in images:
            try:
                image_id = int(image["id"])
                source_video_id = int(image["video_id"])
                frame_id = int(image["frame_id"])
                file_name = str(image["file_name"]).replace("\\", "/").strip("/")
                width = int(image["width"])
                height = int(image["height"])
            except (KeyError, TypeError, ValueError):
                issue("invalid_image_record", "Image record lacks required typed fields", split=split, image=image)
                continue
            if image_id in image_by_id:
                issue("duplicate_image_id", "Image id is duplicated within a split", split=split, image_id=image_id)
                continue
            image_by_id[image_id] = image
            if source_video_id not in video_by_id:
                issue("image_unknown_video", "Image references an unknown video_id", split=split, image_id=image_id, source_video_id=source_video_id)
                continue
            images_by_video[source_video_id].append(image)
            sequence_name = str(video_by_id[source_video_id]["name"]).replace("\\", "/").strip("/")
            expected_name = f"{sequence_name}/{frame_id:06d}.png"
            if file_name != expected_name:
                issue("noncanonical_source_filename", "Image filename does not match sequence and frame_id", split=split, image_id=image_id, actual=file_name, expected=expected_name)
            relative_path = Path(file_name)
            image_path = frame_root / relative_path
            if not _inside(image_path, frame_root):
                issue("image_path_escape", "Image path escapes rawframes", split=split, image_id=image_id, file_name=file_name)
                continue
            resolved = image_path.resolve()
            if resolved in referenced_paths:
                issue("duplicate_image_path", "A PNG is referenced more than once", split=split, image_id=image_id, file_name=file_name)
            referenced_paths.add(resolved)
            if not image_path.is_file():
                issue("missing_image", "Referenced PNG does not exist", split=split, image_id=image_id, file_name=file_name)
                continue
            if not PNG_NAME.fullmatch(image_path.name):
                issue("invalid_png_name", "Frame filename is not six digits followed by .png", split=split, image_id=image_id, file_name=file_name)
            try:
                with Image.open(image_path) as opened:
                    actual_size = opened.size
                    actual_format = opened.format
                if actual_format != "PNG":
                    issue("wrong_image_format", "A .png file is not encoded as PNG", split=split, image_id=image_id, file_name=file_name, actual_format=actual_format)
                if actual_size != (width, height):
                    issue("dimension_mismatch", "JSON dimensions disagree with PNG header", split=split, image_id=image_id, file_name=file_name, json_size=[width, height], actual_size=list(actual_size))
            except (OSError, UnidentifiedImageError) as exc:
                issue("unreadable_image_header", str(exc), split=split, image_id=image_id, file_name=file_name)
            dimension_frames[f"{width}x{height}"] += 1
            category_name = video_class[source_video_id]
            class_frames[category_name] += 1

        for source_video_id, video in video_by_id.items():
            sequence_name = str(video["name"]).replace("\\", "/").strip("/")
            sequence_images = sorted(images_by_video.get(source_video_id, []), key=lambda row: int(row["frame_id"]))
            if not sequence_images:
                issue("sequence_without_images", "Video has no image records", split=split, source_sequence=sequence_name)
                continue
            frame_ids = [int(row["frame_id"]) for row in sequence_images]
            if len(frame_ids) != len(set(frame_ids)):
                issue("duplicate_frame_id", "Sequence contains duplicate frame_id values", split=split, source_sequence=sequence_name)
            expected_ids = list(range(len(frame_ids)))
            if frame_ids != expected_ids:
                issue("noncontiguous_frame_ids", "Sequence frame_id values are not zero-based and contiguous", split=split, source_sequence=sequence_name, first=frame_ids[0], last=frame_ids[-1], count=len(frame_ids))
            sizes = {(int(row["width"]), int(row["height"])) for row in sequence_images}
            if len(sizes) != 1:
                issue("mixed_sequence_dimensions", "JSON reports mixed dimensions within a sequence", split=split, source_sequence=sequence_name, sizes=[list(size) for size in sorted(sizes)])

            sample_positions = {0, len(sequence_images) - 1}
            if len(sequence_images) > 2:
                seed = int(hashlib.sha256(f"{split}/{sequence_name}".encode("utf-8")).hexdigest()[:16], 16)
                sample_positions.add(random.Random(seed).randrange(1, len(sequence_images) - 1))
            for position in sample_positions:
                file_name = str(sequence_images[position]["file_name"]).replace("\\", "/").strip("/")
                sample_decode_paths.add((frame_root / Path(file_name)).resolve())

        seen_annotation_ids: set[int] = set()
        for annotation in annotations:
            try:
                annotation_id = int(annotation["id"])
                source_video_id = int(annotation["video_id"])
                image_id = int(annotation["image_id"])
                category_id = int(annotation["category_id"])
                bbox = annotation["bbox"]
            except (KeyError, TypeError, ValueError):
                issue("invalid_annotation", "Annotation lacks required typed fields", split=split, annotation=annotation)
                continue
            if annotation_id in seen_annotation_ids:
                issue("duplicate_annotation_id", "Annotation id is duplicated within a split", split=split, annotation_id=annotation_id)
            seen_annotation_ids.add(annotation_id)
            image = image_by_id.get(image_id)
            if source_video_id not in video_by_id:
                issue("annotation_unknown_video", "Annotation references an unknown video", split=split, annotation_id=annotation_id)
            if image is None:
                issue("annotation_unknown_image", "Annotation references an unknown image", split=split, annotation_id=annotation_id)
                continue
            if int(image["video_id"]) != source_video_id:
                issue("annotation_video_mismatch", "Annotation video_id disagrees with its image", split=split, annotation_id=annotation_id)
            category_name = category_by_id.get(category_id)
            if category_name is None:
                issue("annotation_unknown_category", "Annotation references an unknown category", split=split, annotation_id=annotation_id)
            elif video_class.get(source_video_id) != category_name:
                issue("annotation_category_mismatch", "Annotation category disagrees with sequence path", split=split, annotation_id=annotation_id)
            if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in bbox):
                issue("invalid_bbox", "bbox must contain four numeric values", split=split, annotation_id=annotation_id)
                continue
            x, y, width, height = (float(value) for value in bbox)
            image_width, image_height = int(image["width"]), int(image["height"])
            source_is_valid = (
                x >= 0
                and y >= 0
                and width > 0
                and height > 0
                and x + width <= image_width
                and y + height <= image_height
            )
            if not source_is_valid:
                bbox_source_invalid += 1
                left, right = sorted((x, x + width))
                top, bottom = sorted((y, y + height))
                reordered = width < 0 or height < 0
                clipped_left = max(0.0, min(float(image_width), left))
                clipped_right = max(0.0, min(float(image_width), right))
                clipped_top = max(0.0, min(float(image_height), top))
                clipped_bottom = max(0.0, min(float(image_height), bottom))
                clipped = (
                    clipped_left != left
                    or clipped_right != right
                    or clipped_top != top
                    or clipped_bottom != bottom
                )
                normalized_width = clipped_right - clipped_left
                normalized_height = clipped_bottom - clipped_top
                normalized_bbox = [
                    clipped_left,
                    clipped_top,
                    normalized_width,
                    normalized_height,
                ]
                if reordered:
                    bbox_endpoint_reordered += 1
                if clipped:
                    bbox_boundary_clipped += 1
                if normalized_width <= 0 or normalized_height <= 0:
                    action = "filtered_zero_area_after_normalization"
                    bbox_filtered += 1
                    warn(
                        "bbox_filtered",
                        "bbox remains zero-area after endpoint normalization and clipping",
                        split=split,
                        annotation_id=annotation_id,
                        bbox=bbox,
                        image_size=[image_width, image_height],
                    )
                else:
                    action = "normalized"
                    bbox_normalized += 1
                bbox_source_anomalies.append(
                    {
                        "split": split,
                        "source_json": filename,
                        "annotation_id": annotation_id,
                        "source_video_id": source_video_id,
                        "source_image_id": image_id,
                        "source_frame_index": int(image["frame_id"]),
                        "source_sequence": str(video_by_id[source_video_id]["name"]),
                        "image_size": [image_width, image_height],
                        "raw_bbox": bbox,
                        "raw_area": annotation.get("area"),
                        "normalized_bbox": normalized_bbox if action == "normalized" else None,
                        "normalized_area": normalized_width * normalized_height if action == "normalized" else None,
                        "endpoint_reordered": reordered,
                        "boundary_clipped": clipped,
                        "action": action,
                    }
                )
            area = annotation.get("area")
            if isinstance(area, (int, float)) and not isinstance(area, bool) and abs(float(area) - width * height) > 1e-6:
                bbox_area_mismatches += 1
                warn("bbox_area_mismatch", "annotation area differs from bbox width * height", split=split, annotation_id=annotation_id, area=area, bbox_area=width * height)

        true_train_flags = sum(bool(image.get("is_vid_train_frame")) for image in images)
        split_summaries[split] = {
            "videos": len(videos),
            "images": len(images),
            "annotations": len(annotations),
            "classes": dict(sorted(split_classes.items())),
            "is_vid_train_frame_true": true_train_flags,
        }
        source_summaries.append(
            {
                "path": _relative(annotation_path, repo_root),
                "split": split,
                "size_bytes": annotation_path.stat().st_size,
                "sha256": _sha256(annotation_path),
                "videos": len(videos),
                "images": len(images),
                "annotations": len(annotations),
            }
        )
        total_videos += len(videos)
        total_images += len(images)
        total_annotations += len(annotations)

    for path in sorted(sample_decode_paths):
        if not path.is_file():
            continue
        try:
            with Image.open(path) as opened:
                opened.load()
        except (OSError, UnidentifiedImageError) as exc:
            issue("sample_decode_failed", str(exc), path=_relative(path, repo_root))

    actual_pngs = {path.resolve() for path in frame_root.rglob("*.png") if path.is_file()} if frame_root.is_dir() else set()
    missing_references = referenced_paths - actual_pngs
    orphan_pngs = actual_pngs - referenced_paths
    for path in sorted(missing_references):
        issue("referenced_png_missing", "JSON-referenced PNG is absent", path=str(path))
    for path in sorted(orphan_pngs):
        issue("orphan_png", "PNG exists but is not referenced by either JSON", path=_relative(path, repo_root))

    actual_sequence_dirs: set[Path] = set()
    non_png_files: list[str] = []
    if frame_root.is_dir():
        for class_dir in (path for path in frame_root.iterdir() if path.is_dir()):
            for sequence_dir in (path for path in class_dir.iterdir() if path.is_dir()):
                actual_sequence_dirs.add(sequence_dir.resolve())
        non_png_files = [
            _relative(path, repo_root)
            for path in frame_root.rglob("*")
            if path.is_file() and path.suffix.casefold() != ".png"
        ]
    for path in sorted(actual_sequence_dirs - expected_sequence_dirs):
        issue("orphan_sequence_dir", "Sequence directory is absent from source JSON files", path=_relative(path, repo_root))
    for path in sorted(expected_sequence_dirs - actual_sequence_dirs):
        issue("missing_sequence_dir", "JSON sequence directory is absent on disk", path=str(path))
    if non_png_files:
        warn("non_png_source_files", "Non-PNG files exist beneath rawframes", count=len(non_png_files), examples=non_png_files[:20])

    if destination.exists():
        existing_entries = sum(1 for _ in destination.iterdir()) if destination.is_dir() else None
        issue("destination_exists", "Canonical BUSV frames destination already exists; promotion must not overwrite it", path=str(destination), entries=existing_entries)

    total_bytes = sum(path.stat().st_size for path in actual_pngs)
    checks = {
        "annotation_json_parsed": not any(row["code"] in {"missing_annotation_json", "invalid_annotation_json", "invalid_json_collections"} for row in errors),
        "unique_canonical_video_ids": not any(row["code"] == "duplicate_canonical_video_id" for row in errors),
        "train_val_sequences_disjoint": not any(row["code"] == "duplicate_sequence_across_splits" for row in errors),
        "json_png_sets_match": not missing_references and not orphan_pngs,
        "zero_based_contiguous_frame_ids": not any(row["code"] == "noncontiguous_frame_ids" for row in errors),
        "single_dimension_per_sequence": not any(row["code"] in {"mixed_sequence_dimensions", "dimension_mismatch"} for row in errors),
        "all_png_headers_readable": not any(row["code"] in {"unreadable_image_header", "wrong_image_format"} for row in errors),
        "sample_frames_fully_decodable": not any(row["code"] == "sample_decode_failed" for row in errors),
        "annotation_foreign_keys_valid": not any(row["code"] in {"annotation_unknown_video", "annotation_unknown_image", "annotation_unknown_category", "annotation_video_mismatch"} for row in errors),
        "annotation_categories_match_sequences": not any(row["code"] == "annotation_category_mismatch" for row in errors),
        "source_bboxes_strictly_valid": bbox_source_invalid == 0,
        "bbox_policy_produces_only_valid_boxes": bbox_filtered + bbox_normalized == bbox_source_invalid,
        "canonical_destination_absent": not destination.exists(),
    }
    generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "mode": "dry_run",
        "generated_at": generated_at,
        "status": "passed" if not errors else "failed",
        "repo_root": str(repo_root),
        "source_root": _relative(source_root, repo_root),
        "planned_destination": _relative(destination, repo_root),
        "writes_performed": {
            "frames_copied": 0,
            "manifests_written": 0,
            "source_modified": False,
            "dry_run_report_only": True,
        },
        "source_files": source_summaries,
        "inventory": {
            "videos": total_videos,
            "frames": total_images,
            "annotations": total_annotations,
            "sequence_directories": len(actual_sequence_dirs),
            "png_files": len(actual_pngs),
            "png_size_bytes": total_bytes,
            "png_size_gib": round(total_bytes / (1024**3), 3),
            "classes_by_video": dict(sorted(class_videos.items())),
            "classes_by_frame": dict(sorted(class_frames.items())),
            "frame_dimensions": dict(sorted(dimension_frames.items())),
            "splits": split_summaries,
            "sample_frames_fully_decoded": len(sample_decode_paths),
            "negative_vid_train_frame_sentinels": negative_train_frame_sentinels,
            "nonnegative_vid_train_frame_entries": selected_training_frames,
        },
        "checks": checks,
        "validation_counts": {
            "missing_referenced_pngs": len(missing_references),
            "orphan_pngs": len(orphan_pngs),
            "non_png_files_under_rawframes": len(non_png_files),
            "bbox_source_anomalies": bbox_source_invalid,
            "bbox_normalized": bbox_normalized,
            "bbox_endpoint_reordered": bbox_endpoint_reordered,
            "bbox_boundary_clipped": bbox_boundary_clipped,
            "bbox_filtered": bbox_filtered,
            "bbox_area_mismatches": bbox_area_mismatches,
            "errors": len(errors),
            "warnings": len(warnings),
        },
        "hash_policy": {
            "annotation_json": "sha256_computed",
            "frame_sequences": "deferred_to_stage_copy_to_avoid_an_extra_full_read_of_27.49_GiB",
        },
        "bbox_policy": {
            "raw_annotations_modified": False,
            "normalization": "sort x/x+width and y/y+height endpoints, then clip to image bounds",
            "area": "recomputed from normalized width and height",
            "filter": "drop only boxes with non-positive area after normalization and clipping",
        },
        "warnings": warnings,
        "errors_file": f"data/manifests/frames_v1/{DATASET_ID}/runs/dry_run_errors.jsonl",
        "bbox_source_anomalies_file": f"data/manifests/frames_v1/{DATASET_ID}/runs/bbox_source_anomalies.jsonl",
    }
    return report, errors, bbox_source_anomalies


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(f"data/manifests/frames_v1/{DATASET_ID}/runs/dry_run.json"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo_root = args.repo_root.resolve()
    report_path = args.report if args.report.is_absolute() else repo_root / args.report
    errors_path = report_path.with_name("dry_run_errors.jsonl")
    bbox_anomalies_path = report_path.with_name("bbox_source_anomalies.jsonl")
    report, errors, bbox_source_anomalies = run_dry_run(repo_root)
    _atomic_write_json(report_path, report)
    _atomic_write_jsonl(errors_path, errors)
    _atomic_write_jsonl(bbox_anomalies_path, bbox_source_anomalies)
    print(json.dumps({
        "dataset": report["dataset"],
        "status": report["status"],
        "videos": report["inventory"]["videos"],
        "frames": report["inventory"]["frames"],
        "annotations": report["inventory"]["annotations"],
        "errors": report["validation_counts"]["errors"],
        "warnings": report["validation_counts"]["warnings"],
        "report": str(report_path),
    }, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
