"""Derived evidence for Brachial Plexus US QA generation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from usvqa.paths import repository_path
from usvqa.qa.jsonl import read_jsonl


DATASET_ID = "brachial_plexus_us"
MASK_BINARIZATION_THRESHOLD = 128
DEFAULT_VIDEOS = Path("data/manifests/frames_v1/brachial_plexus_us/videos.jsonl")
DEFAULT_FRAMES = Path("data/manifests/frames_v1/brachial_plexus_us/frame_index.jsonl")
DEFAULT_BASE_EVIDENCE = Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/evidence.jsonl")
DEFAULT_NEEDLE_ANNOTATIONS = Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/needle_annotations.jsonl")
DEFAULT_OUTPUT = Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/derived_evidence.jsonl")


def _repo_path(repo_root: Path, value: str) -> Path:
    return repository_path(repo_root, value)


def _binary_mask(source: Image.Image) -> Image.Image:
    return source.convert("L").point(
        lambda value: 255 if value >= MASK_BINARIZATION_THRESHOLD else 0,
        mode="1",
    )


def _mask_stats(path: Path) -> dict[str, Any]:
    with Image.open(path) as source:
        mask = _binary_mask(source)
        width, height = mask.size
        bbox = mask.getbbox()
        histogram = mask.histogram()
        area = int(sum(histogram[1:]))
        if not bbox or area == 0:
            return {
                "width": width,
                "height": height,
                "area_pixels": 0,
                "bbox_xyxy": None,
                "centroid_xy": None,
            }
        return {
            "width": width,
            "height": height,
            "area_pixels": area,
            "bbox_xyxy": list(bbox),
            "bbox_center_xy": [(bbox[0] + bbox[2] - 1) / 2, (bbox[1] + bbox[3] - 1) / 2],
        }


def _needle_geometry(
    target_path: Path,
    needle_path: Path,
    tip_xy: list[float],
) -> dict[str, Any]:
    with Image.open(target_path) as source:
        target = _binary_mask(source)
    with Image.open(needle_path) as source:
        needle = _binary_mask(source)
    if target.size != needle.size:
        raise ValueError(f"Target and needle mask sizes differ: {target_path} {needle_path}")
    width, height = target.size
    target_bbox = target.getbbox()
    needle_area = int(sum(needle.histogram()[1:]))
    target_area = int(sum(target.histogram()[1:]))
    if not target_bbox or target_area == 0 or needle_area == 0:
        raise ValueError(f"Joint geometry requires nonempty masks: {target_path} {needle_path}")
    target_pixels = target.load()
    tip_x, tip_y = float(tip_xy[0]), float(tip_xy[1])
    minimum_squared = math.inf
    for y in range(target_bbox[1], target_bbox[3]):
        for x in range(target_bbox[0], target_bbox[2]):
            if target_pixels[x, y]:
                squared = (x - tip_x) ** 2 + (y - tip_y) ** 2
                if squared < minimum_squared:
                    minimum_squared = squared
    overlap = ImageChops.logical_and(target, needle)
    overlap_pixels = int(sum(overlap.histogram()[1:]))
    return {
        "needle_area_pixels": needle_area,
        "target_area_pixels": target_area,
        "tip_to_target_distance_normalized": math.sqrt(minimum_squared) / math.hypot(width, height),
        "overlap_pixels": overlap_pixels,
        "overlap_needle_ratio": overlap_pixels / needle_area,
    }


def _valid_point(point: Any, width: int, height: int) -> bool:
    return (
        isinstance(point, list)
        and len(point) == 2
        and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in point)
        and 0 <= float(point[0]) <= width
        and 0 <= float(point[1]) <= height
    )


def _runs(states: list[int | None], value: int) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    start: int | None = None
    for index, state in enumerate(states + [None]):
        if state == value and start is None:
            start = index
        elif state != value and start is not None:
            result.append((start, index - 1))
            start = None
    return result


def _duration(start: int, end: int, fps: float) -> float:
    return (end - start + 1) / fps


def _state_name(value: int | None) -> str:
    if value == 1:
        return "positive"
    if value == 0:
        return "negative"
    return "unknown"


def build_derived_evidence(
    repo_root: Path,
    profile: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Materialize the six planned evidence families from canonical frame evidence."""
    repo_root = repo_root.resolve()
    videos = read_jsonl(repo_root / DEFAULT_VIDEOS)
    frames = read_jsonl(repo_root / DEFAULT_FRAMES)
    base = read_jsonl(repo_root / DEFAULT_BASE_EVIDENCE)
    needle_annotations = read_jsonl(repo_root / DEFAULT_NEEDLE_ANNOTATIONS)
    stable_seconds = float(profile["stable_window_duration_sec"])
    overlap_min_pixels = int(profile["overlap_min_pixels"])
    overlap_min_ratio = float(profile["overlap_min_needle_ratio"])
    closest_epsilon = float(profile["closest_approach_epsilon"])
    if stable_seconds <= 0:
        raise ValueError("stable_window_duration_sec must be positive")

    video_by_id = {str(row["video_id"]): row for row in videos}
    frames_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        frames_by_video[str(frame["video_id"])].append(frame)
    bbox_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    mask_evidence_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for row in base:
        if row["evidence_type"] == "nerve_target_bbox_annotation":
            bbox_by_key[(str(row["video_id"]), int(row["frame_start"]))] = row
        elif row["evidence_type"] == "nerve_target_mask":
            mask_evidence_by_key[(str(row["video_id"]), int(row["frame_start"]))] = row
    needle_by_key = {
        (str(row["video_id"]), int(row["frame_index"])): row
        for row in needle_annotations
    }

    derived: list[dict[str, Any]] = []
    report_counts: Counter[str] = Counter()
    stable_target_videos = 0
    stable_joint_videos = 0

    for video_id in sorted(video_by_id):
        video = video_by_id[video_id]
        fps = float(video["fps"])
        video_frames = sorted(frames_by_video[video_id], key=lambda row: int(row["frame_index"]))
        target_states: list[int | None] = []
        geometry_ids: list[str] = []
        temporal_ids: list[str] = []
        target_stats: list[dict[str, Any]] = []

        for frame in video_frames:
            index = int(frame["frame_index"])
            bbox = bbox_by_key[(video_id, index)]
            mask_evidence = mask_evidence_by_key[(video_id, index)]
            consistency = str(bbox["annotation"]["annotation_consistency"])
            state: int | None = 1 if consistency == "consistent_positive" else 0 if consistency == "consistent_empty" else None
            target_states.append(state)
            stats = _mask_stats(_repo_path(repo_root, str(frame["ac_mask_path"])))
            target_stats.append(stats)
            evidence_id = f"{video_id}__nerve_target_geometry__f{index:06d}"
            geometry_ids.append(evidence_id)
            derived.append(
                {
                    "evidence_id": evidence_id,
                    "video_id": video_id,
                    "evidence_type": "nerve_target_geometry",
                    "frame_start": index,
                    "frame_end": index,
                    "label": f"target_localizability_{_state_name(state)}",
                    "annotation": {
                        "localizable_state": state,
                        "annotation_consistency": consistency,
                        "qa_eligible": state == 1,
                        "mask_path": frame["ac_mask_path"],
                        "mask_area_pixels": stats["area_pixels"],
                        "mask_bbox_xyxy": stats["bbox_xyxy"],
                        "mask_bbox_center_xy": stats.get("bbox_center_xy"),
                        "union_bbox_xywh": bbox["annotation"].get("union_bbox_clipped_xywh"),
                        "source_evidence_ids": [bbox["evidence_id"], mask_evidence["evidence_id"]],
                    },
                    "source": {
                        "file": str(frame["ac_mask_path"]),
                        "selector": f"video_id={video_id};frame_index={index};derived=target_geometry",
                    },
                }
            )
            report_counts["nerve_target_geometry"] += 1

        positive_runs = _runs(target_states, 1)
        negative_runs = _runs(target_states, 0)
        stable_runs = [run for run in positive_runs if _duration(run[0], run[1], fps) >= stable_seconds]
        if stable_runs:
            stable_target_videos += 1
        stable_confirmation_frames = {
            start + max(0, math.ceil(stable_seconds * fps) - 1)
            for start, end in stable_runs
            if start + max(0, math.ceil(stable_seconds * fps) - 1) <= end
        }
        current_positive_start: int | None = None
        prior_positive = False
        prior_unknown = False
        prior_stable = False
        for index, state in enumerate(target_states):
            if state == 1:
                if current_positive_start is None:
                    current_positive_start = index
                run_duration = _duration(current_positive_start, index, fps)
            else:
                current_positive_start = None
                run_duration = 0.0
            stable = state == 1 and run_duration >= stable_seconds
            first_confirmation = index in stable_confirmation_frames and not prior_stable
            re_confirmation = index in stable_confirmation_frames and prior_stable
            lost = state == 0 and index > 0 and target_states[index - 1] == 1
            evidence_id = f"{video_id}__nerve_target_temporal__f{index:06d}"
            temporal_ids.append(evidence_id)
            derived.append(
                {
                    "evidence_id": evidence_id,
                    "video_id": video_id,
                    "evidence_type": "nerve_target_temporal_window",
                    "frame_start": index,
                    "frame_end": index,
                    "label": "causal_target_state",
                    "annotation": {
                        "localizable_state": state,
                        "current_positive_run_start": current_positive_start,
                        "current_positive_run_duration_sec": run_duration,
                        "stable_localizable": stable,
                        "prior_localizable": prior_positive,
                        "prior_unknown": prior_unknown,
                        "first_stable_confirmation": first_confirmation,
                        "stable_relocalizable_confirmation": re_confirmation,
                        "lost_localizability": lost,
                        "stable_window_duration_sec": stable_seconds,
                        "source_evidence_ids": [geometry_ids[index]],
                    },
                    "source": {
                        "file": DEFAULT_OUTPUT.as_posix(),
                        "selector": f"video_id={video_id};frame_index={index};derived=target_temporal",
                    },
                }
            )
            report_counts["nerve_target_temporal_window"] += 1
            prior_positive = prior_positive or state == 1
            prior_unknown = prior_unknown or state is None
            prior_stable = prior_stable or stable

        summary_id = f"{video_id}__nerve_target_video_summary"
        transitions = Counter(
            f"{_state_name(left)}_to_{_state_name(right)}"
            for left, right in zip(target_states, target_states[1:])
            if left != right
        )
        derived.append(
            {
                "evidence_id": summary_id,
                "video_id": video_id,
                "evidence_type": "nerve_target_video_summary",
                "frame_start": 0,
                "frame_end": int(video["num_frames"]) - 1,
                "label": "target_video_summary",
                "annotation": {
                    "state_counts": dict(Counter(_state_name(value) for value in target_states)),
                    "positive_runs": [{"start": a, "end": b, "duration_sec": _duration(a, b, fps)} for a, b in positive_runs],
                    "negative_runs": [{"start": a, "end": b, "duration_sec": _duration(a, b, fps)} for a, b in negative_runs],
                    "stable_runs": [{"start": a, "end": b, "duration_sec": _duration(a, b, fps)} for a, b in stable_runs],
                    "transitions": dict(transitions),
                    "complete_auditable_coverage": all(value is not None for value in target_states),
                    "source_evidence_ids": geometry_ids + temporal_ids,
                },
                "source": {
                    "file": DEFAULT_OUTPUT.as_posix(),
                    "selector": f"video_id={video_id};derived=target_video_summary",
                },
            }
        )
        report_counts["nerve_target_video_summary"] += 1

        if int(video.get("needle_mask_count", 0)) <= 0:
            continue

        joint_states: list[int | None] = []
        joint_geometry_ids: list[str] = []
        joint_temporal_ids: list[str] = []
        distances: list[float | None] = []
        overlap_states: list[bool | None] = []
        for frame, target_state, target_geometry_id in zip(video_frames, target_states, geometry_ids):
            index = int(frame["frame_index"])
            coordinate = needle_by_key.get((video_id, index))
            needle_path_value = frame.get("needle_mask_path")
            needle_state: int | None = None
            coordinate_state = "missing"
            needle_mask_state = "missing"
            annotation: dict[str, Any] = {
                "target_localizable_state": target_state,
                "needle_clear_state": None,
                "joint_clear_state": None,
                "target_mask_path": frame["ac_mask_path"],
                "needle_mask_path": needle_path_value,
                "source_evidence_ids": [target_geometry_id],
            }
            if needle_path_value:
                needle_stats = _mask_stats(_repo_path(repo_root, str(needle_path_value)))
                needle_mask_state = "nonempty" if needle_stats["area_pixels"] > 0 else "empty"
                annotation["needle_mask_area_pixels"] = needle_stats["area_pixels"]
            if coordinate is not None:
                tip = coordinate.get("tip_start_xy")
                tail = coordinate.get("tail_stop_xy")
                if _valid_point(tip, int(video["width"]), int(video["height"])) and _valid_point(
                    tail, int(video["width"]), int(video["height"])
                ):
                    coordinate_state = "valid_in_bounds"
                    annotation["tip_start_xy"] = tip
                    annotation["tail_stop_xy"] = tail
                else:
                    coordinate_state = "invalid"
            if needle_mask_state == "nonempty" and coordinate_state == "valid_in_bounds":
                needle_state = 1
            joint_state: int | None
            if target_state is None or needle_state is None:
                joint_state = None
            elif target_state == 1 and needle_state == 1:
                joint_state = 1
            else:
                joint_state = 0
            annotation.update(
                {
                    "needle_mask_state": needle_mask_state,
                    "tip_tail_coordinate_state": coordinate_state,
                    "needle_clear_state": needle_state,
                    "joint_clear_state": joint_state,
                }
            )
            distance: float | None = None
            overlap_state: bool | None = None
            if joint_state == 1 and coordinate is not None and needle_path_value:
                values = _needle_geometry(
                    _repo_path(repo_root, str(frame["ac_mask_path"])),
                    _repo_path(repo_root, str(needle_path_value)),
                    coordinate["tip_start_xy"],
                )
                annotation.update(values)
                distance = float(values["tip_to_target_distance_normalized"])
                overlap_state = (
                    int(values["overlap_pixels"]) >= overlap_min_pixels
                    and float(values["overlap_needle_ratio"]) >= overlap_min_ratio
                )
                annotation["geometry_overlap"] = overlap_state
                annotation["source_evidence_ids"].append(
                    f"{video_id}__needle_coordinates__f{index:06d}"
                )
                annotation["source_evidence_ids"].append(
                    f"{video_id}__needle_mask__f{index:06d}"
                )
            distances.append(distance)
            overlap_states.append(overlap_state)
            joint_states.append(joint_state)
            evidence_id = f"{video_id}__needle_target_geometry__f{index:06d}"
            joint_geometry_ids.append(evidence_id)
            derived.append(
                {
                    "evidence_id": evidence_id,
                    "video_id": video_id,
                    "evidence_type": "needle_target_geometry",
                    "frame_start": index,
                    "frame_end": index,
                    "label": f"joint_visibility_{_state_name(joint_state)}",
                    "annotation": annotation,
                    "source": {
                        "file": str(needle_path_value or frame["ac_mask_path"]),
                        "selector": f"video_id={video_id};frame_index={index};derived=needle_target_geometry",
                    },
                }
            )
            report_counts["needle_target_geometry"] += 1

        joint_runs = _runs(joint_states, 1)
        stable_joint_runs = [run for run in joint_runs if _duration(run[0], run[1], fps) >= stable_seconds]
        if stable_joint_runs:
            stable_joint_videos += 1
        joint_confirmation_frames = {
            start + max(0, math.ceil(stable_seconds * fps) - 1)
            for start, end in stable_joint_runs
            if start + max(0, math.ceil(stable_seconds * fps) - 1) <= end
        }
        current_joint_start: int | None = None
        prior_stable_joint = False
        minimum_prior_distance = math.inf
        prior_overlap = False
        for index, joint_state in enumerate(joint_states):
            if joint_state == 1:
                if current_joint_start is None:
                    current_joint_start = index
                run_duration = _duration(current_joint_start, index, fps)
            else:
                current_joint_start = None
                run_duration = 0.0
            stable_joint = joint_state == 1 and run_duration >= stable_seconds
            distance = distances[index]
            closest = distance is not None and minimum_prior_distance < math.inf and distance <= minimum_prior_distance - closest_epsilon
            overlap_state = overlap_states[index]
            new_overlap = overlap_state is True and not prior_overlap
            evidence_id = f"{video_id}__needle_target_temporal__f{index:06d}"
            joint_temporal_ids.append(evidence_id)
            derived.append(
                {
                    "evidence_id": evidence_id,
                    "video_id": video_id,
                    "evidence_type": "needle_target_temporal_window",
                    "frame_start": index,
                    "frame_end": index,
                    "label": "causal_needle_target_state",
                    "annotation": {
                        "joint_clear_state": joint_state,
                        "current_joint_run_start": current_joint_start,
                        "current_joint_run_duration_sec": run_duration,
                        "stable_joint": stable_joint,
                        "first_stable_joint_confirmation": index in joint_confirmation_frames and not prior_stable_joint,
                        "tip_to_target_distance_normalized": distance,
                        "minimum_prior_distance_normalized": None if minimum_prior_distance == math.inf else minimum_prior_distance,
                        "new_prefix_closest_approach": closest,
                        "geometry_overlap": overlap_state,
                        "new_geometry_overlap": new_overlap,
                        "stable_window_duration_sec": stable_seconds,
                        "closest_approach_epsilon": closest_epsilon,
                        "overlap_min_pixels": overlap_min_pixels,
                        "overlap_min_needle_ratio": overlap_min_ratio,
                        "source_evidence_ids": [joint_geometry_ids[index]],
                    },
                    "source": {
                        "file": DEFAULT_OUTPUT.as_posix(),
                        "selector": f"video_id={video_id};frame_index={index};derived=needle_target_temporal",
                    },
                }
            )
            report_counts["needle_target_temporal_window"] += 1
            prior_stable_joint = prior_stable_joint or stable_joint
            if distance is not None:
                minimum_prior_distance = min(minimum_prior_distance, distance)
            if overlap_state is not None:
                prior_overlap = overlap_state

        derived.append(
            {
                "evidence_id": f"{video_id}__needle_target_video_summary",
                "video_id": video_id,
                "evidence_type": "needle_target_video_summary",
                "frame_start": 0,
                "frame_end": int(video["num_frames"]) - 1,
                "label": "needle_target_video_summary",
                "annotation": {
                    "joint_state_counts": dict(Counter(_state_name(value) for value in joint_states)),
                    "joint_runs": [{"start": a, "end": b, "duration_sec": _duration(a, b, fps)} for a, b in joint_runs],
                    "stable_joint_runs": [{"start": a, "end": b, "duration_sec": _duration(a, b, fps)} for a, b in stable_joint_runs],
                    "valid_distance_count": sum(value is not None for value in distances),
                    "overlap_frame_count": sum(value is True for value in overlap_states),
                    "source_evidence_ids": joint_geometry_ids + joint_temporal_ids,
                },
                "source": {
                    "file": DEFAULT_OUTPUT.as_posix(),
                    "selector": f"video_id={video_id};derived=needle_target_video_summary",
                },
            }
        )
        report_counts["needle_target_video_summary"] += 1

    derived.sort(
        key=lambda row: (
            str(row["video_id"]),
            int(row["frame_start"]) if row["frame_start"] is not None else -1,
            str(row["evidence_type"]),
            str(row["evidence_id"]),
        )
    )
    ids = [str(row["evidence_id"]) for row in derived]
    if len(ids) != len(set(ids)):
        raise ValueError("Derived evidence contains duplicate evidence_id values")
    report = {
        "dataset": DATASET_ID,
        "profile_id": profile["profile_id"],
        "video_count": len(videos),
        "derived_evidence_count": len(derived),
        "derived_evidence_by_type": dict(sorted(report_counts.items())),
        "stable_target_video_count": stable_target_videos,
        "stable_joint_video_count": stable_joint_videos,
        "parameters": {
            key: profile[key]
            for key in (
                "stable_window_duration_sec",
                "closest_approach_epsilon",
                "overlap_min_pixels",
                "overlap_min_needle_ratio",
            )
        },
        "mask_binarization_threshold": MASK_BINARIZATION_THRESHOLD,
    }
    return derived, report
