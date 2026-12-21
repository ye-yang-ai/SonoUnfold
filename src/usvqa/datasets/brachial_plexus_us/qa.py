"""Evidence-driven 5S3W QA generation for Brachial Plexus US."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from usvqa.paths import repository_path
from usvqa.qa.action_policy import action_from_evidence, action_from_interval_state, validate_s5_template_policy
from usvqa.qa.jsonl import read_jsonl
from usvqa.qa.keyframe_interval import (
    KeyframeInterval,
    keyframe_intervals_from_instances,
)
from usvqa.qa.frozen_splits import frozen_splits
from usvqa.qa.staging import require_staging_asset_root
from usvqa.qa.chains import assign_stage_bundle_dependencies
from usvqa.qa.p4 import (
    P4TimingSpec,
    build_benchmark_timeline,
    complete_window,
    complete_positive_chain_audit,
    fixed_history_query,
    frames_in_window,
    select_balanced_positive_cases,
    select_same_video_non_history_candidate,
    source_time_audit,
    time_to_bin,
)
from usvqa.qa.p3 import HighInformationInterval, derive_high_information_interval
from usvqa.qa.responses import materialize_response
from usvqa.qa.validation import (
    validate_asset_index,
    validate_p3_instances,
    validate_p3_qa_links,
    validate_qa_records,
)

from .evidence import DEFAULT_BASE_EVIDENCE, DEFAULT_FRAMES, DEFAULT_OUTPUT as DEFAULT_DERIVED_EVIDENCE, DEFAULT_VIDEOS
from .overlays import (
    asset_row,
    generate_future_candidate_set,
    generate_joint_overlay_set,
    generate_target_overlay_set,
)


DATASET_ID = "brachial_plexus_us"
DEFAULT_TEMPLATES = Path("configs/datasets/brachial_plexus_us/qa_templates.json")
DEFAULT_PROFILES = Path("configs/datasets/brachial_plexus_us/qa_profiles.json")
DEFAULT_TRIGGER_REGISTRY = Path("configs/benchmark_v1.4/trigger_policies_v2.json")
OPTIMIZED_TRIGGER_REGISTRY = Path("configs/benchmark_v1.4/p3_optimized_trigger_policies.json")
DEFAULT_SPLITS = Path("data/manifests/frames_v1/brachial_plexus_us/qa_splits.jsonl")
DEFAULT_OUTPUT = Path("data/annotations/benchmark_v1.4/brachial_plexus_us/qa.zh.jsonl")
DEFAULT_ASSET_INDEX = Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/p1_p2_p4_qa_asset_index.jsonl")
DEFAULT_P3_INSTANCES = Path("data/annotations/benchmark_v1.4/brachial_plexus_us/p3_instances.zh.jsonl")
DEFAULT_REPORT = Path("data/annotations/benchmark_v1.4/_build_artifacts/brachial_plexus_us/runs/qa_generation_report.json")
DEFAULT_ASSET_ROOT = Path("data/annotations/benchmark_v1.4/brachial_plexus_us/assets/P1_P2_P4")

OPTIMIZED_P3_POLICY_ID = "p3.brachial.no_needle_high_mask_area_onset"
_LEGACY_P4_INTERVAL_SENTINEL = object()

_CANONICAL_INTERVAL_TEMPLATE_IDS = {
    "no_needle_p1_s2_target_available",
    "no_needle_p1_s3_temporal_pattern",
    "no_needle_p2_s2_current_adequacy",
    "no_needle_p2_s3_prefix_state",
    "no_needle_p2_s5_action",
    "no_needle_p3_s2_trigger_adequacy",
    "no_needle_p3_s3_event_state",
    "no_needle_p3_s5_action",
}


def _stable_token(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _path(repo_root: Path, value: str) -> Path:
    return repository_path(repo_root, value)


def _read_profile(path: Path, profile_id: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    profile = next((item for item in value["profiles"] if item["profile_id"] == profile_id), None)
    if profile is None:
        raise ValueError(f"Unknown Brachial Plexus QA profile: {profile_id}")
    if profile.get("split_policy", {}).get("method") != "frozen_assignment":
        raise ValueError("Brachial QA must use the frozen benchmark assignment")
    return profile


def _read_templates(path: Path) -> dict[str, dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    for item in value["templates"]:
        validate_s5_template_policy(item)
    return {str(item["template_id"]): item for item in value["templates"] if item.get("enabled")}


def _track(video: dict[str, Any]) -> str:
    return "with_needle" if int(video.get("needle_mask_count", 0)) > 0 else "no_needle"


def assign_splits(videos: list[dict[str, Any]], profile: dict[str, Any]) -> list[dict[str, Any]]:
    del videos, profile
    raise ValueError(
        "UTEval 1.5 forbids split reassignment; use the frozen benchmark assignment"
    )


def _group_evidence(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[str(row["video_id"])][str(row["evidence_type"])].append(row)
    for by_type in grouped.values():
        for values in by_type.values():
            values.sort(key=lambda item: (int(item.get("frame_start") or 0), str(item["evidence_id"])))
    return grouped


def _at(by_type: dict[str, list[dict[str, Any]]], evidence_type: str, frame: int) -> dict[str, Any] | None:
    return next(
        (
            item
            for item in by_type.get(evidence_type, [])
            if item.get("frame_start") == frame and item.get("frame_end") == frame
        ),
        None,
    )


def _one(by_type: dict[str, list[dict[str, Any]]], evidence_type: str) -> dict[str, Any] | None:
    values = by_type.get(evidence_type, [])
    return values[0] if values else None


def _question(template: dict[str, Any], language: str) -> str:
    question = template["question"]
    parts = []
    legend = question.get("legend")
    if template.get("task_variant") == "needle_target_overlay":
        if not isinstance(legend, dict) or not all(legend.get(key) for key in ("zh", "en")):
            raise ValueError(
                f"Needle-target overlay template {template['template_id']} requires zh/en color legends"
            )
    if isinstance(legend, dict) and legend.get(language):
        parts.append(str(legend[language]))
    parts.append(str(question[language]))
    return " ".join(parts)


def _choices(template: dict[str, Any], language: str) -> dict[str, str]:
    return {str(option["id"]): str(option["text"][language]) for option in template["response"]["options"]}


def _theil_sen(values: list[tuple[float, float]]) -> float | None:
    if len(values) < 2:
        return None
    slopes = [
        (right_y - left_y) / (right_x - left_x)
        for left_index, (left_x, left_y) in enumerate(values)
        for right_x, right_y in values[left_index + 1 :]
        if right_x > left_x
    ]
    return statistics.median(slopes) if slopes else None


def _distance_trend(
    by_type: dict[str, list[dict[str, Any]]],
    frame: int,
    fps: float,
    profile: dict[str, Any],
) -> str:
    temporal = _at(by_type, "needle_target_temporal_window", frame)
    if temporal is None:
        return "D"
    start = temporal["annotation"].get("current_joint_run_start")
    if not isinstance(start, int):
        return "D"
    geometry = {
        int(item["frame_start"]): item
        for item in by_type.get("needle_target_geometry", [])
        if start <= int(item["frame_start"]) <= frame
    }
    values = []
    for index in range(start, frame + 1):
        item = geometry.get(index)
        distance = item and item["annotation"].get("tip_to_target_distance_normalized")
        if not isinstance(distance, (int, float)):
            return "D"
        values.append((index / fps, float(distance)))
    duration = (frame - start + 1) / fps
    if len(values) < int(profile["minimum_trend_points"]) or duration < float(profile["minimum_trend_duration_sec"]):
        return "D"
    slope = _theil_sen(values)
    epsilon = float(profile["distance_trend_epsilon_per_sec"])
    if slope is None:
        return "D"
    if slope < -epsilon:
        return "A"
    if slope > epsilon:
        return "B"
    return "C"


def _full_distance_trend(by_type: dict[str, list[dict[str, Any]]], fps: float, profile: dict[str, Any]) -> str:
    temporal = by_type.get("needle_target_temporal_window", [])
    runs: dict[int, list[int]] = defaultdict(list)
    for item in temporal:
        start = item["annotation"].get("current_joint_run_start")
        if isinstance(start, int):
            runs[start].append(int(item["frame_start"]))
    if not runs:
        return "D"
    _, indices = max(runs.items(), key=lambda pair: (len(pair[1]), -pair[0]))
    return _distance_trend(by_type, max(indices), fps, profile)


def _representative_frame(by_type: dict[str, list[dict[str, Any]]], track: str) -> int | None:
    summary_type = "needle_target_video_summary" if track == "with_needle" else "nerve_target_video_summary"
    run_key = "stable_joint_runs" if track == "with_needle" else "stable_runs"
    summary = _one(by_type, summary_type)
    if summary is None:
        return None
    runs = summary["annotation"].get(run_key, [])
    if not runs:
        return None
    run = max(runs, key=lambda item: (float(item["duration_sec"]), -int(item["start"])))
    return (int(run["start"]) + int(run["end"])) // 2


def _answer(
    template_id: str,
    by_type: dict[str, list[dict[str, Any]]],
    frame: int,
    video: dict[str, Any],
    profile: dict[str, Any],
    keyframe_interval: KeyframeInterval | None = None,
) -> tuple[str, list[str]] | None:
    track = _track(video)
    target_geometry = _at(by_type, "nerve_target_geometry", frame)
    target_temporal = _at(by_type, "nerve_target_temporal_window", frame)
    joint_geometry = _at(by_type, "needle_target_geometry", frame)
    joint_temporal = _at(by_type, "needle_target_temporal_window", frame)
    metadata = _one(by_type, "video_metadata")
    target_summary = _one(by_type, "nerve_target_video_summary")
    joint_summary = _one(by_type, "needle_target_video_summary")

    if template_id.endswith("_s1_context"):
        return "A", [metadata["evidence_id"]] if metadata else []
    if template_id == "no_needle_p1_s2_target_available" and target_summary:
        if keyframe_interval is not None:
            return "A", [target_summary["evidence_id"]]
        counts = target_summary["annotation"]["state_counts"]
        answer = "A" if counts.get("positive", 0) else "B" if target_summary["annotation"]["complete_auditable_coverage"] else "C"
        return answer, [target_summary["evidence_id"]]
    if template_id == "with_needle_p1_s2_joint_evidence" and joint_summary:
        counts = joint_summary["annotation"]["joint_state_counts"]
        answer = "A" if counts.get("positive", 0) else "B" if not counts.get("unknown", 0) else "C"
        return answer, [joint_summary["evidence_id"]]
    if template_id == "no_needle_p1_s3_temporal_pattern" and target_summary:
        if keyframe_interval is not None:
            start, end = keyframe_interval.start_frame, keyframe_interval.end_frame
            if start == 0 and end >= int(video["num_frames"]) - 1:
                answer = "A"
            elif start > 0 and end < int(video["num_frames"]) - 1:
                answer = "B"
            else:
                answer = "C"
            return answer, [target_summary["evidence_id"]]
        counts = target_summary["annotation"]["state_counts"]
        if counts.get("unknown", 0):
            answer = "D"
        elif counts.get("positive", 0) == int(video["num_frames"]):
            answer = "A"
        elif counts.get("negative", 0) == int(video["num_frames"]):
            answer = "C"
        else:
            answer = "B"
        return answer, [target_summary["evidence_id"]]
    if template_id == "with_needle_p1_s3_distance_trend" and joint_summary:
        return _full_distance_trend(by_type, float(video["fps"]), profile), [joint_summary["evidence_id"]]
    if template_id == "no_needle_p2_s2_current_adequacy" and target_geometry:
        state = target_geometry["annotation"]["localizable_state"]
        if keyframe_interval is not None:
            in_window = keyframe_interval.state(frame) == "active"
            answer = "A" if in_window and state == 1 else "B"
            return answer, [target_geometry["evidence_id"]]
        return (("A" if state == 1 else "B"), [target_geometry["evidence_id"]]) if state in (0, 1) else None
    if template_id == "with_needle_p2_s2_current_joint_adequacy" and joint_geometry:
        target = joint_geometry["annotation"].get("target_localizable_state")
        needle = joint_geometry["annotation"].get("needle_clear_state")
        mapping = {(1, 1): "A", (0, 1): "B", (1, 0): "C", (0, 0): "D"}
        answer = mapping.get((target, needle))
        return (answer, [joint_geometry["evidence_id"]]) if answer else None
    if template_id == "no_needle_p2_s3_prefix_state" and target_temporal:
        annotation = target_temporal["annotation"]
        state = annotation["localizable_state"]
        if keyframe_interval is not None:
            interval_state = keyframe_interval.state(frame)
            if interval_state == "before":
                answer = "D"
            elif interval_state == "after":
                answer = "C"
            elif state == 1:
                answer = "A"
            else:
                answer = "B"
            return answer, [target_temporal["evidence_id"]]
        if state == 1:
            answer = "A" if annotation["stable_localizable"] else "B"
        elif state == 0 and annotation["prior_localizable"]:
            answer = "C"
        elif state == 0 and not annotation["prior_localizable"] and not annotation["prior_unknown"]:
            answer = "D"
        else:
            return None
        return answer, [target_temporal["evidence_id"]]
    if template_id == "with_needle_p2_s3_prefix_trend" and joint_temporal:
        return _distance_trend(by_type, frame, float(video["fps"]), profile), [joint_temporal["evidence_id"]]
    if template_id in {"no_needle_p2_s5_action", "no_needle_p3_s5_action"}:
        if not target_geometry or not target_temporal:
            return None
        state = target_geometry["annotation"].get("localizable_state")
        if keyframe_interval is not None and template_id == "no_needle_p2_s5_action":
            answer = action_from_interval_state(keyframe_interval.state(frame))
        else:
            answer = action_from_evidence(
                affirmative_valid=bool(target_temporal["annotation"]["stable_localizable"]),
                evidence_sufficient=state is not None,
            )
        return answer, [target_geometry["evidence_id"], target_temporal["evidence_id"]]
    if template_id in {"with_needle_p2_s5_action", "with_needle_p3_s5_action"}:
        if not joint_geometry or not joint_temporal:
            return None
        state = joint_geometry["annotation"].get("joint_clear_state")
        answer = action_from_evidence(
            affirmative_valid=bool(joint_temporal["annotation"]["stable_joint"]),
            evidence_sufficient=state is not None,
        )
        return answer, [joint_geometry["evidence_id"], joint_temporal["evidence_id"]]

    if template_id == "no_needle_p3_s2_trigger_adequacy" and target_geometry and target_temporal:
        if keyframe_interval is not None:
            return ("A" if keyframe_interval.state(frame) == "active" else "B"), [target_geometry["evidence_id"], target_temporal["evidence_id"]]
        state = target_geometry["annotation"].get("localizable_state")
        return ("A" if state == 1 else "B" if state == 0 else "C"), [target_geometry["evidence_id"], target_temporal["evidence_id"]]
    if template_id == "with_needle_p3_s2_trigger_adequacy" and joint_geometry and joint_temporal:
        target = joint_geometry["annotation"].get("target_localizable_state")
        needle = joint_geometry["annotation"].get("needle_clear_state")
        answer = "C" if target is None or needle is None else "A" if target == needle == 1 else "B"
        return answer, [joint_geometry["evidence_id"], joint_temporal["evidence_id"]]
    if template_id == "no_needle_p3_s3_event_state" and target_temporal:
        if keyframe_interval is not None:
            state = keyframe_interval.state(frame)
            previous = keyframe_interval.state(frame - 1) if frame > 0 else "before"
            answer = "A" if state == "active" and previous != "active" else "B" if state == "active" else "C" if state == "after" else "D"
            return answer, [target_temporal["evidence_id"]]
        annotation = target_temporal["annotation"]
        if annotation["localizable_state"] is None:
            answer = "D"
        elif annotation["first_stable_confirmation"]:
            answer = "A"
        elif annotation["stable_relocalizable_confirmation"]:
            answer = "B"
        elif annotation["lost_localizability"]:
            answer = "C"
        else:
            answer = "D"
        return answer, [target_temporal["evidence_id"]]
    if template_id == "with_needle_p3_s3_event_state" and joint_temporal and joint_geometry:
        annotation = joint_temporal["annotation"]
        if annotation["joint_clear_state"] is None:
            answer = "D"
        elif annotation["new_geometry_overlap"]:
            answer = "C"
        elif annotation["first_stable_joint_confirmation"]:
            answer = "A"
        elif annotation["new_prefix_closest_approach"]:
            answer = "B"
        else:
            answer = "D"
        return answer, [joint_geometry["evidence_id"], joint_temporal["evidence_id"]]
    return None


def _query(
    protocol: str,
    frame: int,
    *,
    checkpoint: str | None = None,
    forecast_horizon_seconds: float = 3.0,
) -> dict[str, Any]:
    if protocol == "P1":
        return {
            "frame": frame,
            "trigger": "video_end",
            "mode": "offline_full_video",
            "input_policy": "full_video",
            "visible_frame_end": frame,
            "end_of_stream": True,
            "source_end_known": True,
        }
    if protocol == "P2":
        return {
            "frame": frame,
            "checkpoint": checkpoint,
            "trigger": "checkpoint",
            "mode": "causal_snapshot",
            "input_policy": "prefix_only",
            "visible_frame_end": frame,
            "end_of_stream": False,
            "source_end_known": False,
            "checkpoint_visible_to_model": False,
            "total_frames_visible_to_model": False,
        }
    if protocol == "P3":
        return {
            "frame": frame,
            "trigger": "p3_event_gate",
            "mode": "p3_s_chain_anchor",
            "frame_role": "gold_confirmation_frame",
            "input_policy": "prefix_only",
            "visible_frame_end": frame,
            "end_of_stream": False,
            "source_end_known": False,
        }
    return {
        "frame": frame,
        "trigger": "future_forecast",
        "mode": "future_forecast",
        "input_policy": "prefix_only",
        "visible_frame_end": frame,
        "forecast_horizon_seconds": forecast_horizon_seconds,
        "future_gold_visibility": "evaluator_only",
        "end_of_stream": False,
        "source_end_known": False,
    }


def _runtime_input(
    *,
    protocol: str,
    query: dict[str, Any],
    frame_map: dict[tuple[str, int], dict[str, Any]],
    video_id: str,
) -> dict[str, Any]:
    query_frame = int(query["frame"])
    result = {
        "input_mode": (
            "full_video"
            if protocol == "P1"
            else "fixed_history_window"
            if protocol == "P4"
            else "causal_prefix"
        ),
        "frame_manifest": DEFAULT_FRAMES.as_posix(),
        "visible_frame_start": int(query.get("visible_frame_start", 0)),
        "visible_frame_end": int(query["visible_frame_end"]),
        "designated_frames": [
            {
                "role": "current_query_frame",
                "frame_index": query_frame,
                "path": str(frame_map[(video_id, query_frame)]["path"]),
            }
        ],
        "offline_selection_metadata_visible_to_model": False,
    }
    if protocol == "P4":
        result["sampled_frames"] = [
            {
                "frame_index": int(frame),
                "path": str(frame_map[(video_id, int(frame))]["path"]),
            }
            for frame in query["sampled_frame_indices"]
        ]
    return result


def _p3_confirmation(by_type: dict[str, list[dict[str, Any]]], track: str) -> tuple[int, dict[str, Any]] | None:
    evidence_type = "needle_target_temporal_window" if track == "with_needle" else "nerve_target_temporal_window"
    key = "first_stable_joint_confirmation" if track == "with_needle" else "first_stable_confirmation"
    item = next((row for row in by_type.get(evidence_type, []) if row["annotation"].get(key)), None)
    return (int(item["frame_start"]), item) if item else None


def _p3_event_bounds(
    by_type: dict[str, list[dict[str, Any]]],
    track: str,
    confirmation_frame: int,
) -> tuple[int, int, dict[str, Any]]:
    evidence_type = "needle_target_temporal_window" if track == "with_needle" else "nerve_target_temporal_window"
    start_key = "current_joint_run_start" if track == "with_needle" else "current_positive_run_start"
    state_key = "joint_clear_state" if track == "with_needle" else "localizable_state"
    summary_type = "needle_target_video_summary" if track == "with_needle" else "nerve_target_video_summary"
    temporal_by_frame = {
        int(row["frame_start"]): row
        for row in by_type.get(evidence_type, [])
    }
    confirmation = temporal_by_frame[confirmation_frame]
    event_start = confirmation["annotation"].get(start_key)
    if not isinstance(event_start, int):
        raise ValueError(f"Missing P3 event start for frame {confirmation_frame}")
    event_end = confirmation_frame
    while (
        event_end + 1 in temporal_by_frame
        and temporal_by_frame[event_end + 1]["annotation"].get(state_key) == 1
    ):
        event_end += 1
    summary = _one(by_type, summary_type)
    if summary is None:
        raise ValueError(f"Missing P3 video summary: {summary_type}")
    return event_start, event_end, summary


def _p3_negative_summary(
    by_type: dict[str, list[dict[str, Any]]],
    track: str,
) -> dict[str, Any] | None:
    if track != "no_needle":
        return None
    summary = _one(by_type, "nerve_target_video_summary")
    if summary is None:
        return None
    annotation = summary["annotation"]
    if annotation.get("complete_auditable_coverage") is not True:
        return None
    return summary if annotation.get("stable_runs") == [] else None


def _p3_high_area_interval(
    by_type: dict[str, list[dict[str, Any]]],
) -> tuple[HighInformationInterval, dict[int, dict[str, Any]]] | None:
    geometry_by_frame = {
        int(row["frame_start"]): row
        for row in by_type.get("nerve_target_geometry", [])
    }
    samples = []
    for frame in sorted(geometry_by_frame):
        annotation = geometry_by_frame[frame]["annotation"]
        eligible = (
            annotation.get("annotation_consistency") == "consistent_positive"
            and annotation.get("qa_eligible") is True
            and int(annotation.get("mask_area_pixels") or 0) > 0
        )
        samples.append((frame, int(annotation["mask_area_pixels"]) if eligible else None))
    interval = derive_high_information_interval(samples)
    return (interval, geometry_by_frame) if interval is not None else None


def _p3_all_consistent_empty(by_type: dict[str, list[dict[str, Any]]], num_frames: int) -> bool:
    rows = by_type.get("nerve_target_geometry", [])
    return len(rows) == num_frames and all(
        row["annotation"].get("annotation_consistency") == "consistent_empty"
        for row in rows
    )


def _overlay(
    *,
    repo_root: Path,
    video_id: str,
    frame: int,
    track: str,
    frame_row: dict[str, Any],
    geometry: dict[str, Any],
    asset_type: str,
    asset_rows: dict[str, dict[str, Any]],
    asset_root: Path = DEFAULT_ASSET_ROOT,
) -> tuple[dict[str, str], str, str]:
    overlay_set_id = "os_" + _stable_token(f"{video_id}|{frame}|{asset_type}")
    output_dir = repo_root / asset_root / "overlays" / overlay_set_id
    reference = str(frame_row["path"])
    if track == "with_needle":
        annotation = geometry["annotation"]
        assets, answer, variants = generate_joint_overlay_set(
            repo_root=repo_root,
            overlay_set_id=overlay_set_id,
            frame_path=_path(repo_root, reference),
            target_mask_path=_path(repo_root, str(annotation["target_mask_path"])),
            needle_mask_path=_path(repo_root, str(annotation["needle_mask_path"])),
            tip_xy=annotation["tip_start_xy"],
            tail_xy=annotation["tail_stop_xy"],
            output_dir=output_dir,
            seed_key=overlay_set_id,
        )
    else:
        annotation = geometry["annotation"]
        assets, answer, variants = generate_target_overlay_set(
            repo_root=repo_root,
            overlay_set_id=overlay_set_id,
            frame_path=_path(repo_root, reference),
            target_mask_path=_path(repo_root, str(annotation["mask_path"])),
            output_dir=output_dir,
            seed_key=overlay_set_id,
        )
    asset_rows.setdefault(
        overlay_set_id,
        asset_row(
            overlay_set_id=overlay_set_id,
            video_id=video_id,
            frame=frame,
            asset_type=asset_type,
            reference_asset=reference,
            source_evidence_ids=[geometry["evidence_id"]],
            correct_choice=answer,
            variant_by_choice=variants,
        ),
    )
    return assets, answer, reference


def _enumerate_p4_cases(
    by_type: dict[str, list[dict[str, Any]]],
    video: dict[str, Any],
    frame_rows: list[dict[str, Any]],
    spec: P4TimingSpec,
    keyframe_interval: KeyframeInterval | None | object = _LEGACY_P4_INTERVAL_SENTINEL,
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    track = _track(video)
    if track != "no_needle":
        return {}, []
    evidence_type = "nerve_target_temporal_window"
    items = by_type.get(evidence_type, [])
    if keyframe_interval is None:
        return {}, []
    timeline = build_benchmark_timeline(video, frame_rows, spec.sampling_fps)
    if not items or timeline is None:
        return {}, []
    indices, timestamps = timeline
    by_frame = {int(item["frame_start"]): item for item in items}
    if keyframe_interval is not _LEGACY_P4_INTERVAL_SENTINEL:
        confirmation = keyframe_interval.start_frame
    else:
        confirmation_rows = [
            item
            for item in items
            if item.get("annotation", {}).get("first_stable_confirmation")
        ]
        if confirmation_rows:
            first = min(confirmation_rows, key=lambda item: int(item["frame_start"]))
            confirmation = first.get("annotation", {}).get("current_positive_run_start")
            if not isinstance(confirmation, int):
                confirmation = int(first["frame_start"]) - 1
        else:
            confirmation = None
    if confirmation not in by_frame:
        return {}, []
    positive: dict[int, list[dict[str, Any]]] = defaultdict(list)
    negative: list[dict[str, Any]] = []
    for query in indices:
        if confirmation is not None and query >= confirmation:
            continue
        if not complete_window(timestamps, query, spec):
            continue
        query_item = by_frame.get(query)
        if query_item is None or query_item["annotation"].get("localizable_state") is None:
            continue
        query_time = timestamps[query]
        history = frames_in_window(timestamps, query_time - spec.history_seconds, query_time)
        history_items = [by_frame.get(frame) for frame in history]
        if any(item is None for item in history_items):
            continue
        if any(item["annotation"].get("localizable_state") is None for item in history_items if item):
            continue
        target_in_window = (
            confirmation is not None
            and query_time < timestamps[confirmation] <= query_time + spec.horizon_seconds + 1e-9
        )
        case: dict[str, Any] = {
            "query": query,
            "observed": query_item,
            "history_evidence_ids": [str(item["evidence_id"]) for item in history_items if item],
            "target": confirmation if target_in_window else None,
            "future": by_frame.get(confirmation) if target_in_window and confirmation is not None else None,
            "timeline_indices": indices,
            "timeline_timestamps": timestamps,
            "source_time_audit": source_time_audit(
                video,
                frame_rows,
                query_frame=query,
                target_frame=confirmation if target_in_window else None,
            ),
        }
        if not target_in_window:
            case.update({"positive": False, "bin": None, "delta_seconds": None})
            negative.append(case)
            continue
        delta = timestamps[confirmation] - query_time
        bin_index = time_to_bin(delta, spec.bins_seconds)
        case.update({"positive": True, "bin": bin_index, "delta_seconds": delta})
        positive[bin_index].append(case)
    return dict(positive), negative


def _make_record(
    *,
    template: dict[str, Any],
    language: str,
    video_id: str,
    chain_id: str,
    step: int,
    dependency: str | None,
    query: dict[str, Any],
    answer: str,
    evidence_ids: list[str],
    suffix: str,
    frame_map: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    qa_id = f"{video_id}__{template['template_id']}__{suffix}"
    record: dict[str, Any] = {
        "qa_id": qa_id,
        "template_id": template["template_id"],
        "video_id": video_id,
        "protocol": template["protocol"],
        "chain_id": chain_id,
        "step": step,
        "depends_on": [dependency] if dependency else [],
        "context_from": [],
        "cot": dict(template.get("cot") or {}),
        "query": query,
        "runtime_input": _runtime_input(
            protocol=str(template["protocol"]),
            query=query,
            frame_map=frame_map,
            video_id=video_id,
        ),
        "question": _question(template, language),
        "response_type": template["response"]["type"],
        "choices": _choices(template, language),
        "answer_rule": str(template["gold_policy"]["rule"]),
    }
    materialize_response(record, template, language, answer)
    if template["protocol"] == "P4":
        record["forecast_step"] = template["forecast_step"]
        record["observed_evidence_ids"] = evidence_ids
        record["forecast_target_evidence_ids"] = []
    else:
        record["skill"] = template["skill"]
        record["answer_evidence_ids"] = evidence_ids
    return record


def _build_p3_instance(
    *,
    video: dict[str, Any],
    language: str,
    policy: dict[str, Any],
    event_start_frame: int | None,
    confirmation_frame: int | None,
    event_end_frame: int | None,
    supporting_evidence_ids: list[str],
    template_ids: list[str],
    gold_derivation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    video_id = str(video["video_id"])
    instance_id = f"{video_id}__p3__instance01"
    status = "present" if confirmation_frame is not None else "absent"
    event_id = (
        f"{video_id}__p3__{policy['event_code']}__f{confirmation_frame:06d}"
        if confirmation_frame is not None
        else None
    )
    result = {
        "schema_version": "p3_instance.v1",
        "p3_instance_id": instance_id,
        "video_id": video_id,
        "protocol": "P3",
        "trigger_policy_id": policy["policy_id"],
        "trigger_policy_type": policy["type"],
        "evaluation_type": policy["evaluation_type"],
        "event_type": policy["event_code"],
        "event_gate": {
            "question": policy["event_gate"]["question"][language],
            "negative_answer": "No",
            "positive_answer": "Yes",
        },
        "stream": {
            "start_frame": 0,
            "evaluator_end_frame": int(video["num_frames"]) - 1,
            "frame_stride": int(policy.get("frame_stride", 1)),
            "input_policy": "incremental_prefix_only",
            "stop_conditions": policy["stop_conditions"],
            "end_of_stream": False,
            "source_end_known": False,
            "gold_stream_label": "positive_event" if status == "present" else "negative_stream",
        },
        "gold_event": {
            "status": status,
            "event_id": event_id,
            "event_start_frame": event_start_frame,
            "confirmation_frame": confirmation_frame,
            "event_end_frame": event_end_frame,
            "valid_detection_window": (
                {"start_frame": confirmation_frame, "end_frame": event_end_frame}
                if confirmation_frame is not None and event_end_frame is not None
                else None
            ),
            "supporting_evidence_ids": supporting_evidence_ids,
            "visibility": "evaluator_only",
        },
        "execution_tracks": {
            "model_triggered": {
                "chain_id": f"{video_id}__p3__model_triggered__chain01",
                "gate_execution": "framewise_from_frame_0",
                "query_frame_source": "first_model_positive_frame",
                "run_s_chain": status == "present",
            },
        },
        "same_query_frame_within_track": True,
        "s_chain_template_ids": template_ids,
    }
    if gold_derivation is not None:
        result["gold_derivation"] = gold_derivation
    return result


def build_brachial_qa(
    repo_root: Path,
    *,
    language: str = "zh",
    profile_id: str = "brachial_all_5s3w_v1",
    splits: set[str] | None = None,
    template_filter: str | None = None,
    limit_videos: int | None = None,
    p3_optimized: bool = True,
    asset_root: Path | None = None,
    p3_runtime_query_frames: dict[str, int] | None = None,
    p3_execution_track: str = "model_triggered",
    p3_plans: list[dict[str, Any]] | None = None,
    frozen_assignment_expected_digest: str | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    asset_root = require_staging_asset_root(repo_root, asset_root)
    if p3_plans is None:
        raise ValueError("Explicit current-build P3 plans are required")
    if not p3_optimized:
        raise ValueError("UTEval 1.5 requires the canonical optimized P3 policy")
    if p3_execution_track != "model_triggered":
        raise ValueError("UTEval 1.5 forbids oracle gold-triggered P3 generation")
    profile = _read_profile(repo_root / DEFAULT_PROFILES, profile_id)
    templates = _read_templates(repo_root / DEFAULT_TEMPLATES)
    if p3_runtime_query_frames is not None:
        templates = {
            key: value for key, value in templates.items() if value.get("protocol") == "P3"
        }
    else:
        templates = {
            key: value for key, value in templates.items() if value.get("protocol") != "P3"
        }
    videos = read_jsonl(repo_root / DEFAULT_VIDEOS)
    frames = read_jsonl(repo_root / DEFAULT_FRAMES)
    evidence_rows = read_jsonl(repo_root / DEFAULT_BASE_EVIDENCE) + read_jsonl(repo_root / DEFAULT_DERIVED_EVIDENCE)
    keyframe_intervals = keyframe_intervals_from_instances(p3_plans)
    evidence = {str(row["evidence_id"]): row for row in evidence_rows}
    grouped = _group_evidence(evidence_rows)
    split_options = (
        {"expected_digest": frozen_assignment_expected_digest}
        if frozen_assignment_expected_digest is not None
        else {}
    )
    split_rows = frozen_splits(repo_root, DATASET_ID, videos, **split_options)
    assigned = {str(row["video_id"]): str(row["split"]) for row in split_rows}
    selected_splits = splits or set(profile["output_splits"])
    selected_videos = [dict(video, split=assigned[str(video["video_id"])]) for video in videos if assigned[str(video["video_id"])] in selected_splits]
    if p3_runtime_query_frames is not None:
        selected_videos = [
            video
            for video in selected_videos
            if str(video["video_id"]) in p3_runtime_query_frames
        ]
    selected_videos.sort(key=lambda row: str(row["video_id"]))
    if limit_videos is not None:
        selected_videos = selected_videos[:limit_videos]
    video_map = {str(row["video_id"]): row for row in selected_videos}
    frame_map = {(str(row["video_id"]), int(row["frame_index"])): row for row in frames}
    frames_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame_row in frames:
        frames_by_video[str(frame_row["video_id"])].append(frame_row)

    policy_registry = OPTIMIZED_TRIGGER_REGISTRY if p3_optimized else DEFAULT_TRIGGER_REGISTRY
    registry = json.loads((repo_root / policy_registry).read_text(encoding="utf-8"))
    policies = {
        str(item["policy_id"]): item
        for item in registry["p3_dataset_policies"][DATASET_ID]
    }
    records: list[dict[str, Any]] = []
    asset_rows: dict[str, dict[str, Any]] = {}
    p3_instances: list[dict[str, Any]] = []
    p3_trigger_audit: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    def enabled(template_id: str) -> bool:
        return template_id in templates and (template_filter is None or template_filter in template_id)

    for video in selected_videos:
        video_id = str(video["video_id"])
        by_type = grouped[video_id]
        track = _track(video)
        keyframe_interval = keyframe_intervals.get(video_id) if track == "no_needle" else None
        prefix = "with_needle" if track == "with_needle" else "no_needle"

        # P1 full-video chain.
        chain_id = f"{video_id}__p1__chain01"
        dependency: str | None = None
        step = 0
        representative = (
            keyframe_interval.start_frame
            if keyframe_interval is not None
            else _representative_frame(by_type, track)
        )
        for skill in range(1, 6):
            template_id = next((key for key in templates if key.startswith(f"{prefix}_p1_s{skill}_")), None)
            if not template_id or not enabled(template_id):
                continue
            template = templates[template_id]
            frame = int(video["num_frames"]) - 1
            answer_data = _answer(template_id, by_type, frame, video, profile, keyframe_interval)
            if skill == 4:
                if representative is None:
                    skipped.append({"video_id": video_id, "template_id": template_id, "reason": "no_representative_stable_frame"})
                    continue
                geometry_type = "needle_target_geometry" if track == "with_needle" else "nerve_target_geometry"
                geometry = _at(by_type, geometry_type, representative)
                if geometry is None or geometry["annotation"].get("joint_clear_state" if track == "with_needle" else "localizable_state") != 1:
                    skipped.append({"video_id": video_id, "template_id": template_id, "reason": "representative_geometry_ineligible"})
                    continue
                assets, answer, reference = _overlay(
                    repo_root=repo_root,
                    video_id=video_id,
                    frame=representative,
                    track=track,
                    frame_row=frame_map[(video_id, representative)],
                    geometry=geometry,
                    asset_type=(
                        "needle_target_overlay_with_reference_frame"
                        if track == "with_needle"
                        else "nerve_target_overlay_with_reference_frame"
                    ),
                    asset_rows=asset_rows,
                    asset_root=asset_root,
                )
                answer_data = answer, [geometry["evidence_id"]]
            if answer_data is None:
                skipped.append({"video_id": video_id, "template_id": template_id, "reason": "insufficient_evidence"})
                continue
            answer, evidence_ids = answer_data
            step += 1
            record = _make_record(
                template=template,
                language=language,
                video_id=video_id,
                chain_id=chain_id,
                step=step,
                dependency=dependency,
                query=_query("P1", frame),
                answer=answer,
                evidence_ids=evidence_ids,
                suffix=f"f{frame:06d}",
                frame_map=frame_map,
            )
            if skill == 4:
                record["choice_assets"] = assets
                record["reference_asset"] = reference
            if keyframe_interval is not None and template_id in _CANONICAL_INTERVAL_TEMPLATE_IDS:
                record["gold_derivation"] = keyframe_interval.derivation(
                    frame, policy_id="p1_canonical_p3_interval_v1"
                )
            records.append(record)
            dependency = record["qa_id"]

        # P2 independent causal checkpoint chains.
        for ratio in profile["p2_checkpoint_ratios"]:
            frame = min(int(video["num_frames"]) - 1, max(0, math.floor((int(video["num_frames"]) - 1) * float(ratio))))
            checkpoint = f"{round(float(ratio) * 100):g}_percent"
            chain_id = f"{video_id}__p2__{checkpoint}__chain01"
            dependency = None
            step = 0
            for skill in range(1, 6):
                template_id = next((key for key in templates if key.startswith(f"{prefix}_p2_s{skill}_")), None)
                if not template_id or not enabled(template_id):
                    continue
                template = templates[template_id]
                answer_data = _answer(template_id, by_type, frame, video, profile, keyframe_interval)
                if skill == 4:
                    geometry_type = "needle_target_geometry" if track == "with_needle" else "nerve_target_geometry"
                    geometry = _at(by_type, geometry_type, frame)
                    if geometry is None or geometry["annotation"].get("joint_clear_state" if track == "with_needle" else "localizable_state") != 1:
                        skipped.append({"video_id": video_id, "template_id": template_id, "frame": frame, "reason": "query_geometry_ineligible"})
                        continue
                    assets, answer, reference = _overlay(
                        repo_root=repo_root,
                        video_id=video_id,
                        frame=frame,
                        track=track,
                        frame_row=frame_map[(video_id, frame)],
                        geometry=geometry,
                        asset_type=(
                            "needle_target_overlay_with_reference_frame"
                            if track == "with_needle"
                            else "nerve_target_overlay_with_reference_frame"
                        ),
                        asset_rows=asset_rows,
                        asset_root=asset_root,
                    )
                    answer_data = answer, [geometry["evidence_id"]]
                if answer_data is None:
                    skipped.append({"video_id": video_id, "template_id": template_id, "frame": frame, "reason": "insufficient_evidence"})
                    continue
                answer, evidence_ids = answer_data
                step += 1
                record = _make_record(
                    template=template,
                    language=language,
                    video_id=video_id,
                    chain_id=chain_id,
                    step=step,
                    dependency=dependency,
                    query=_query("P2", frame, checkpoint=checkpoint),
                    answer=answer,
                    evidence_ids=evidence_ids,
                    suffix=f"{checkpoint}__f{frame:06d}",
                    frame_map=frame_map,
                )
                if skill == 4:
                    record["choice_assets"] = assets
                    record["reference_asset"] = reference
                if keyframe_interval is not None and template_id in _CANONICAL_INTERVAL_TEMPLATE_IDS:
                    record["gold_derivation"] = keyframe_interval.derivation(
                        frame, policy_id="p2_canonical_p3_interval_v1"
                    )
                records.append(record)
                dependency = record["qa_id"]

        # P3 S-chain rows exist only for an explicit model trigger at t_hat.
        high_area = _p3_high_area_interval(by_type) if p3_optimized and track == "no_needle" else None
        confirmation = (
            None
            if p3_optimized
            else _p3_confirmation(by_type, track)
        )
        p3_template_ids = [
            key for skill in range(1, 6) for key in templates if key.startswith(f"{prefix}_p3_s{skill}_") and enabled(key)
        ]
        if p3_optimized and track == "with_needle":
            p3_trigger_audit.append({"video_id": video_id, "status": "excluded_with_needle"})
        elif (high_area is not None or confirmation is not None) and p3_template_ids:
            if p3_optimized:
                interval, geometry_by_frame = high_area
                frame = interval.event_start_frame
                event_start = interval.event_start_frame
                event_end = interval.event_end_frame
                temporal = geometry_by_frame[frame]
                policy_id = OPTIMIZED_P3_POLICY_ID
                supporting_evidence_ids = [temporal["evidence_id"]]
                gold_derivation = {
                    "policy_id": "p3_canonical_high_information_interval_v1",
                    **interval.as_dict(),
                }
                p3_trigger_audit.append({"video_id": video_id, "status": "present", **gold_derivation})
            else:
                frame, temporal = confirmation
                event_start, event_end, summary = _p3_event_bounds(by_type, track, frame)
                policy_id = "p3.brachial.with_needle_target_event" if track == "with_needle" else "p3.brachial.no_needle_target_event"
                supporting_evidence_ids = (
                    [
                        temporal["evidence_id"],
                        _at(by_type, "needle_target_geometry", frame)["evidence_id"],
                        summary["evidence_id"],
                    ]
                    if track == "with_needle"
                    else [temporal["evidence_id"], summary["evidence_id"]]
                )
                gold_derivation = None
            instance = _build_p3_instance(
                video=video,
                language=language,
                policy=policies[policy_id],
                event_start_frame=event_start,
                confirmation_frame=frame,
                event_end_frame=event_end,
                supporting_evidence_ids=supporting_evidence_ids,
                template_ids=p3_template_ids,
                gold_derivation=gold_derivation,
            )
            p3_instances.append(instance)
            if p3_optimized:
                keyframe_interval = KeyframeInterval.from_instance(instance)
                if keyframe_interval is None:
                    raise ValueError(f"Invalid newly built P3 interval for {video_id}")
            query_frame = (
                int(p3_runtime_query_frames[video_id])
                if p3_runtime_query_frames is not None
                else frame
            )
            if (video_id, query_frame) not in frame_map:
                raise ValueError(f"P3 runtime query frame is unavailable: {video_id}:{query_frame}")
            chain_id = instance["execution_tracks"][p3_execution_track]["chain_id"]
            dependency = None
            step = 0
            for skill in range(1, 6):
                template_id = next((key for key in templates if key.startswith(f"{prefix}_p3_s{skill}_") and enabled(key)), None)
                if not template_id:
                    continue
                template = templates[template_id]
                answer_data = _answer(
                    template_id, by_type, query_frame, video, profile, keyframe_interval
                )
                if skill == 4:
                    geometry_type = "needle_target_geometry" if track == "with_needle" else "nerve_target_geometry"
                    geometry = _at(by_type, geometry_type, query_frame)
                    if geometry is None or geometry["annotation"].get("joint_clear_state" if track == "with_needle" else "localizable_state") != 1:
                        skipped.append({"video_id": video_id, "template_id": template_id, "frame": query_frame, "reason": "runtime_query_geometry_ineligible"})
                        continue
                    assets, answer, reference = _overlay(
                        repo_root=repo_root,
                        video_id=video_id,
                        frame=query_frame,
                        track=track,
                        frame_row=frame_map[(video_id, query_frame)],
                        geometry=geometry,
                        asset_type=(
                            "needle_target_overlay_with_reference_frame"
                            if track == "with_needle"
                            else "nerve_target_overlay_with_reference_frame"
                        ),
                        asset_rows=asset_rows,
                        asset_root=asset_root,
                    )
                    answer_data = answer, [geometry["evidence_id"]]
                if answer_data is None:
                    skipped.append({"video_id": video_id, "template_id": template_id, "frame": query_frame, "reason": "insufficient_evidence"})
                    continue
                answer, evidence_ids = answer_data
                step += 1
                record = _make_record(
                    template=template,
                    language=language,
                    video_id=video_id,
                    chain_id=chain_id,
                    step=step,
                    dependency=dependency,
                    query=_query("P3", query_frame),
                    answer=answer,
                    evidence_ids=evidence_ids,
                    suffix=f"{p3_execution_track}__f{query_frame:06d}",
                    frame_map=frame_map,
                )
                record.update(
                    {
                        "p3_instance_id": instance["p3_instance_id"],
                        "trigger_policy_id": policy_id,
                        "trigger_event_id": f"{instance['p3_instance_id']}__model_trigger__f{query_frame:06d}",
                        "execution_track": p3_execution_track,
                        "runtime_gold_policy": {
                            "rule": str(template["gold_policy"]["rule"]),
                            "recompute_at_query_frame": skill != 1,
                            "query_frame_source_by_track": {
                                "model_triggered": "first_model_positive_frame",
                            },
                        },
                    }
                )
                record["query"]["frame_role"] = "first_model_positive_frame"
                if keyframe_interval is not None and template_id in _CANONICAL_INTERVAL_TEMPLATE_IDS:
                    record["gold_derivation"] = keyframe_interval.derivation(
                        query_frame, policy_id="p3_canonical_p3_interval_v1"
                    )
                if skill == 4:
                    record["choice_assets"] = assets
                    record["reference_asset"] = reference
                    record["runtime_gold_policy"]["asset_lookup"] = (
                        {
                            "strategy": "precomputed_index",
                            "index": "data/annotations/benchmark_v1.4/brachial_plexus_us/p3_runtime_asset_index.jsonl",
                            "key": "video_id+query.frame+asset_type",
                            "ineligible_query_frame_behavior": "skip_s4_without_frame_substitution",
                        }
                        if track == "with_needle"
                        else {
                            "strategy": "deterministic_on_demand_cache",
                            "generator": "usvqa.datasets.brachial_plexus_us.overlays.generate_target_overlay_set",
                            "key": "video_id+query.frame+asset_type",
                            "ineligible_query_frame_behavior": "skip_s4_without_frame_substitution",
                        }
                    )
                records.append(record)
                dependency = record["qa_id"]
        elif p3_template_ids and not (p3_optimized and track == "with_needle"):
            if p3_optimized:
                all_empty = _p3_all_consistent_empty(by_type, int(video["num_frames"]))
                reason = "no_positive_mask" if all_empty else "unknown_target_annotation"
                skipped.append({"video_id": video_id, "protocol": "P3", "reason": reason})
                p3_trigger_audit.append(
                    {
                        "video_id": video_id,
                        "status": "excluded_no_positive_mask" if all_empty else "excluded_unknown",
                    }
                )
            else:
                negative_summary = _p3_negative_summary(by_type, track)
                if negative_summary is None:
                    skipped.append(
                        {
                            "video_id": video_id,
                            "protocol": "P3",
                            "reason": "no_stable_confirmation_with_complete_negative_evidence",
                        }
                    )
                    continue
                p3_instances.append(
                    _build_p3_instance(
                        video=video,
                        language=language,
                        policy=policies["p3.brachial.no_needle_target_event"],
                        event_start_frame=None,
                        confirmation_frame=None,
                        event_end_frame=None,
                        supporting_evidence_ids=[negative_summary["evidence_id"]],
                        template_ids=[],
                    )
                )

    # P4 is selected globally so W2 bins stay balanced and each video contributes at most one chain.
    if profile.get("p4_chain_policy") != "complete_positive_only":
        raise ValueError("Brachial P4 requires p4_chain_policy=complete_positive_only")
    p4_spec = P4TimingSpec(
        history_seconds=float(profile["p4_history_seconds"]),
        sampling_fps=float(profile["p4_input_sampling_fps"]),
        horizon_seconds=float(profile["forecast_horizon_seconds"]),
        bins_seconds=tuple(
            (float(bounds[0]), float(bounds[1]))
            for bounds in profile["p4_bins_seconds"]
        ),
        track=str(profile["p4_track"]),
    )
    p4_seed = int(profile["p4_selection_seed"])
    positive_candidates: dict[str, dict[int, list[dict[str, Any]]]] = {}
    negative_candidates: dict[str, list[dict[str, Any]]] = {}
    for video_id, video in video_map.items():
        by_bin, negative = _enumerate_p4_cases(
            grouped[video_id],
            video,
            frames_by_video.get(video_id, []),
            p4_spec,
            keyframe_intervals.get(video_id),
        )
        if by_bin:
            positive_candidates[video_id] = by_bin
        if negative:
            negative_candidates[video_id] = negative
    selected_positive = select_balanced_positive_cases(
        positive_candidates,
        bin_count=len(p4_spec.bins_seconds),
        seed=p4_seed,
    )
    for case in selected_positive.values():
        case["subset"] = "primary_positive"
    p4_cases = selected_positive
    p4_audit = {
        "track": p4_spec.track,
        "time_basis": "benchmark_clock",
        "source_time_role": "audit_only",
        "target": "canonical_valid_detection_window_start_frame",
        "history_seconds": p4_spec.history_seconds,
        "history_frame_count": p4_spec.sample_count,
        "input_sampling_fps": p4_spec.sampling_fps,
        "forecast_horizon_seconds": p4_spec.horizon_seconds,
        "forecast_frame_count": int(round(p4_spec.horizon_seconds * p4_spec.sampling_fps)),
        "selection_seed": p4_seed,
        "selection_policy": str(profile["p4_chain_policy"]),
        "eligible_positive_videos": len(positive_candidates),
        "eligible_negative_videos": len(negative_candidates),
        "positive_query_candidates": sum(
            len(rows) for by_bin in positive_candidates.values() for rows in by_bin.values()
        ),
        "negative_query_candidates": sum(len(rows) for rows in negative_candidates.values()),
        "selected_positive_videos": len(selected_positive),
        "selected_negative_videos": 0,
        "selected_w2_bins": dict(
            sorted(Counter(str(case["bin"] + 1) for case in selected_positive.values()).items())
        ),
    }
    negative_pool: dict[tuple[str, str, str], list[tuple[str, int]]] = defaultdict(list)
    for video_id, video in video_map.items():
        track = _track(video)
        evidence_type = "needle_target_temporal_window" if track == "with_needle" else "nerve_target_temporal_window"
        state_key = "joint_clear_state" if track == "with_needle" else "localizable_state"
        for item in grouped[video_id].get(evidence_type, []):
            if item["annotation"].get(state_key) == 0:
                negative_pool[(str(video["split"]), track, str(video["device"]))].append((video_id, int(item["frame_start"])))

    for video_id, case in p4_cases.items():
        if case is None:
            prefix = "with_needle" if _track(video_map[video_id]) == "with_needle" else "no_needle"
            if any(key.startswith(f"{prefix}_p4_") and enabled(key) for key in templates):
                skipped.append({"video_id": video_id, "protocol": "P4", "reason": "no_auditable_forecast_anchor"})
            continue
        video = video_map[video_id]
        track = _track(video)
        prefix = "with_needle" if track == "with_needle" else "no_needle"
        query_frame = int(case["query"])
        template_ids_by_step = {
            forecast_step: next(
                (
                    key
                    for key in templates
                    if key.startswith(f"{prefix}_p4_{forecast_step}_") and enabled(key)
                ),
                None,
            )
            for forecast_step in ("w1", "w2", "w3")
        }
        if any(template_id is None for template_id in template_ids_by_step.values()):
            skipped.append(
                {
                    "video_id": video_id,
                    "protocol": "P4",
                    "reason": "incomplete_chain_template_set",
                }
            )
            continue
        if not case["positive"] or case["target"] is None or case["future"] is None:
            raise AssertionError("Brachial P4 only permits complete positive chains")
        query = fixed_history_query(
            video_id=video_id,
            query_frame=query_frame,
            indices=case["timeline_indices"],
            timestamps=case["timeline_timestamps"],
            spec=p4_spec,
            seed=p4_seed,
        )
        candidate_set_id = "fs_" + _stable_token(
            f"{video_id}|{query_frame}|{case['target']}"
        )
        selected_negative = select_same_video_non_history_candidate(
            correct_frame_path=_path(
                repo_root, str(frame_map[(video_id, int(case["target"]))]["path"])
            ),
            candidates=[
                (
                    candidate_frame,
                    _path(repo_root, str(frame_map[(video_id, candidate_frame)]["path"])),
                )
                for candidate_video, candidate_frame in negative_pool[
                    (str(video["split"]), track, str(video["device"]))
                ]
                if candidate_video == video_id
            ],
            history_frames=set(query["sampled_frame_indices"]),
            query_frame=query_frame,
            seed_key=candidate_set_id,
        )
        if selected_negative is None:
            skipped.append(
                {
                    "video_id": video_id,
                    "protocol": "P4",
                    "reason": "incomplete_chain_no_same_video_non_history_non_target_distractor",
                }
            )
            continue
        negative_frame, negative_path, source_policy = selected_negative
        choice_assets, w3_answer, variants = generate_future_candidate_set(
            repo_root=repo_root,
            candidate_set_id=candidate_set_id,
            correct_frame_path=_path(
                repo_root, str(frame_map[(video_id, int(case["target"]))]["path"])
            ),
            negative_frame_paths=[negative_path],
            output_dir=repo_root
            / asset_root
            / "P4_future_candidates"
            / candidate_set_id,
            seed_key=candidate_set_id,
        )
        p4_asset_row = asset_row(
            overlay_set_id=candidate_set_id,
            video_id=video_id,
            frame=int(case["target"]),
            asset_type="future_target_frame_candidates",
            reference_asset=None,
            source_evidence_ids=[case["future"]["evidence_id"]],
            correct_choice=w3_answer,
            variant_by_choice=variants,
            negative_video_ids=[video_id],
            negative_frame_indices=[negative_frame],
            candidate_source_policy=source_policy,
        )
        chain_id = f"{video_id}__p4__chain01"
        dependency = None
        step = 0
        for forecast_step in ("w1", "w2", "w3"):
            template_id = template_ids_by_step[forecast_step]
            assert template_id is not None
            template = templates[template_id]
            answer = "A"
            if forecast_step == "w2":
                answer = ("A", "B", "C")[int(case["bin"])]
            step += 1
            record = _make_record(
                template=template,
                language=language,
                video_id=video_id,
                chain_id=chain_id,
                step=step,
                dependency=dependency,
                query=query,
                answer=answer,
                evidence_ids=[case["observed"]["evidence_id"]],
                suffix=f"f{query_frame:06d}",
                frame_map=frame_map,
            )
            if case["future"] is not None:
                record["forecast_target_evidence_ids"] = [case["future"]["evidence_id"]]
            record["p4_subset"] = str(case["subset"])
            record["p4_selection"] = {
                "policy": "w2_stratified_seeded_random",
                "seed": p4_seed,
                "time_basis": "benchmark_clock",
                "target_definition": "canonical_valid_detection_window_start_frame",
                **(
                    keyframe_intervals[video_id].derivation(
                        query_frame, policy_id="brachial_p4_canonical_interval_onset_v1"
                    )
                    if video_id in keyframe_intervals
                    else {}
                ),
                "target_frame": case["target"],
                "target_timestamp_sec": (
                    round(case["timeline_timestamps"][int(case["target"])], 6)
                    if case["target"] is not None
                    else None
                ),
                "time_to_target_seconds": (
                    round(float(case["delta_seconds"]), 6)
                    if case["delta_seconds"] is not None
                    else None
                ),
                "w2_bin_index": int(case["bin"]) + 1 if case["bin"] is not None else None,
                "source_time_audit": case["source_time_audit"],
            }
            if video_id in keyframe_intervals:
                record["gold_derivation"] = keyframe_intervals[video_id].derivation(
                    query_frame, policy_id="p4_canonical_p3_interval_v1"
                )
            if forecast_step == "w3":
                record["answer"] = w3_answer
                record["choice_assets"] = choice_assets
                asset_rows[candidate_set_id] = p4_asset_row
            records.append(record)
            dependency = record["qa_id"]

    assign_stage_bundle_dependencies(records)
    records.sort(key=lambda row: (str(row["video_id"]), str(row["protocol"]), str(row["chain_id"]), int(row["step"])))
    p3_instances.sort(key=lambda row: str(row["video_id"]))
    asset_index = [asset_rows[key] for key in sorted(asset_rows)]
    errors: list[dict[str, Any]] = []
    errors.extend(validate_qa_records(records, video_map, evidence, repo_root=repo_root))
    errors.extend(validate_p3_instances(p3_instances, video_map, evidence))
    errors.extend(validate_p3_qa_links(records, p3_instances))
    errors.extend(validate_asset_index(asset_index, records, repo_root=repo_root, expected_size=None))
    report = {
        "dataset": DATASET_ID,
        "profile_id": profile_id,
        "language": language,
        "splits": sorted(selected_splits),
        "video_count": len(selected_videos),
        "qa_count": len(records),
        "qa_by_protocol": dict(sorted(Counter(str(row["protocol"]) for row in records).items())),
        "qa_by_template": dict(sorted(Counter(str(row["template_id"]) for row in records).items())),
        "asset_set_count": len(asset_index),
        "p3_instance_count": len(p3_instances),
        "skipped_count": len(skipped),
        "error_count": len(errors),
        "parameters": {
            key: profile[key]
            for key in (
                "stable_window_duration_sec",
                "minimum_trend_points",
                "minimum_trend_duration_sec",
                "distance_trend_epsilon_per_sec",
                "closest_approach_epsilon",
                "overlap_min_pixels",
                "overlap_min_needle_ratio",
                "p4_history_seconds",
                "p4_input_sampling_fps",
                "forecast_horizon_seconds",
            )
        },
        "p4_audit": {**p4_audit, **complete_positive_chain_audit(records)},
        "split_counts": dict(sorted(Counter(row["split"] for row in split_rows).items())),
    }
    return {
        "records": records,
        "asset_index": asset_index,
        "p3_instances": p3_instances,
        "p3_trigger_audit": p3_trigger_audit,
        "splits": split_rows,
        "report": report,
        "errors": errors,
        "skipped": skipped,
    }
