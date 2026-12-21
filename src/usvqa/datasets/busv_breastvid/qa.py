"""Deterministic, review-gated P1-P3 QA generation for BUSV BreastVid."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from usvqa.paths import repository_path
from usvqa.qa.action_policy import action_from_evidence, action_from_interval_state, validate_s5_template_policy
from usvqa.qa.frozen_splits import frozen_splits
from usvqa.qa.staging import require_staging_asset_root
from usvqa.qa.chains import STAGE_ORDERS, assign_stage_bundle_dependencies
from usvqa.qa.jsonl import read_jsonl
from usvqa.qa.keyframe_interval import (
    KeyframeInterval,
    keyframe_intervals_from_instances,
)
from usvqa.qa.p4 import (
    P4TimingSpec,
    complete_positive_chain_audit,
    enumerate_single_target_cases,
    fixed_history_query,
    future_candidate_asset_row,
    generate_future_candidate_set,
    select_balanced_positive_cases,
    select_same_video_non_history_candidate,
    source_time_audit,
)
from usvqa.qa.p3 import derive_high_information_interval
from usvqa.qa.responses import free_text_fields, is_free_text
from usvqa.qa.validation import (
    validate_asset_index,
    validate_p3_instances,
    validate_p3_qa_links,
    validate_qa_records,
)


DATASET_ID = "busv_breastvid"
DEFAULT_VIDEOS = Path("data/manifests/frames_v1/busv_breastvid/videos.jsonl")
DEFAULT_FRAMES = Path("data/manifests/frames_v1/busv_breastvid/frame_index.jsonl")
DEFAULT_SPLITS = Path("data/manifests/frames_v1/busv_breastvid/qa_splits.jsonl")
DEFAULT_EVIDENCE = Path("data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/evidence.jsonl")
DEFAULT_TRIGGERS = Path("data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/trigger_events.jsonl")
DEFAULT_TEMPLATES = Path("configs/datasets/busv_breastvid/qa_templates.json")
DEFAULT_PROFILES = Path("configs/datasets/busv_breastvid/qa_profiles.json")
DEFAULT_TRIGGER_REGISTRY = Path("configs/benchmark_v1.4/trigger_policies_v2.json")
OPTIMIZED_TRIGGER_REGISTRY = Path("configs/benchmark_v1.4/p3_optimized_trigger_policies.json")
DEFAULT_REVIEW_QUEUE = Path("data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/qa_review_queue.zh.jsonl")
DEFAULT_PROVISIONAL_OUTPUT = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/qa.provisional.zh.jsonl"
)
DEFAULT_FINAL_OUTPUT = Path("data/annotations/benchmark_v1.4/busv_breastvid/qa.zh.jsonl")
DEFAULT_DERIVED_EVIDENCE = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/qa_derived_evidence.jsonl"
)
DEFAULT_ASSET_INDEX = Path("data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/p1_p2_p4_qa_asset_index.jsonl")
DEFAULT_P3_INSTANCES = Path("data/annotations/benchmark_v1.4/busv_breastvid/p3_instances.zh.jsonl")
DEFAULT_REPORT = Path("data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/runs/qa_generation_report.json")
DEFAULT_P4_ASSET_ROOT = Path("data/annotations/benchmark_v1.4/busv_breastvid/assets/P1_P2_P4/P4_future_candidates")

CHECKPOINTS = (
    ("25_percent", 1, 4),
    ("50_percent", 1, 2),
    ("75_percent", 3, 4),
)

OPTIMIZED_SINGLE_POLICY_ID = "p3.busv.single_high_bbox_area_onset"


@dataclass
class GoldContext:
    video: dict[str, Any]
    scope: str
    protocol: str
    query_frame: int
    checkpoint: str | None
    roi_by_frame: dict[int, list[dict[str, Any]]]
    trajectories: list[dict[str, Any]]
    video_label: dict[str, Any]
    trigger: dict[str, Any]
    frame_map: dict[tuple[str, int], dict[str, Any]]
    keyframe_interval: KeyframeInterval | None = None
    execution_track: str = "model_triggered"

    @property
    def video_id(self) -> str:
        return str(self.video["video_id"])

    def roi_rows(self, start: int = 0, end: int | None = None) -> list[dict[str, Any]]:
        upper = self.query_frame if end is None else end
        return [
            row
            for frame in range(start, upper + 1)
            for row in self.roi_by_frame.get(frame, [])
        ]


@dataclass
class Resolution:
    answer: str | None
    evidence_ids: list[str]
    derivation: dict[str, Any]
    designated_frames: list[tuple[str, int]]
    skip_reason: str | None = None
    reference_frame: int | None = None


Resolver = Callable[[GoldContext], Resolution]


def _stable_token(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _read_profile(path: Path, profile_id: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    profile = next(
        (item for item in payload["profiles"] if item["profile_id"] == profile_id),
        None,
    )
    if profile is None:
        raise ValueError(f"Unknown BUSV QA profile: {profile_id}")
    if profile["split_policy"]["method"] != "frozen_assignment":
        raise ValueError("BUSV QA must use the frozen benchmark assignment")
    return profile


def _read_templates(
    path: Path, protocols: set[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for item in payload["templates"]:
        validate_s5_template_policy(item)
    templates = {
        str(item["template_id"]): item
        for item in payload["templates"]
        if item.get("enabled") and item.get("protocol") in protocols
    }
    return templates, payload


def _question(template: dict[str, Any], language: str) -> str:
    question = template["question"]
    parts: list[str] = []
    legend = question.get("legend")
    if isinstance(legend, dict) and legend.get(language):
        parts.append(str(legend[language]))
    parts.append(str(question[language]))
    return " ".join(parts)


def _choices(template: dict[str, Any], language: str) -> dict[str, str]:
    return {
        str(item["id"]): str(item["text"][language])
        for item in template["response"]["options"]
    }


def _evidence_ids(rows: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(str(row["evidence_id"]) for row in rows))


def _template_order(template: dict[str, Any]) -> tuple[int, int, str]:
    protocol = str(template["protocol"])
    skill = str(template.get("skill") or template.get("forecast_step"))
    return (
        STAGE_ORDERS[protocol].index(skill),
        int((template.get("cot") or {}).get("stage_item_order", 1)),
        str(template["template_id"]),
    )


def _median(values: list[int]) -> float:
    return float(statistics.median(values))


def derive_area_trend(
    roi_by_frame: dict[int, list[dict[str, Any]]], end_frame: int
) -> tuple[str | None, dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    areas: list[int] = []
    for frame in range(end_frame + 1):
        current = roi_by_frame.get(frame, [])
        if len(current) != 1 or int(current[0]["annotation"]["area"]) <= 0:
            return None, {
                "policy_id": "single_bbox_area_trend_v1",
                "status": "incomplete_or_non_unique_roi_series",
                "first_invalid_frame": frame,
                "area_series": areas,
            }, rows + current
        rows.append(current[0])
        areas.append(int(current[0]["annotation"]["area"]))
    if len(areas) < 5:
        return None, {
            "policy_id": "single_bbox_area_trend_v1",
            "status": "fewer_than_five_frames",
            "valid_frames": len(areas),
            "area_series": areas,
        }, rows
    count = len(areas)
    width = max(1, math.floor(0.20 * count))
    middle_start = math.floor((count - width) / 2)
    early = _median(areas[:width])
    middle = _median(areas[middle_start : middle_start + width])
    late = _median(areas[count - width :])
    phase_median = float(statistics.median((early, middle, late)))
    stable = (max(early, middle, late) - min(early, middle, late)) / phase_median <= 0.10
    increase = late / early >= 1.15 and middle >= 0.95 * early and late >= 0.95 * middle
    decrease = early / late >= 1.15 and middle <= 1.05 * early and late <= 1.05 * middle
    answer = "C" if stable else "A" if increase else "B" if decrease else "D"
    return answer, {
        "policy_id": "single_bbox_area_trend_v1",
        "status": "ready",
        "valid_frames": count,
        "phase_width": width,
        "early_median_area": early,
        "middle_median_area": middle,
        "late_median_area": late,
        "area_series": areas,
        "classification_precedence": ["stable", "increase", "decrease", "non_monotonic"],
    }, rows


def derive_p4_single_max_area_target(
    roi_by_frame: dict[int, list[dict[str, Any]]],
) -> tuple[int, dict[str, Any]] | None:
    """Return the earliest frame attaining one lesion trajectory's global bbox-area maximum."""
    rows = [
        row
        for frame_rows in roi_by_frame.values()
        for row in frame_rows
        if int(row.get("annotation", {}).get("area") or 0) > 0
    ]
    instance_ids = {int(row["annotation"]["instance_id"]) for row in rows}
    if not rows or len(instance_ids) != 1:
        return None
    maximum = max(int(row["annotation"]["area"]) for row in rows)
    target = min(
        (row for row in rows if int(row["annotation"]["area"]) == maximum),
        key=lambda row: (int(row["frame_start"]), str(row["evidence_id"])),
    )
    return int(target["frame_start"]), target


def bbox_center_quadrant(
    roi: dict[str, Any], video: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    x, y, width, height = (int(value) for value in roi["annotation"]["bbox"])
    image_width = int(video["width"])
    image_height = int(video["height"])
    horizontal = "left" if 2 * x + width < image_width else "right"
    vertical = "upper" if 2 * y + height < image_height else "lower"
    answer = {
        ("left", "upper"): "A",
        ("right", "upper"): "B",
        ("left", "lower"): "C",
        ("right", "lower"): "D",
    }[(horizontal, vertical)]
    return answer, {
        "policy_id": "bbox_center_quadrant_v1",
        "horizontal_half": horizontal,
        "vertical_half": vertical,
        "midline_behavior": "right_and_lower",
    }


def stable_unique_rightmost_anchor(
    roi_by_frame: dict[int, list[dict[str, Any]]], query_frame: int
) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
    if query_frame < 2:
        return False, None, {
            "policy_id": "stable_unique_rightmost_anchor_v1",
            "status": "fewer_than_three_visible_frames",
        }
    selected: list[dict[str, Any]] = []
    selected_ids: list[int] = []
    for frame in range(query_frame - 2, query_frame + 1):
        rows = roi_by_frame.get(frame, [])
        by_instance: dict[int, dict[str, Any]] = {}
        duplicate = False
        for row in rows:
            instance_id = int(row["annotation"]["instance_id"])
            if instance_id in by_instance:
                duplicate = True
            by_instance[instance_id] = row
        if duplicate or len(by_instance) < 2:
            return False, None, {
                "policy_id": "stable_unique_rightmost_anchor_v1",
                "status": "non_unique_or_insufficient_instances",
                "frame": frame,
            }
        candidates = list(by_instance.values())
        centers = {
            int(row["annotation"]["instance_id"]): 2 * int(row["annotation"]["bbox"][0])
            + int(row["annotation"]["bbox"][2])
            for row in candidates
        }
        maximum = max(centers.values())
        rightmost_ids = [instance_id for instance_id, center in centers.items() if center == maximum]
        if len(rightmost_ids) != 1:
            return False, None, {
                "policy_id": "stable_unique_rightmost_anchor_v1",
                "status": "rightmost_center_tie",
                "frame": frame,
            }
        target_id = rightmost_ids[0]
        target = by_instance[target_id]
        target_left = int(target["annotation"]["bbox"][0])
        other_right = max(
            int(row["annotation"]["bbox"][0]) + int(row["annotation"]["bbox"][2])
            for instance_id, row in by_instance.items()
            if instance_id != target_id
        )
        if target_left < other_right:
            return False, None, {
                "policy_id": "stable_unique_rightmost_anchor_v1",
                "status": "horizontal_intervals_overlap",
                "frame": frame,
            }
        selected.append(target)
        selected_ids.append(target_id)
    if len(set(selected_ids)) != 1:
        return False, None, {
            "policy_id": "stable_unique_rightmost_anchor_v1",
            "status": "rightmost_identity_changed",
            "instance_ids": selected_ids,
        }
    return True, selected[-1], {
        "policy_id": "stable_unique_rightmost_anchor_v1",
        "status": "eligible",
        "window_start": query_frame - 2,
        "window_end": query_frame,
        "gold_only_instance_id": selected_ids[-1],
    }


def unique_rightward_target_at_frame(
    roi_by_frame: dict[int, list[dict[str, Any]]], query_frame: int
) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
    """Select the uniquely most rightward target using only the current frame."""
    rows = roi_by_frame.get(query_frame, [])
    if len(rows) < 2:
        return False, None, {
            "policy_id": "current_frame_unique_rightward_target_v1",
            "status": "insufficient_current_frame_targets",
            "frame": query_frame,
        }
    centers = {
        int(row["annotation"]["instance_id"]): 2 * int(row["annotation"]["bbox"][0])
        + int(row["annotation"]["bbox"][2])
        for row in rows
    }
    maximum = max(centers.values())
    selected_ids = [instance_id for instance_id, center in centers.items() if center == maximum]
    if len(selected_ids) != 1:
        return False, None, {
            "policy_id": "current_frame_unique_rightward_target_v1",
            "status": "current_frame_center_tie",
            "frame": query_frame,
        }
    target_id = selected_ids[0]
    target = next(row for row in rows if int(row["annotation"]["instance_id"]) == target_id)
    return True, target, {
        "policy_id": "current_frame_unique_rightward_target_v1",
        "status": "eligible",
        "frame": query_frame,
        "gold_only_instance_id": target_id,
    }


def _trigger_resolution(
    context: GoldContext, answer: str, policy_id: str
) -> Resolution:
    return Resolution(
        answer,
        [str(context.trigger["evidence_id"])],
        {"policy_id": policy_id},
        [("trigger_evidence_frame", int(context.trigger["query_frame"]))],
    )


def _resolve_context(context: GoldContext) -> Resolution:
    if context.protocol == "P3":
        if context.execution_track == "model_triggered":
            rows = context.roi_by_frame.get(context.query_frame, [])
            if not rows:
                earlier = context.roi_rows(end=context.query_frame)
                rows = earlier[-1:] if earlier else []
            return Resolution(
                "A" if rows else None,
                _evidence_ids(rows),
                {
                    "policy_id": "dataset_identity_and_instance_scope_context",
                    "dataset": DATASET_ID,
                    "instance_scope": context.scope,
                    "runtime_query_frame": context.query_frame,
                },
                [("current_trigger_frame", context.query_frame)],
                None if rows else "no_visible_roi_at_runtime_trigger",
            )
        return _trigger_resolution(context, "A", "dataset_identity_and_instance_scope_context")
    if context.protocol == "P1":
        evidence = [str(context.trigger["evidence_id"])]
        designated: list[tuple[str, int]] = []
    else:
        rows = context.roi_by_frame.get(context.query_frame, [])
        if not rows:
            earlier = context.roi_rows(end=context.query_frame)
            rows = earlier[-1:] if earlier else []
        evidence = _evidence_ids(rows)
        designated = [("current_checkpoint_frame", context.query_frame)]
    return Resolution(
        "A",
        evidence,
        {
            "policy_id": "dataset_identity_and_instance_scope_context",
            "dataset": DATASET_ID,
            "instance_scope": context.scope,
        },
        designated,
    )


def _resolve_single_continuity(context: GoldContext) -> Resolution:
    valid = all(len(context.roi_by_frame.get(frame, [])) == 1 for frame in range(int(context.video["num_frames"])))
    answer = "A" if valid else "B"
    evidence = _evidence_ids(context.roi_rows(end=int(context.video["num_frames"]) - 1) + context.trajectories)
    return Resolution(answer, evidence, {"policy_id": "single_track_continuity", "complete": valid}, [])


def _resolve_multi_window(context: GoldContext) -> Resolution:
    return _trigger_resolution(context, "A", "co_visible_multi_instance_window")


def _resolve_single_trend(context: GoldContext) -> Resolution:
    answer, derivation, rows = derive_area_trend(context.roi_by_frame, context.query_frame)
    if answer is None and context.protocol == "P1":
        return Resolution(None, _evidence_ids(rows), derivation, [], "incomplete_single_area_series")
    return Resolution(
        answer or "D",
        _evidence_ids(rows),
        derivation,
        [("current_checkpoint_frame", context.query_frame)] if context.protocol == "P2" else [],
    )


def _visible_counts(context: GoldContext, end_frame: int) -> list[int]:
    return [
        len({int(row["annotation"]["instance_id"]) for row in context.roi_by_frame.get(frame, [])})
        for frame in range(end_frame + 1)
    ]


def _resolve_multi_count_pattern(context: GoldContext) -> Resolution:
    counts = _visible_counts(context, int(context.video["num_frames"]) - 1)
    if len(set(counts)) == 1:
        answer = "A"
    else:
        starts = [
            frame
            for frame in range(max(0, len(counts) - 2))
            if all(counts[index] >= 2 for index in range(frame, frame + 3))
        ]
        answer = (
            "B"
            if starts and starts[0] > 0 and counts[starts[0] - 1] < 2
            else "C"
        )
    return Resolution(
        answer,
        _evidence_ids(context.roi_rows(end=len(counts) - 1)),
        {"policy_id": "visible_instance_count_v1", "count_series": counts},
        [],
    )


def _resolve_single_quadrant(context: GoldContext) -> Resolution:
    frame = int(context.trigger["query_frame"]) if context.protocol == "P1" else context.query_frame
    rows = context.roi_by_frame.get(frame, [])
    if len(rows) != 1:
        return Resolution(None, _evidence_ids(rows), {}, [], "target_roi_not_unique_at_designated_frame")
    answer, derivation = bbox_center_quadrant(rows[0], context.video)
    evidence = [str(rows[0]["evidence_id"])]
    if context.protocol == "P1":
        evidence.insert(0, str(context.trigger["evidence_id"]))
    role = "representative_frame" if context.protocol == "P1" else "current_checkpoint_frame"
    return Resolution(answer, evidence, derivation, [(role, frame)], reference_frame=frame)


def _resolve_public_label(context: GoldContext) -> Resolution:
    category = str(context.video_label["annotation"]["category"])
    answer = {"benign": "A", "malignant": "B"}.get(category)
    if answer is None:
        raise ValueError(f"Unsupported BUSV public category: {category}")
    return Resolution(
        answer,
        [str(context.video_label["evidence_id"])],
        {"policy_id": "video_public_category", "category": category},
        [],
    )


def _resolve_multi_conclusion(context: GoldContext) -> Resolution:
    frame = int(context.trigger["query_frame"])
    eligible, _, anchor = stable_unique_rightmost_anchor(context.roi_by_frame, frame)
    rows = context.roi_rows(start=max(0, frame - 2), end=frame)
    return Resolution(
        "A" if eligible else "D",
        [str(context.trigger["evidence_id"]), *_evidence_ids(rows)],
        {"policy_id": "multi_full_sequence_supported_conclusion_v1", "anchor": anchor},
        [("registered_multi_instance_confirmation_frame", frame)],
    )


def _resolve_single_presence(context: GoldContext) -> Resolution:
    if context.keyframe_interval is not None:
        interval = context.keyframe_interval
        evidence = (
            [str(context.trigger["evidence_id"])]
            if context.query_frame >= interval.start_frame
            else _evidence_ids(context.roi_rows(end=context.query_frame))
        )
        return Resolution(
            "A" if context.query_frame >= interval.start_frame else "B",
            evidence,
            interval.derivation(context.query_frame, policy_id="single_target_present_by_keyframe_interval_v1"),
            [("current_checkpoint_frame", context.query_frame)],
        )
    rows = context.roi_rows(end=context.query_frame)
    return Resolution(
        "A" if rows else "B",
        _evidence_ids(rows[-1:] if rows else []),
        {"policy_id": "single_target_present_by_query", "present": bool(rows)},
        [("current_checkpoint_frame", context.query_frame)],
    )


def _resolve_multi_prefix_window(context: GoldContext) -> Resolution:
    if context.keyframe_interval is not None:
        interval = context.keyframe_interval
        formed = context.query_frame >= interval.start_frame
        evidence = (
            [str(context.trigger["evidence_id"])]
            if formed
            else _evidence_ids(context.roi_rows(end=context.query_frame))
        )
        return Resolution(
            "A" if formed else "B",
            evidence,
            interval.derivation(context.query_frame, policy_id="multi_target_presence_by_keyframe_interval_v1"),
            [("current_checkpoint_frame", context.query_frame)],
        )
    event_frame = int(context.trigger["query_frame"])
    formed = event_frame <= context.query_frame
    if formed:
        evidence = [str(context.trigger["evidence_id"])]
    else:
        evidence = _evidence_ids(context.roi_rows(end=context.query_frame))
    return Resolution(
        "A" if formed else "B",
        evidence,
        {
            "policy_id": "visible_instance_count_v1.p2_stable_window_rule",
            "formed_by_query": formed,
            "gold_event_frame": event_frame,
        },
        [("current_checkpoint_frame", context.query_frame)],
    )


def _resolve_multi_count_at_query(context: GoldContext) -> Resolution:
    frame = next(
        (index for index in range(context.query_frame, -1, -1) if context.roi_by_frame.get(index)),
        None,
    )
    if frame is None:
        return Resolution("D", [], {"policy_id": "visible_instance_count_v1", "status": "no_visible_roi"}, [])
    rows = context.roi_by_frame[frame]
    count = len({int(row["annotation"]["instance_id"]) for row in rows})
    answer = {1: "A", 2: "B", 3: "C"}.get(count, "D")
    return Resolution(
        answer,
        _evidence_ids(rows),
        {"policy_id": "visible_instance_count_v1", "q_star": frame, "visible_instance_count": count},
        [("current_checkpoint_frame", context.query_frame)],
    )


def _resolve_anchored_quadrant(context: GoldContext) -> Resolution:
    eligible, target, anchor = unique_rightward_target_at_frame(
        context.roi_by_frame, context.query_frame
    )
    rows = context.roi_by_frame.get(context.query_frame, [])
    if not eligible or target is None:
        return Resolution(None, _evidence_ids(rows), anchor, [], "ambiguous_target_anchor")
    answer, quadrant = bbox_center_quadrant(target, context.video)
    return Resolution(
        answer,
        _evidence_ids(rows),
        {"policy_id": "current_frame_unique_rightward_target_v1", "anchor": anchor, "quadrant": quadrant},
        [("current_checkpoint_frame", context.query_frame)],
        reference_frame=context.query_frame,
    )


def _resolve_single_action(context: GoldContext) -> Resolution:
    if context.keyframe_interval is not None and context.protocol in {"P1", "P2", "P4"}:
        interval = context.keyframe_interval
        interval_state = interval.state(context.query_frame)
        evidence = (
            [str(context.trigger["evidence_id"])]
            if context.query_frame >= interval.start_frame
            else _evidence_ids(context.roi_rows(end=context.query_frame))
        )
        return Resolution(
            action_from_interval_state(interval_state),
            evidence,
            interval.derivation(context.query_frame, policy_id="single_target_interval_action_v1"),
            [("current_checkpoint_frame", context.query_frame)],
        )
    trend, derivation, rows = derive_area_trend(context.roi_by_frame, context.query_frame)
    answer = action_from_evidence(
        affirmative_valid=trend == "C",
        evidence_sufficient=trend is not None,
    )
    return Resolution(
        answer,
        _evidence_ids(rows),
        {"policy_id": "single_prefix_geometry_action_v1", "source_trend": trend, "source_derivation": derivation},
        [("current_checkpoint_frame", context.query_frame)],
    )


def _resolve_multi_action(context: GoldContext) -> Resolution:
    if context.keyframe_interval is not None and context.protocol in {"P1", "P2", "P4"}:
        interval = context.keyframe_interval
        interval_state = interval.state(context.query_frame)
        evidence = (
            [str(context.trigger["evidence_id"])]
            if context.query_frame >= interval.start_frame
            else _evidence_ids(context.roi_rows(end=context.query_frame))
        )
        return Resolution(
            action_from_interval_state(interval_state),
            evidence,
            interval.derivation(context.query_frame, policy_id="multi_target_interval_action_v1"),
            [("current_checkpoint_frame", context.query_frame)],
        )
    eligible, _, anchor = stable_unique_rightmost_anchor(context.roi_by_frame, context.query_frame)
    rows = context.roi_rows(start=max(0, context.query_frame - 2), end=context.query_frame)
    return Resolution(
        "B" if eligible else "A",
        _evidence_ids(rows),
        {"policy_id": "multi_prefix_geometry_action_v1", "anchor": anchor},
        [("current_checkpoint_frame", context.query_frame)],
    )


def _resolve_multi_confirmed(context: GoldContext) -> Resolution:
    if context.execution_track == "model_triggered":
        start = max(0, context.query_frame - 2)
        rows = context.roi_rows(start=start, end=context.query_frame)
        counts = _visible_counts(context, context.query_frame)[start:]
        formed = len(counts) == 3 and all(count >= 2 for count in counts)
        return Resolution(
            "A" if formed else "B",
            _evidence_ids(rows),
            {
                "policy_id": "multi_instance_runtime_three_frame_window",
                "window_start": start,
                "window_end": context.query_frame,
                "visible_instance_counts": counts,
            },
            [("current_trigger_frame", context.query_frame)],
            None if rows else "no_visible_roi_at_runtime_trigger",
        )
    return _trigger_resolution(context, "A", "multi_instance_first_confirmed_window")


def _resolve_single_relative_area(context: GoldContext) -> Resolution:
    if context.execution_track == "model_triggered":
        frame = context.query_frame
        current_rows = context.roi_by_frame.get(frame, [])
        previous_rows = context.roi_by_frame.get(frame - 1, []) if frame > 0 else []
        if len(current_rows) != 1 or len(previous_rows) != 1:
            return Resolution(
                None,
                _evidence_ids(previous_rows + current_rows),
                {"policy_id": "single_runtime_relative_bbox_area_change_v1"},
                [],
                "runtime_trigger_or_previous_roi_not_unique",
            )
        current_area = int(current_rows[0]["annotation"]["area"])
        previous_area = int(previous_rows[0]["annotation"]["area"])
        increase = current_area - previous_area
        return Resolution(
            "A" if 10 * increase >= previous_area else "B",
            _evidence_ids(previous_rows + current_rows),
            {
                "policy_id": "single_runtime_relative_bbox_area_change_v1",
                "previous_bbox_area": previous_area,
                "current_bbox_area": current_area,
                "area_increase_numerator": increase,
                "area_increase_denominator": previous_area,
                "threshold_numerator": 1,
                "threshold_denominator": 10,
            },
            [("previous_frame", frame - 1), ("current_trigger_frame", frame)],
        )
    gold = context.trigger["annotation"]["p3_s3_relative_bbox_area_gold"]
    if gold["status"] == "skip_trigger_at_frame_zero":
        return Resolution(None, [str(context.trigger["evidence_id"])], dict(gold), [], "trigger_at_frame_zero")
    answer = str(gold["gold_option"])
    frame = int(context.trigger["query_frame"])
    current_rows = context.roi_by_frame.get(frame, [])
    previous_rows = context.roi_by_frame.get(frame - 1, [])
    evidence = [str(context.trigger["evidence_id"]), *_evidence_ids(previous_rows + current_rows)]
    return Resolution(
        answer,
        evidence,
        {"policy_id": "single_peak_relative_bbox_area_change_v1", **dict(gold)},
        [("previous_frame", frame - 1), ("representative_frame", frame)],
    )


def _resolve_multi_state(context: GoldContext) -> Resolution:
    if context.execution_track == "model_triggered":
        frame = context.query_frame
        start = max(0, frame - 2)
        rows = context.roi_rows(start=start, end=frame)
        counts = _visible_counts(context, frame)
        window = counts[start:]
        formed = len(window) == 3 and all(count >= 2 for count in window)
        if not formed:
            answer = "C"
        elif start == 0:
            answer = "B"
        else:
            answer = "A" if counts[start - 1] < 2 else "B"
        return Resolution(
            answer,
            _evidence_ids(rows),
            {
                "policy_id": "multi_instance_runtime_window_state_v1",
                "window_start": start,
                "window_end": frame,
                "visible_instance_counts": window,
            },
            [("current_trigger_frame", frame)],
            None if rows else "no_visible_roi_at_runtime_trigger",
        )
    annotation = context.trigger["annotation"]
    answer = "A" if annotation["formation_observed"] else "B" if annotation["starts_multi_instance"] else "D"
    return _trigger_resolution(context, answer, "multi_instance_first_confirmed_window_state")


def _resolve_multi_trigger_action(context: GoldContext) -> Resolution:
    if context.execution_track == "model_triggered":
        frame = context.query_frame
        eligible, _, anchor = stable_unique_rightmost_anchor(context.roi_by_frame, frame)
        rows = context.roi_rows(start=max(0, frame - 2), end=frame)
        return Resolution(
            "B" if eligible else "A",
            _evidence_ids(rows),
            {"policy_id": "multi_runtime_trigger_action_v1", "anchor": anchor},
            [("current_trigger_frame", frame)],
            None if rows else "no_visible_roi_at_runtime_trigger",
        )
    frame = int(context.trigger["query_frame"])
    eligible, _, anchor = stable_unique_rightmost_anchor(context.roi_by_frame, frame)
    rows = context.roi_rows(start=max(0, frame - 2), end=frame)
    return Resolution(
        "B" if eligible else "A",
        [str(context.trigger["evidence_id"]), *_evidence_ids(rows)],
        {"policy_id": "multi_trigger_action_v1", "anchor": anchor},
        [("gold_confirmation_frame", frame)],
    )


RESOLVERS: dict[str, Resolver] = {
    "dataset_identity_and_instance_scope_context": _resolve_context,
    "single_track_continuity": _resolve_single_continuity,
    "co_visible_multi_instance_window": _resolve_multi_window,
    "robust_single_track_area_trend": _resolve_single_trend,
    "full_sequence_visible_instance_count_pattern": _resolve_multi_count_pattern,
    "bbox_center_quadrant": _resolve_single_quadrant,
    "video_public_category": _resolve_public_label,
    "multi_target_supported_conclusion": _resolve_multi_conclusion,
    "single_target_present_by_query": _resolve_single_presence,
    "prefix_three_frame_multi_instance_window": _resolve_multi_prefix_window,
    "causal_single_target_geometry_state": _resolve_single_trend,
    "visible_instance_count_at_query": _resolve_multi_count_at_query,
    "bbox_center_quadrant_at_query": _resolve_single_quadrant,
    "anchored_target_quadrant_at_query": _resolve_anchored_quadrant,
    "current_frame_rightward_target_center_quadrant": _resolve_anchored_quadrant,
    "single_target_geometry_action": _resolve_single_action,
    "multi_target_geometry_action": _resolve_multi_action,
    "multi_instance_first_confirmed_window": _resolve_multi_confirmed,
    "relative_bbox_area_at_single_peak_frame": _resolve_single_relative_area,
    "multi_instance_first_confirmed_window_state": _resolve_multi_state,
    "multi_instance_trigger_action": _resolve_multi_trigger_action,
}


def _query(
    protocol: str,
    frame: int,
    *,
    checkpoint: str | None = None,
    trigger_type: str | None = None,
) -> dict[str, Any]:
    if protocol == "P1":
        return {
            "mode": "full_video",
            "trigger": "video_end",
            "frame": frame,
            "visible_frame_start": 0,
            "visible_frame_end": frame,
            "end_of_stream": True,
            "source_end_known": True,
        }
    if protocol == "P2":
        return {
            "mode": "causal_prefix_checkpoint",
            "trigger": "checkpoint",
            "checkpoint": checkpoint,
            "checkpoint_visible_to_model": False,
            "total_frames_visible_to_model": False,
            "frame": frame,
            "visible_frame_start": 0,
            "visible_frame_end": frame,
            "end_of_stream": False,
            "source_end_known": False,
        }
    if trigger_type == "offline_gold_anchor":
        return {
            "mode": "offline_gold_anchor",
            "trigger": "offline_gold_selected_after_complete_video",
            "frame_role": "offline_gold_anchor_frame",
            "frame": frame,
            "visible_frame_start": max(0, frame - 1),
            "visible_frame_end": frame,
            "end_of_stream": True,
            "source_end_known": True,
            "selection_metadata_visible_to_model": False,
        }
    return {
        "mode": "p3_s_chain_anchor",
        "trigger": "first_positive_or_gold_confirmation",
        "frame_role": "gold_confirmation_frame",
        "frame": frame,
        "visible_frame_start": 0,
        "visible_frame_end": frame,
        "end_of_stream": False,
        "source_end_known": False,
    }


def _runtime_input(
    context: GoldContext,
    query: dict[str, Any],
    designated: list[tuple[str, int]],
    trigger_type: str | None,
) -> dict[str, Any]:
    if context.protocol == "P1":
        input_mode = "full_video"
    elif context.protocol == "P4":
        input_mode = "fixed_history_window"
    elif trigger_type == "offline_gold_anchor":
        input_mode = "explicit_selected_frames"
    else:
        input_mode = "causal_prefix"
    result = {
        "input_mode": input_mode,
        "frame_manifest": DEFAULT_FRAMES.as_posix(),
        "visible_frame_start": query["visible_frame_start"],
        "visible_frame_end": query["visible_frame_end"],
        "designated_frames": [
            {
                "role": role,
                "frame_index": frame,
                "path": str(context.frame_map[(context.video_id, frame)]["path"]),
            }
            for role, frame in designated
        ],
        "offline_selection_metadata_visible_to_model": False,
    }
    if context.protocol == "P4":
        result["sampled_frames"] = [
            {
                "frame_index": frame,
                "path": str(context.frame_map[(context.video_id, frame)]["path"]),
            }
            for frame in query["sampled_frame_indices"]
        ]
    return result


def _build_p3_instance(
    context: GoldContext,
    policy: dict[str, Any],
    language: str,
    template_ids: list[str],
) -> dict[str, Any]:
    video_id = context.video_id
    frame = int(context.trigger["query_frame"])
    event_id = str(context.trigger["trigger_id"])
    trigger_type = str(policy["type"])
    evaluation_type = str(policy["evaluation_type"])
    if trigger_type != "streaming_event" or evaluation_type != "causal_event_detection":
        raise ValueError(
            "UTEval 1.5 P3 plans require streaming causal event detection"
        )
    if evaluation_type == "causal_event_detection":
        annotation = context.trigger["annotation"]
        if context.trigger["trigger_policy"] == OPTIMIZED_SINGLE_POLICY_ID:
            event_start = frame
            event_end = int(annotation["interval_end_frame"])
        else:
            event_start = int(annotation["window_start_frame"])
            minimum_targets = int(policy["selection_rule"]["minimum_simultaneous_targets"])
            event_end = frame
            while event_end + 1 < int(context.video["num_frames"]):
                visible_instances = {
                    int(row["annotation"]["instance_id"])
                    for row in context.roi_by_frame.get(event_end + 1, [])
                }
                if len(visible_instances) < minimum_targets:
                    break
                event_end += 1
        valid_detection_window: dict[str, int] | None = {
            "start_frame": frame,
            "end_frame": event_end,
        }
    else:
        event_start = frame
        event_end = frame
        valid_detection_window = None
    base: dict[str, Any] = {
        "schema_version": "p3_instance.v1",
        "p3_instance_id": f"{video_id}__p3__instance01",
        "video_id": video_id,
        "protocol": "P3",
        "trigger_policy_id": str(policy["policy_id"]),
        "trigger_policy_type": trigger_type,
        "evaluation_type": evaluation_type,
        "event_type": str(policy["event_code"]),
        "gold_event": {
            "status": "present",
            "event_id": event_id,
            "event_start_frame": event_start,
            "confirmation_frame": frame,
            "event_end_frame": event_end,
            "valid_detection_window": valid_detection_window,
            "supporting_evidence_ids": [str(context.trigger["evidence_id"])],
            "visibility": "evaluator_only",
        },
        "same_query_frame_within_track": True,
        "s_chain_template_ids": template_ids,
        "semantic_scope": context.scope,
    }
    base["event_gate"] = {
        "question": str(policy["event_gate"]["question"][language]),
        "negative_answer": "No",
        "positive_answer": "Yes",
    }
    base["stream"] = {
        "start_frame": 0,
        "evaluator_end_frame": int(context.video["num_frames"]) - 1,
        "frame_stride": int(policy.get("frame_stride", 1)),
        "input_policy": "incremental_prefix_only",
        "stop_conditions": list(policy["stop_conditions"]),
        "end_of_stream": False,
        "source_end_known": False,
        "gold_stream_label": "positive_event",
    }
    base["gold_event"].update(
        {"gold_before_confirmation": "No", "gold_at_confirmation": "Yes"}
    )
    base["execution_tracks"] = {
        "model_triggered": {
            "chain_id": f"{video_id}__p3__model_triggered__chain01",
            "gate_execution": "framewise_from_frame_0",
            "query_frame_source": "first_model_positive_frame",
            "run_s_chain": True,
        },
    }
    if context.trigger["trigger_policy"] == OPTIMIZED_SINGLE_POLICY_ID:
        base["gold_derivation"] = {
            key: context.trigger["annotation"][key]
            for key in (
                "anchor_frame",
                "interval_start_frame",
                "interval_end_frame",
                "maximum_area",
                "threshold_numerator",
                "threshold_denominator",
            )
        }
    return base


def _optimized_single_trigger(
    video: dict[str, Any],
    roi_by_frame: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    video_id = str(video["video_id"])
    samples: list[tuple[int, int | None]] = []
    roi_by_index: dict[int, dict[str, Any]] = {}
    for frame in range(int(video["num_frames"])):
        rows = roi_by_frame.get(frame, [])
        if len(rows) != 1:
            samples.append((frame, None))
            continue
        row = rows[0]
        area = int(row["annotation"]["area"])
        samples.append((frame, area if area > 0 else None))
        roi_by_index[frame] = row
    interval = derive_high_information_interval(samples)
    if interval is None:
        raise ValueError(f"Single-target BUSV video has no positive ROI area: {video_id}")

    onset = interval.event_start_frame
    current = roi_by_index[onset]
    previous = roi_by_index.get(onset - 1)
    if previous is None:
        relative_gold: dict[str, Any] = {
            "status": "skip_trigger_at_frame_zero",
            "previous_frame_index": None,
            "previous_source_evidence_ids": [],
            "previous_bbox_area": None,
            "area_increase_numerator": None,
            "area_increase_denominator": None,
            "threshold_numerator": 1,
            "threshold_denominator": 10,
            "gold_option": None,
        }
    else:
        previous_area = int(previous["annotation"]["area"])
        current_area = int(current["annotation"]["area"])
        increase = current_area - previous_area
        relative_gold = {
            "status": "ready",
            "previous_frame_index": onset - 1,
            "previous_source_evidence_ids": [str(previous["evidence_id"])],
            "previous_frame_path": str(previous["annotation"]["frame_path"]),
            "previous_bbox_area": previous_area,
            "area_increase_numerator": increase,
            "area_increase_denominator": previous_area,
            "threshold_numerator": 1,
            "threshold_denominator": 10,
            "gold_option": "A" if 10 * increase >= previous_area else "B",
        }

    evidence_id = f"{video_id}__trigger__single_high_bbox_area_onset__f{onset:06d}"
    return {
        "evidence_id": evidence_id,
        "trigger_id": evidence_id,
        "video_id": video_id,
        "instance_scope": "single_instance",
        "evidence_type": "single_instance_high_bbox_area_interval",
        "frame_start": onset,
        "frame_end": onset,
        "event_start_frame": onset,
        "query_frame": onset,
        "trigger_policy": OPTIMIZED_SINGLE_POLICY_ID,
        "label": "single_instance_high_bbox_area_onset",
        "annotation": {
            "selected_frame_index": onset,
            "interval_start_frame": interval.event_start_frame,
            "anchor_frame": interval.anchor_frame,
            "interval_end_frame": interval.event_end_frame,
            "maximum_area": interval.maximum_area,
            "threshold_numerator": interval.threshold_numerator,
            "threshold_denominator": interval.threshold_denominator,
            "bbox": [int(value) for value in current["annotation"]["bbox"]],
            "bbox_area": int(current["annotation"]["area"]),
            "source_annotation_id": int(current["annotation"]["source_annotation_id"]),
            "selected_source_evidence_id": str(current["evidence_id"]),
            "frame_path": str(current["annotation"]["frame_path"]),
            "gold_only_instance_id": int(current["annotation"]["instance_id"]),
            "p3_s3_relative_bbox_area_gold": relative_gold,
        },
        "source_evidence_ids": [str(roi_by_index[frame]["evidence_id"]) for frame in sorted(roi_by_index)],
        "source": {
            "evidence_file": DEFAULT_EVIDENCE.as_posix(),
            "rule": "earliest_global_maximum_anchored_contiguous_90_percent_interval",
        },
        "causal_mode": "streaming_high_information_interval_onset",
        "model_triggered_supported": True,
    }


def _base_record(
    *,
    template: dict[str, Any],
    language: str,
    context: GoldContext,
    chain_id: str,
    step: int,
    query: dict[str, Any],
    resolution: Resolution,
    suffix: str,
    trigger_type: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "qa_id": f"{context.video_id}__{template['template_id']}__{suffix}",
        "template_id": str(template["template_id"]),
        "dataset": DATASET_ID,
        "video_id": context.video_id,
        "split": str(context.video["split"]),
        "instance_scope": context.scope,
        "protocol": str(template["protocol"]),
        "skill": str(template.get("skill") or template.get("forecast_step")),
        "chain_id": chain_id,
        "step": step,
        "depends_on": [],
        "context_from": [],
        "cot": dict(template.get("cot") or {}),
        "query": query,
        "question": _question(template, language),
        "response_type": str(template["response"]["type"]),
        "choices": _choices(template, language),
        "answer_rule": str(template["gold_policy"]["rule"]),
        "answer_policy_ref": template["gold_policy"].get("parameters_ref"),
        "answer_evidence_ids": resolution.evidence_ids,
        "runtime_input": _runtime_input(
            context, query, resolution.designated_frames, trigger_type
        ),
        "proposed_answer": resolution.answer,
        "proposed_answer_source": "deterministic_registered_rule",
        "gold_derivation": resolution.derivation,
        "publication_review_required": False,
        "review_status": "not_required",
    }
    if is_free_text(template):
        row.update(free_text_fields(template, language, str(resolution.answer)))
    if resolution.reference_frame is not None:
        row["reference_asset"] = str(
            context.frame_map[(context.video_id, resolution.reference_frame)]["path"]
        )
    if context.protocol == "P3":
        row["p3_instance_id"] = f"{context.video_id}__p3__instance01"
        row["trigger_policy_id"] = str(context.trigger["trigger_policy"])
        row["trigger_event_id"] = str(context.trigger["trigger_id"])
        row["p3_trigger_type"] = trigger_type
        row["runtime_gold_policy"] = {
            "model_triggered": "first_model_positive_frame",
            "future_frames_visible": False,
        }
    return row


def _append_p4_records(
    *,
    repo_root: Path,
    asset_root: Path,
    language: str,
    video: dict[str, Any],
    frame_rows: list[dict[str, Any]],
    frame_map: dict[tuple[str, int], dict[str, Any]],
    roi_by_frame: dict[int, list[dict[str, Any]]],
    trajectories: list[dict[str, Any]],
    video_label: dict[str, Any],
    trigger: dict[str, Any],
    keyframe_interval: KeyframeInterval | None,
    templates: list[dict[str, Any]],
    case: dict[str, Any],
    distractor_targets: dict[str, tuple[int, dict[str, Any]]],
    video_map: dict[str, dict[str, Any]],
    spec: P4TimingSpec,
    seed: int,
    review_queue: list[dict[str, Any]],
    asset_rows: dict[str, dict[str, Any]],
    skipped: list[dict[str, Any]],
) -> None:
    video_id = str(video["video_id"])
    query_frame = int(case["query"])
    target_frame = int(case["target"]) if case["target"] is not None else None
    observed_rows = roi_by_frame.get(query_frame, [])
    if len(observed_rows) != 1:
        raise ValueError(f"BUSV P4 query requires one ROI at {video_id}/{query_frame}")
    future_rows = roi_by_frame.get(target_frame, []) if target_frame is not None else []
    if target_frame is not None and len(future_rows) != 1:
        raise ValueError(f"BUSV P4 target requires one ROI at {video_id}/{target_frame}")
    context = GoldContext(
        video=video,
        scope="single_instance",
        protocol="P4",
        query_frame=query_frame,
        checkpoint=None,
        roi_by_frame=roi_by_frame,
        trajectories=trajectories,
        video_label=video_label,
        trigger=trigger,
        frame_map=frame_map,
        keyframe_interval=keyframe_interval,
    )
    query = fixed_history_query(
        video_id=video_id,
        query_frame=query_frame,
        indices=case["timeline_indices"],
        timestamps=case["timeline_timestamps"],
        spec=spec,
        seed=seed,
    )
    areas = {
        frame: int(rows[0]["annotation"]["area"])
        for frame, rows in roi_by_frame.items()
        if len(rows) == 1
    }
    if not case["positive"] or target_frame is None or not future_rows:
        raise AssertionError("BUSV P4 only permits complete positive chains")
    correct_path = repository_path(
        repo_root, frame_map[(video_id, target_frame)]["path"]
    )
    candidate_set_id = "fs_" + _stable_token(
        f"{video_id}|{query_frame}|{target_frame}|benchmark_clock", 24
    )
    selected_negative = select_same_video_non_history_candidate(
        correct_frame_path=correct_path,
        candidates=[
            (
                frame,
                repository_path(repo_root, frame_map[(video_id, frame)]["path"]),
            )
            for frame, area in areas.items()
            if frame != target_frame and area < areas[target_frame]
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
        return
    negative_frame, negative_path, source_policy = selected_negative
    choice_assets, w3_answer, variants = generate_future_candidate_set(
        repo_root=repo_root,
        correct_frame_path=correct_path,
        negative_frame_paths=[negative_path],
        output_dir=repo_root / asset_root / "P4_future_candidates" / candidate_set_id,
        seed_key=candidate_set_id,
    )
    p4_asset_row = future_candidate_asset_row(
        candidate_set_id=candidate_set_id,
        video_id=video_id,
        target_frame=target_frame,
        source_evidence_ids=[str(future_rows[0]["evidence_id"])],
        correct_choice=w3_answer,
        variant_by_choice=variants,
        negative_video_ids=[video_id],
        negative_frame_indices=[negative_frame],
        candidate_source_policy=source_policy,
    )
    chain_id = f"{video_id}__p4__chain01"
    step = 0
    for template in templates:
        forecast_step = str(template["forecast_step"])
        if forecast_step in {"W2", "W3"} and not case["positive"]:
            continue
        step += 1
        answer = "A" if case["positive"] else "B"
        if forecast_step == "W2":
            answer = ("A", "B", "C")[int(case["bin"])]
        resolution = Resolution(
            answer=answer,
            evidence_ids=[str(observed_rows[0]["evidence_id"])],
            derivation={
                "policy_id": "busv_p4_canonical_interval_onset_v1",
                "benchmark_fps": spec.sampling_fps,
                "query_frame": query_frame,
                "target_frame": target_frame,
                "target_area": areas.get(target_frame) if target_frame is not None else None,
                "w2_bin_index": int(case["bin"]) + 1 if case["bin"] is not None else None,
                **(
                    keyframe_interval.derivation(
                        query_frame, policy_id="busv_p4_canonical_interval_onset_v1"
                    )
                    if keyframe_interval is not None
                    else {}
                ),
            },
            designated_frames=[],
        )
        row = _base_record(
            template=template,
            language=language,
            context=context,
            chain_id=chain_id,
            step=step,
            query=query,
            resolution=resolution,
            suffix=f"f{query_frame:06d}",
            trigger_type=None,
        )
        row.pop("answer_evidence_ids", None)
        row.pop("skill", None)
        row["forecast_step"] = forecast_step
        row["observed_evidence_ids"] = [str(observed_rows[0]["evidence_id"])]
        row["forecast_target_evidence_ids"] = (
            [str(future_rows[0]["evidence_id"])] if future_rows else []
        )
        row["p4_subset"] = str(case["subset"])
        row["p4_selection"] = {
            "policy": "w2_stratified_seeded_random",
            "seed": seed,
            "time_basis": "benchmark_clock",
            "target_definition": "canonical_valid_detection_window_start_frame",
            "target_frame": target_frame,
            "target_timestamp_sec": (
                round(case["timeline_timestamps"][target_frame], 6)
                if target_frame is not None
                else None
            ),
            "time_to_target_seconds": (
                round(float(case["delta_seconds"]), 6)
                if case["delta_seconds"] is not None
                else None
            ),
            "w2_bin_index": int(case["bin"]) + 1 if case["bin"] is not None else None,
            "source_time_audit": source_time_audit(
                video,
                frame_rows,
                query_frame=query_frame,
                target_frame=target_frame,
            ),
        }
        if forecast_step == "W3":
            answer = w3_answer
            row["choice_assets"] = choice_assets
            row["proposed_answer"] = w3_answer
            asset_rows[candidate_set_id] = p4_asset_row
        else:
            row["proposed_answer"] = answer
        row["proposed_answer_source"] = "deterministic_benchmark_clock_rule"
        row["publication_review_required"] = False
        row["review_status"] = "not_required"
        review_queue.append(row)


def _compact_derivation(
    value: Any,
    *,
    derived_evidence_id: str,
    path: str = "annotation.gold_derivation",
) -> Any:
    if isinstance(value, dict):
        compact: dict[str, Any] = {}
        for key, item in value.items():
            item_path = f"{path}.{key}"
            if key.endswith("evidence_ids") or key in {"area_series", "count_series"}:
                compact[f"{key}_ref"] = {
                    "evidence_id": derived_evidence_id,
                    "path": item_path,
                    "item_count": len(item) if isinstance(item, list) else None,
                }
            else:
                compact[key] = _compact_derivation(
                    item,
                    derived_evidence_id=derived_evidence_id,
                    path=item_path,
                )
        return compact
    if isinstance(value, list) and len(value) > 12:
        return {
            "evidence_id": derived_evidence_id,
            "path": path,
            "item_count": len(value),
        }
    if isinstance(value, list):
        return [
            _compact_derivation(
                item,
                derived_evidence_id=derived_evidence_id,
                path=f"{path}[{index}]",
            )
            for index, item in enumerate(value)
        ]
    return value


def _derive_qa_evidence(
    row: dict[str, Any],
    resolution: Resolution,
    source_evidence: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    qa_id = str(row["qa_id"])
    evidence_id = f"{qa_id}__derived_evidence"
    source_ids = list(dict.fromkeys(resolution.evidence_ids))
    unknown = [item for item in source_ids if item not in source_evidence]
    if unknown:
        raise ValueError(f"Unknown BUSV source evidence for {qa_id}: {unknown[:3]}")
    query_frame = int(row["query"]["frame"])
    derived = {
        "evidence_id": evidence_id,
        "video_id": str(row["video_id"]),
        "evidence_type": "qa_rule_derivation",
        "frame_start": int(row["query"]["visible_frame_start"]),
        "frame_end": query_frame,
        "label": "deterministic_rule_gold",
        "annotation": {
            "qa_id": qa_id,
            "template_id": str(row["template_id"]),
            "protocol": str(row["protocol"]),
            "skill": str(row["skill"]),
            "answer_rule": str(row["answer_rule"]),
            "policy_id": resolution.derivation.get("policy_id"),
            "gold_option": resolution.answer,
            "query_frame": query_frame,
            "designated_frames": [
                {"role": role, "frame_index": frame}
                for role, frame in resolution.designated_frames
            ],
            "source_evidence_count": len(source_ids),
            "gold_derivation": copy.deepcopy(resolution.derivation),
        },
        "source_evidence_ids": source_ids,
        "source": {
            "file": DEFAULT_DERIVED_EVIDENCE.as_posix(),
            "selector": f"qa_id={qa_id}",
            "generation": "deterministic_registered_rule",
        },
    }
    row["answer_evidence_ids"] = [evidence_id]
    compact = _compact_derivation(
        resolution.derivation,
        derived_evidence_id=evidence_id,
    )
    compact["derived_evidence_id"] = evidence_id
    compact["source_evidence_count"] = len(source_ids)
    compact["gold_option"] = resolution.answer
    row["gold_derivation"] = compact
    return derived


def validate_qa_derived_evidence(
    records: list[dict[str, Any]],
    derived_rows: list[dict[str, Any]],
    source_evidence: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    records = [row for row in records if row.get("protocol") != "P4"]
    derived_by_id = {str(row.get("evidence_id")): row for row in derived_rows}
    if len(derived_by_id) != len(derived_rows):
        errors.append({"message": "duplicate BUSV QA derived evidence_id"})
    record_by_id = {str(row["qa_id"]): row for row in records}
    if len(derived_rows) != len(records):
        errors.append(
            {
                "message": "BUSV QA and derived-evidence counts differ",
                "qa_count": len(records),
                "derived_evidence_count": len(derived_rows),
            }
        )
    for record in records:
        qa_id = str(record["qa_id"])
        answer_ids = record.get("answer_evidence_ids")
        if not isinstance(answer_ids, list) or len(answer_ids) != 1:
            errors.append(
                {"qa_id": qa_id, "message": "QA must reference exactly one derived evidence record"}
            )
            continue
        derived = derived_by_id.get(str(answer_ids[0]))
        if derived is None:
            errors.append({"qa_id": qa_id, "message": "QA derived evidence is missing"})
            continue
        annotation = derived.get("annotation") or {}
        if annotation.get("qa_id") != qa_id:
            errors.append({"qa_id": qa_id, "message": "derived evidence links another QA"})
        if derived.get("video_id") != record.get("video_id"):
            errors.append({"qa_id": qa_id, "message": "derived evidence links another video"})
        if derived.get("frame_end") != record.get("query", {}).get("frame"):
            errors.append({"qa_id": qa_id, "message": "derived evidence does not end at the query frame"})
        if annotation.get("gold_option") != record.get("proposed_answer", record.get("answer")):
            errors.append({"qa_id": qa_id, "message": "derived evidence gold option differs from QA"})
        source_ids = derived.get("source_evidence_ids")
        if not isinstance(source_ids, list) or not source_ids:
            errors.append({"qa_id": qa_id, "message": "derived evidence has no source evidence"})
            continue
        if len(source_ids) != len(set(source_ids)):
            errors.append({"qa_id": qa_id, "message": "derived evidence repeats source evidence"})
        if annotation.get("source_evidence_count") != len(source_ids):
            errors.append({"qa_id": qa_id, "message": "derived source-evidence count is inconsistent"})
        for source_id in source_ids:
            source = source_evidence.get(str(source_id))
            if source is None:
                errors.append(
                    {"qa_id": qa_id, "message": "derived evidence has an unknown source", "evidence_id": source_id}
                )
                continue
            if source.get("video_id") != record.get("video_id"):
                errors.append(
                    {"qa_id": qa_id, "message": "derived source evidence belongs to another video"}
                )
            source_end = source.get("frame_end")
            query_frame = record.get("query", {}).get("frame")
            if (
                record.get("protocol") in {"P2", "P3"}
                and isinstance(source_end, int)
                and isinstance(query_frame, int)
                and source_end > query_frame
            ):
                errors.append(
                    {"qa_id": qa_id, "message": "derived source evidence is after query.frame"}
                )
    for derived in derived_rows:
        qa_id = str((derived.get("annotation") or {}).get("qa_id"))
        if qa_id not in record_by_id:
            errors.append(
                {"evidence_id": derived.get("evidence_id"), "message": "orphan QA derived evidence"}
            )
    return errors


def _materialize_records(
    queue: list[dict[str, Any]], answers: dict[str, str], *, status: str
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source in queue:
        answer = answers.get(str(source["qa_id"]))
        if answer is None:
            continue
        row = copy.deepcopy(source)
        row.pop("proposed_answer", None)
        row.pop("proposed_answer_source", None)
        if row.get("response_type") == "free_text":
            row.pop("choices", None)
            row.pop("answer", None)
        else:
            row["answer"] = answer
        row["generation_status"] = status
        if status == "review_approved":
            row["review_status"] = "approved"
        elif status == "auto_rule_approved":
            row["review_status"] = "not_required"
            row["publication_review_required"] = False
        records.append(row)
    assign_stage_bundle_dependencies(records)
    records.sort(
        key=lambda row: (
            str(row["video_id"]),
            str(row["protocol"]),
            str(row["chain_id"]),
            int(row["step"]),
        )
    )
    return records


def finalize_review_queue(
    queue: list[dict[str, Any]], review_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_by_id = {str(row["qa_id"]): row for row in queue}
    decisions: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    for review in review_rows:
        qa_id = review.get("qa_id")
        if qa_id not in source_by_id:
            errors.append({"qa_id": qa_id, "message": "review references an unknown QA"})
            continue
        if qa_id in decisions:
            errors.append({"qa_id": qa_id, "message": "duplicate review decision"})
            continue
        if review.get("decision") not in {"approve", "reject"}:
            errors.append({"qa_id": qa_id, "message": "review decision must be approve or reject"})
            continue
        decisions[str(qa_id)] = review
    missing = sorted(set(source_by_id) - set(decisions))
    if missing:
        errors.append(
            {
                "message": "not every review-queue row has a decision",
                "missing_count": len(missing),
                "first_missing_qa_ids": missing[:10],
            }
        )
    answers: dict[str, str] = {}
    approved: list[dict[str, Any]] = []
    for qa_id, source in source_by_id.items():
        review = decisions.get(qa_id)
        if not review or review["decision"] == "reject":
            continue
        proposed = str(source["proposed_answer"])
        answer = str(review.get("answer") or proposed)
        if answer not in source["choices"]:
            errors.append({"qa_id": qa_id, "message": "reviewed answer is not a choice key"})
            continue
        if answer != proposed and not str(review.get("override_reason") or "").strip():
            errors.append({"qa_id": qa_id, "message": "answer override requires a reason"})
            continue
        approved.append(source)
        answers[qa_id] = answer
    if errors:
        return [], errors
    return _materialize_records(approved, answers, status="review_approved"), []


def _asset_index(records: list[dict[str, Any]], repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    errors: list[dict[str, Any]] = []
    for row in records:
        for frame in row.get("runtime_input", {}).get("designated_frames", []):
            key = (str(row["video_id"]), int(frame["frame_index"]), str(frame["path"]))
            grouped[key].append(str(row["qa_id"]))
    result: list[dict[str, Any]] = []
    for (video_id, frame, path), qa_ids in sorted(grouped.items()):
        absolute = repository_path(repo_root, path)
        if not absolute.is_file():
            errors.append({"video_id": video_id, "frame": frame, "message": "designated frame asset is missing", "path": path})
        result.append(
            {
                "asset_id": "raw_" + _stable_token(f"{video_id}|{frame}|{path}", 24),
                "asset_type": "raw_frame_reference",
                "video_id": video_id,
                "frame_index": frame,
                "path": path,
                "qa_ids": sorted(qa_ids),
                "correctness_encoded_in_path": False,
            }
        )
    return result, errors


def build_busv_qa(
    repo_root: Path,
    *,
    language: str = "zh",
    profile_id: str = "busv_p1_p3_v1",
    splits: set[str] | None = None,
    template_filter: str | None = None,
    limit_videos: int | None = None,
    review_rows: list[dict[str, Any]] | None = None,
    p3_optimized: bool = True,
    asset_root: Path | None = None,
    p3_runtime_query_frames: dict[str, int] | None = None,
    p3_plans: list[dict[str, Any]] | None = None,
    p3_execution_track: str = "model_triggered",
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
    protocols = set(profile["enabled_protocols"])
    templates, template_payload = _read_templates(repo_root / DEFAULT_TEMPLATES, protocols)
    if p3_runtime_query_frames is not None:
        templates = {
            key: value for key, value in templates.items() if value.get("protocol") == "P3"
        }
    else:
        templates = {
            key: value for key, value in templates.items() if value.get("protocol") != "P3"
        }
    missing_resolvers = sorted(
        {
            str(template["gold_policy"]["rule"])
            for template in templates.values()
            if template["protocol"] != "P4"
            and str(template["gold_policy"]["rule"]) not in RESOLVERS
        }
    )
    if missing_resolvers:
        raise ValueError(f"Missing BUSV gold resolvers: {missing_resolvers}")

    videos = read_jsonl(repo_root / DEFAULT_VIDEOS)
    frames = read_jsonl(repo_root / DEFAULT_FRAMES)
    base_evidence = read_jsonl(repo_root / DEFAULT_EVIDENCE)
    trigger_rows = read_jsonl(repo_root / DEFAULT_TRIGGERS)
    keyframe_intervals = keyframe_intervals_from_instances(p3_plans)
    video_by_id = {str(row["video_id"]): row for row in videos}
    frame_map = {
        (str(row["video_id"]), int(row["frame_index"])): row for row in frames
    }
    frames_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame_row in frames:
        frames_by_video[str(frame_row["video_id"])].append(frame_row)
    roi_by_video_frame: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    trajectories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels: dict[str, dict[str, Any]] = {}
    for row in base_evidence:
        video_id = str(row["video_id"])
        if row["evidence_type"] == "lesion_roi":
            roi_by_video_frame[video_id][int(row["frame_start"])].append(row)
        elif row["evidence_type"] == "lesion_roi_trajectory":
            trajectories[video_id].append(row)
        elif row["evidence_type"] == "video_level_classification":
            labels[video_id] = row
    if p3_optimized:
        old_triggers = {str(row["video_id"]): row for row in trigger_rows}
        trigger_rows = [
            (
                _optimized_single_trigger(video, roi_by_video_frame[str(video["video_id"])])
                if old_triggers[str(video["video_id"])]["instance_scope"] == "single_instance"
                else old_triggers[str(video["video_id"])]
            )
            for video in sorted(videos, key=lambda row: str(row["video_id"]))
        ]
    evidence_rows = base_evidence + trigger_rows
    evidence = {str(row["evidence_id"]): row for row in evidence_rows}
    if len(evidence) != len(evidence_rows):
        raise ValueError("Duplicate evidence_id across BUSV base and trigger evidence")
    triggers = {str(row["video_id"]): row for row in trigger_rows}
    if len(triggers) != len(trigger_rows):
        raise ValueError("A BUSV video has multiple materialized trigger events")

    policy_registry = OPTIMIZED_TRIGGER_REGISTRY if p3_optimized else DEFAULT_TRIGGER_REGISTRY
    registry = json.loads((repo_root / policy_registry).read_text(encoding="utf-8"))
    policy_by_id = {
        str(row["policy_id"]): row
        for row in registry["p3_dataset_policies"][DATASET_ID]
    }
    split_options = (
        {"expected_digest": frozen_assignment_expected_digest}
        if frozen_assignment_expected_digest is not None
        else {}
    )
    split_rows = frozen_splits(repo_root, DATASET_ID, videos, **split_options)
    assigned = {row["video_id"]: row["split"] for row in split_rows}
    selected_splits = splits or set(profile["output_splits"])
    selected_videos = [
        dict(video, split=assigned[str(video["video_id"])])
        for video in sorted(videos, key=lambda row: str(row["video_id"]))
        if assigned[str(video["video_id"])] in selected_splits
    ]
    if p3_runtime_query_frames is not None:
        selected_videos = [
            video
            for video in selected_videos
            if str(video["video_id"]) in p3_runtime_query_frames
        ]
    if limit_videos is not None:
        selected_videos = selected_videos[:limit_videos]
    selected_video_map = {str(row["video_id"]): row for row in selected_videos}

    ordered_templates = sorted(
        templates.values(), key=lambda item: (str(item["protocol"]), _template_order(item))
    )
    if template_filter is not None:
        ordered_templates = [
            item
            for item in ordered_templates
            if template_filter in str(item["template_id"])
        ]

    p4_templates = [
        template
        for template in ordered_templates
        if template["protocol"] == "P4"
        and template.get("scope", {}).get("track") == "single_target"
    ]
    p4_selected_cases: dict[str, dict[str, Any]] = {}
    p4_target_by_video: dict[str, tuple[int, dict[str, Any]]] = {}
    p4_asset_rows: dict[str, dict[str, Any]] = {}
    p4_audit: dict[str, Any] = {
        "track": profile.get("p4_track"),
        "time_basis": "benchmark_clock",
        "source_time_role": "audit_only",
        "eligible_positive_videos": 0,
        "eligible_negative_videos": 0,
        "positive_query_candidates": 0,
        "negative_query_candidates": 0,
        "selected_positive_videos": 0,
        "selected_negative_videos": 0,
        "selected_w2_bins": {},
    }
    if p4_templates:
        if profile.get("p4_chain_policy") != "complete_positive_only":
            raise ValueError("BUSV P4 requires p4_chain_policy=complete_positive_only")
        p4_spec = P4TimingSpec(
            history_seconds=float(profile["p4_history_seconds"]),
            sampling_fps=float(profile["p4_input_sampling_fps"]),
            horizon_seconds=float(profile["p4_forecast_horizon_seconds"]),
            bins_seconds=tuple(
                (float(bounds[0]), float(bounds[1]))
                for bounds in profile["p4_bins_seconds"]
            ),
            track=str(profile["p4_track"]),
        )
        positive_candidates: dict[str, dict[int, list[dict[str, Any]]]] = {}
        negative_candidates: dict[str, list[dict[str, Any]]] = {}
        for video in selected_videos:
            video_id = str(video["video_id"])
            trigger = triggers.get(video_id)
            if trigger is None or str(trigger["instance_scope"]) != "single_instance":
                continue
            interval = keyframe_intervals.get(video_id)
            if interval is None:
                continue
            target_rows = roi_by_video_frame[video_id].get(interval.start_frame, [])
            if len(target_rows) != 1:
                continue
            target = (interval.start_frame, target_rows[0])
            p4_target_by_video[video_id] = target
            by_bin, negative = enumerate_single_target_cases(
                video=video,
                frame_rows=frames_by_video.get(video_id, []),
                target_frame=target[0],
                spec=p4_spec,
            )
            if by_bin:
                positive_candidates[video_id] = by_bin
            if negative:
                negative_candidates[video_id] = negative
        p4_seed = int(profile["p4_selection_seed"])
        selected_positive = select_balanced_positive_cases(
            positive_candidates,
            bin_count=len(p4_spec.bins_seconds),
            seed=p4_seed,
        )
        for case in selected_positive.values():
            case["subset"] = "primary_positive"
        p4_selected_cases = selected_positive
        p4_audit = {
            "track": p4_spec.track,
            "time_basis": "benchmark_clock",
            "source_time_role": "audit_only",
            "target": profile["p4_target_policy"],
            "history_seconds": p4_spec.history_seconds,
            "history_frame_count": p4_spec.sample_count,
            "input_sampling_fps": p4_spec.sampling_fps,
            "forecast_horizon_seconds": p4_spec.horizon_seconds,
            "forecast_frame_count": int(round(p4_spec.horizon_seconds * p4_spec.sampling_fps)),
            "selection_seed": p4_seed,
            "selection_policy": str(profile["p4_chain_policy"]),
            "single_instance_target_frame_count": len(p4_target_by_video),
            "multi_instance_excluded_count": sum(
                str(triggers[str(video["video_id"])]["instance_scope"]) != "single_instance"
                for video in selected_videos
            ),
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
    else:
        p4_spec = None

    review_queue: list[dict[str, Any]] = []
    derived_evidence: list[dict[str, Any]] = []
    p3_instances: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for raw_video in selected_videos:
        video_id = str(raw_video["video_id"])
        video = dict(raw_video)
        trigger = triggers.get(video_id)
        label = labels.get(video_id)
        if trigger is None or label is None:
            raise ValueError(f"Incomplete BUSV trigger or label evidence for {video_id}")
        scope = str(trigger["instance_scope"])
        keyframe_interval = keyframe_intervals.get(video_id)
        cardinality = "single" if scope == "single_instance" else "multi"
        scope_templates = [
            template
            for template in ordered_templates
            if template.get("scope", {}).get("target_cardinality") == cardinality
        ]
        policy = policy_by_id.get(str(trigger["trigger_policy"]))
        if policy is None:
            raise ValueError(f"Unknown BUSV trigger policy for {video_id}")
        trigger_type = str(policy["type"])
        p3_template_ids = [
            str(template["template_id"])
            for template in scope_templates
            if template["protocol"] == "P3"
        ]
        base_context = GoldContext(
            video=video,
            scope=scope,
            protocol="P3",
            query_frame=int(trigger["query_frame"]),
            checkpoint=None,
            roi_by_frame=roi_by_video_frame[video_id],
            trajectories=trajectories[video_id],
            video_label=label,
            trigger=trigger,
            frame_map=frame_map,
            keyframe_interval=keyframe_interval,
            execution_track=p3_execution_track,
        )
        if p3_template_ids:
            p3_instances.append(
                _build_p3_instance(base_context, policy, language, p3_template_ids)
            )

        contexts: list[tuple[str, str, str | None, int, str]] = []
        if any(template["protocol"] == "P1" for template in scope_templates):
            contexts.append(
                (
                    "P1",
                    f"{video_id}__p1__chain01",
                    None,
                    int(video["num_frames"]) - 1,
                    "end",
                )
            )
        if any(template["protocol"] == "P2" for template in scope_templates):
            for checkpoint, numerator, denominator in CHECKPOINTS:
                q = numerator * (int(video["num_frames"]) - 1) // denominator
                contexts.append(
                    (
                        "P2",
                        f"{video_id}__p2__{checkpoint}__chain01",
                        checkpoint,
                        q,
                        checkpoint,
                    )
                )
        if p3_template_ids:
            c = (
                int(p3_runtime_query_frames[video_id])
                if p3_runtime_query_frames is not None
                else int(trigger["query_frame"])
            )
            if (video_id, c) not in frame_map:
                raise ValueError(f"P3 runtime query frame is unavailable: {video_id}:{c}")
            contexts.append(
                (
                    "P3",
                    f"{video_id}__p3__{p3_execution_track}__chain01",
                    None,
                    c,
                    f"f{c:06d}",
                )
            )

        for protocol, chain_id, checkpoint, query_frame, suffix in contexts:
            context = GoldContext(
                video=video,
                scope=scope,
                protocol=protocol,
                query_frame=query_frame,
                checkpoint=checkpoint,
                roi_by_frame=roi_by_video_frame[video_id],
                trajectories=trajectories[video_id],
                video_label=label,
                trigger=trigger,
                frame_map=frame_map,
                keyframe_interval=keyframe_interval,
                execution_track="model_triggered",
            )
            query = _query(
                protocol,
                query_frame,
                checkpoint=checkpoint,
                trigger_type=trigger_type if protocol == "P3" else None,
            )
            if protocol == "P3" and p3_execution_track == "model_triggered":
                query["frame_role"] = "first_model_positive_frame"
            step = 0
            for template in (
                item for item in scope_templates if item["protocol"] == protocol
            ):
                rule = str(template["gold_policy"]["rule"])
                resolution = RESOLVERS[rule](context)
                if resolution.skip_reason:
                    skipped.append(
                        {
                            "video_id": video_id,
                            "split": str(video["split"]),
                            "instance_scope": scope,
                            "protocol": protocol,
                            "template_id": str(template["template_id"]),
                            "checkpoint": checkpoint,
                            "query_frame": query_frame,
                            "reason": resolution.skip_reason,
                        }
                    )
                    continue
                if resolution.answer not in _choices(template, language):
                    raise ValueError(
                        f"Invalid automatic answer for {video_id}/{template['template_id']}"
                    )
                if not resolution.evidence_ids:
                    raise ValueError(
                        f"No answer evidence for {video_id}/{template['template_id']}"
                    )
                step += 1
                qa_row = _base_record(
                    template=template,
                    language=language,
                    context=context,
                    chain_id=chain_id,
                    step=step,
                    query=query,
                    resolution=resolution,
                    suffix=suffix,
                    trigger_type=trigger_type if protocol == "P3" else None,
                )
                if protocol == "P3":
                    qa_row["execution_track"] = p3_execution_track
                    if p3_execution_track == "model_triggered":
                        qa_row["trigger_event_id"] = (
                            f"{qa_row['p3_instance_id']}__model_trigger__f{query_frame:06d}"
                        )
                derived_evidence.append(
                    _derive_qa_evidence(qa_row, resolution, evidence)
                )
                review_queue.append(qa_row)

        p4_case = p4_selected_cases.get(video_id)
        if p4_case is not None and p4_spec is not None:
            _append_p4_records(
                repo_root=repo_root,
                asset_root=asset_root,
                language=language,
                video=video,
                frame_rows=frames_by_video.get(video_id, []),
                frame_map=frame_map,
                roi_by_frame=roi_by_video_frame[video_id],
                trajectories=trajectories[video_id],
                video_label=label,
                trigger=trigger,
                keyframe_interval=keyframe_interval,
                templates=p4_templates,
                case=p4_case,
                distractor_targets=p4_target_by_video,
                video_map=selected_video_map,
                spec=p4_spec,
                seed=int(profile["p4_selection_seed"]),
                review_queue=review_queue,
                asset_rows=p4_asset_rows,
                skipped=skipped,
            )

    assign_stage_bundle_dependencies(review_queue)
    review_queue.sort(
        key=lambda row: (
            str(row["video_id"]),
            str(row["protocol"]),
            str(row["chain_id"]),
            int(row["step"]),
        )
    )
    proposed_answers = {
        str(row["qa_id"]): str(row["proposed_answer"]) for row in review_queue
    }
    provisional = _materialize_records(
        review_queue, proposed_answers, status="provisional_unreviewed"
    )
    provisional_assets, asset_errors = _asset_index(provisional, repo_root)
    provisional_p4_records = [row for row in provisional if row["protocol"] == "P4"]
    provisional_p4_ids = {
        Path(str(path)).parent.name
        for row in provisional_p4_records
        for path in (row.get("choice_assets") or {}).values()
    }
    provisional_p4_assets = [
        row for key, row in sorted(p4_asset_rows.items()) if key in provisional_p4_ids
    ]
    provisional_assets.extend(provisional_p4_assets)
    asset_errors.extend(
        validate_asset_index(
            provisional_p4_assets,
            provisional_p4_records,
            repo_root=repo_root,
            expected_size=None,
        )
    )
    derived_evidence.sort(key=lambda row: str(row["evidence_id"]))
    derived_ids = {str(row["evidence_id"]) for row in derived_evidence}
    evidence_with_derived = {
        **evidence,
        **{str(row["evidence_id"]): row for row in derived_evidence},
    }

    errors: list[dict[str, Any]] = []
    collisions = sorted(derived_ids.intersection(evidence))
    if collisions:
        errors.append(
            {
                "message": "BUSV QA derived evidence collides with source evidence",
                "evidence_ids": collisions[:10],
            }
        )
    if len({row["qa_id"] for row in review_queue}) != len(review_queue):
        errors.append({"message": "review queue contains duplicate qa_id values"})
    errors.extend(
        validate_qa_derived_evidence(review_queue, derived_evidence, evidence)
    )
    errors.extend(
        validate_qa_records(
            provisional, selected_video_map, evidence_with_derived, repo_root=repo_root
        )
    )
    errors.extend(validate_p3_instances(p3_instances, selected_video_map, evidence))
    errors.extend(validate_p3_qa_links(provisional, p3_instances))
    errors.extend(asset_errors)

    complete_generation = (
        template_filter is None
        and limit_videos is None
        and selected_splits == set(profile["output_splits"])
    )
    if complete_generation:
        expected = profile["expected_static_generation_audit"]
        actual_by_protocol = Counter(row["protocol"] for row in provisional)
        if len(selected_videos) != int(expected["videos"]):
            errors.append({"message": "BUSV generated video count differs from profile audit"})
        if len(trigger_rows) != int(expected["trigger_events"]):
            errors.append({"message": "BUSV trigger-event count differs from profile audit"})
        if len(provisional) != int(expected["qa_total"]):
            errors.append(
                {
                    "message": "BUSV QA count differs from profile audit",
                    "expected": int(expected["qa_total"]),
                    "actual": len(provisional),
                }
            )
        if len(derived_evidence) != int(expected["qa_derived_evidence"]):
            errors.append(
                {
                    "message": "BUSV QA derived-evidence count differs from profile audit",
                    "expected": int(expected["qa_derived_evidence"]),
                    "actual": len(derived_evidence),
                }
            )
        for protocol, count in expected["qa_by_protocol"].items():
            if actual_by_protocol[protocol] != int(count):
                errors.append(
                    {
                        "message": "BUSV protocol QA count differs from profile audit",
                        "protocol": protocol,
                        "expected": int(count),
                        "actual": actual_by_protocol[protocol],
                    }
                )

    final_records: list[dict[str, Any]] = []
    final_assets: list[dict[str, Any]] = []
    review_errors: list[dict[str, Any]] = []
    if review_rows is None:
        final_records = _materialize_records(
            review_queue, proposed_answers, status="auto_rule_approved"
        )
        final_assets = provisional_assets
    else:
        final_records, review_errors = finalize_review_queue(review_queue, review_rows)
        if not review_errors:
            errors.extend(
                validate_qa_records(
                    final_records,
                    selected_video_map,
                    evidence_with_derived,
                    repo_root=repo_root,
                )
            )
            errors.extend(validate_p3_qa_links(final_records, p3_instances))
            final_assets, final_asset_errors = _asset_index(final_records, repo_root)
            final_p4_records = [row for row in final_records if row["protocol"] == "P4"]
            final_p4_ids = {
                Path(str(path)).parent.name
                for row in final_p4_records
                for path in (row.get("choice_assets") or {}).values()
            }
            final_p4_assets = [
                row for key, row in sorted(p4_asset_rows.items()) if key in final_p4_ids
            ]
            final_assets.extend(final_p4_assets)
            final_asset_errors.extend(
                validate_asset_index(
                    final_p4_assets,
                    final_p4_records,
                    repo_root=repo_root,
                    expected_size=None,
                )
            )
            errors.extend(final_asset_errors)
        errors.extend(review_errors)

    records_for_report = final_records if not review_errors else provisional
    report = {
        "dataset": DATASET_ID,
        "profile_id": profile_id,
        "language": language,
        "generation_mode": (
            "manual_review_override" if review_rows is not None else "automatic_rule_gold"
        ),
        "splits": sorted(selected_splits),
        "video_count": len(selected_videos),
        "video_count_by_split": dict(
            sorted(Counter(str(row["split"]) for row in selected_videos).items())
        ),
        "video_count_by_scope": dict(
            sorted(Counter(str(triggers[str(row["video_id"])]["instance_scope"]) for row in selected_videos).items())
        ),
        "review_queue_count": len(review_queue),
        "provisional_candidate_count": len(provisional),
        "final_candidate_count": len(final_records),
        "qa_by_protocol": dict(
            sorted(Counter(str(row["protocol"]) for row in records_for_report).items())
        ),
        "qa_by_template": dict(
            sorted(Counter(str(row["template_id"]) for row in records_for_report).items())
        ),
        "answer_distribution_by_template": {
            template_id: dict(
                sorted(
                    Counter(
                        str(row.get("answer", "free_text"))
                        for row in records_for_report
                        if row["template_id"] == template_id
                    ).items()
                )
            )
            for template_id in sorted(
                {str(row["template_id"]) for row in records_for_report}
            )
        },
        "p3_instance_count": len(p3_instances),
        "p3_instance_count_by_type": dict(
            sorted(Counter(str(row["trigger_policy_type"]) for row in p3_instances).items())
        ),
        "qa_derived_evidence_count": len(derived_evidence),
        "qa_derived_source_reference_count": sum(
            len(row["source_evidence_ids"]) for row in derived_evidence
        ),
        "qa_derived_max_source_references": max(
            (len(row["source_evidence_ids"]) for row in derived_evidence),
            default=0,
        ),
        "qa_evidence_reference_policy": "exactly_one_qa_rule_derivation_per_qa",
        "qa_max_answer_evidence_ids": max(
            (len(row.get("answer_evidence_ids", [])) for row in provisional),
            default=0,
        ),
        "qa_max_serialized_characters": max(
            (
                len(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                for row in provisional
            ),
            default=0,
        ),
        "qa_derived_evidence_file": DEFAULT_DERIVED_EVIDENCE.as_posix(),
        "asset_count": len(final_assets if final_records else provisional_assets),
        "skipped_count": len(skipped),
        "skipped_by_reason": dict(
            sorted(Counter(str(row["reason"]) for row in skipped).items())
        ),
        "error_count": len(errors),
        "deferred_protocols": profile["deferred_protocols"],
        "p4_audit": {
            **p4_audit,
            **complete_positive_chain_audit(records_for_report),
            "generated_p4_qa_count": sum(
                row["protocol"] == "P4" for row in records_for_report
            ),
        },
        "template_version": template_payload["version"],
    }
    return {
        "review_queue": review_queue,
        "provisional_records": provisional,
        "records": final_records,
        "derived_evidence": derived_evidence,
        "asset_index": final_assets if final_records else provisional_assets,
        "p3_instances": p3_instances,
        "p3_trigger_evidence": trigger_rows,
        "splits": split_rows,
        "skipped": skipped,
        "errors": errors,
        "report": report,
    }
