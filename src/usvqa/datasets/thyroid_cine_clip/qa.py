"""Rule-derived P1-P3 QA generation for thyroid cine clips."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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

from .overlays import asset_row, generate_lesion_overlay_set


DATASET_ID = "thyroid_cine_clip"
DEFAULT_VIDEOS = Path("data/manifests/frames_v1/thyroid_cine_clip/videos.jsonl")
DEFAULT_FRAMES = Path("data/manifests/frames_v1/thyroid_cine_clip/frame_index.jsonl")
DEFAULT_SPLITS = Path("data/manifests/frames_v1/thyroid_cine_clip/qa_splits.jsonl")
DEFAULT_EVIDENCE = Path("data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/evidence.jsonl")
DEFAULT_AREA_GOLD = Path("data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/runs/area_gold_candidates.jsonl")
DEFAULT_P3_GOLD = Path("data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/runs/p3_trigger_gold.jsonl")
DEFAULT_TEMPLATES = Path("configs/datasets/thyroid_cine_clip/qa_templates.json")
DEFAULT_PROFILES = Path("configs/datasets/thyroid_cine_clip/qa_profiles.json")
DEFAULT_TRIGGER_REGISTRY = Path("configs/benchmark_v1.4/trigger_policies_v2.json")
OPTIMIZED_TRIGGER_REGISTRY = Path("configs/benchmark_v1.4/p3_optimized_trigger_policies.json")
DEFAULT_AUDIT_OUTPUT = Path("data/annotations/benchmark_v1.4/thyroid_cine_clip/qa_rule_audit.zh.jsonl")
DEFAULT_FINAL_OUTPUT = Path("data/annotations/benchmark_v1.4/thyroid_cine_clip/qa.zh.jsonl")
DEFAULT_ASSET_INDEX = Path("data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/p1_p2_p4_qa_asset_index.jsonl")
DEFAULT_P3_INSTANCES = Path("data/annotations/benchmark_v1.4/thyroid_cine_clip/p3_instances.zh.jsonl")
DEFAULT_REPORT = Path("data/annotations/benchmark_v1.4/_build_artifacts/thyroid_cine_clip/runs/qa_generation_report.json")
DEFAULT_ASSET_ROOT = Path("data/annotations/benchmark_v1.4/thyroid_cine_clip/assets/P1_P2_P4/overlays")
DEFAULT_P4_ASSET_ROOT = Path("data/annotations/benchmark_v1.4/thyroid_cine_clip/assets/P1_P2_P4/P4_future_candidates")

CHECKPOINTS = (("25_percent", 1, 4), ("50_percent", 1, 2), ("75_percent", 3, 4))
VIEW_ANSWERS = {
    ("right", "transverse"): "A",
    ("right", "longitudinal"): "B",
    ("left", "transverse"): "C",
    ("left", "longitudinal"): "D",
}
REGION_ANSWERS = {
    "superior": "A",
    "middle": "B",
    "inferior": "C",
    "isthmus": "D",
    "mid_inferior": "E",
}

OPTIMIZED_P3_POLICY_ID = "p3.thyroid.high_mask_area_onset"


def _stable_token(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _path(repo_root: Path, value: str) -> Path:
    return repository_path(repo_root, value)


def _read_profile(path: Path, profile_id: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    profile = next((item for item in payload["profiles"] if item["profile_id"] == profile_id), None)
    if profile is None:
        raise ValueError(f"Unknown thyroid QA profile: {profile_id}")
    if profile.get("split_policy", {}).get("method") != "frozen_assignment":
        raise ValueError("Thyroid QA must use the frozen benchmark assignment")
    return profile


def _read_templates(path: Path, protocols: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for item in payload["templates"]:
        validate_s5_template_policy(item)
    templates = {
        str(item["template_id"]): item
        for item in payload["templates"]
        if item.get("enabled") and item.get("protocol") in protocols
    }
    active = set(payload["generation_scope"]["active_template_ids"])
    if set(templates) != active:
        missing = sorted(set(templates) - active)
        stale = sorted(active - set(templates))
        raise ValueError(f"Template generation_scope mismatch; missing={missing}, stale={stale}")
    return templates, payload


def _group_evidence(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[str(row["video_id"])][str(row["evidence_type"])].append(row)
    for by_type in grouped.values():
        for values in by_type.values():
            values.sort(key=lambda item: (item.get("frame_start") is None, item.get("frame_start") or 0))
    return grouped


def _one(by_type: dict[str, list[dict[str, Any]]], evidence_type: str) -> dict[str, Any] | None:
    values = by_type.get(evidence_type, [])
    return values[0] if values else None


def _at(by_type: dict[str, list[dict[str, Any]]], evidence_type: str, frame: int) -> dict[str, Any] | None:
    return next(
        (
            item
            for item in by_type.get(evidence_type, [])
            if item.get("frame_start") == frame and item.get("frame_end") == frame
        ),
        None,
    )


def assign_splits(
    videos: list[dict[str, Any]],
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    del videos, grouped, profile
    raise ValueError(
        "UTEval 1.5 forbids split reassignment; use the frozen benchmark assignment"
    )


def _question(template: dict[str, Any], language: str) -> str:
    question = template["question"]
    parts = []
    if isinstance(question.get("legend"), dict) and question["legend"].get(language):
        parts.append(str(question["legend"][language]))
    parts.append(str(question[language]))
    return " ".join(parts)


def _choices(template: dict[str, Any], language: str) -> dict[str, str]:
    return {str(item["id"]): str(item["text"][language]) for item in template["response"]["options"]}


def _query(protocol: str, frame: int, checkpoint: str | None = None) -> dict[str, Any]:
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


def _base_record(
    *,
    template: dict[str, Any],
    language: str,
    video_id: str,
    chain_id: str,
    step: int,
    query: dict[str, Any],
    evidence_ids: list[str],
    suffix: str,
) -> dict[str, Any]:
    row = {
        "qa_id": f"{video_id}__{template['template_id']}__{suffix}",
        "template_id": template["template_id"],
        "video_id": video_id,
        "protocol": template["protocol"],
        "skill": str(template.get("skill") or template.get("forecast_step")),
        "chain_id": chain_id,
        "step": step,
        "depends_on": [],
        "context_from": [],
        "cot": dict(template.get("cot") or {}),
        "query": query,
        "question": _question(template, language),
        "response_type": template["response"]["type"],
        "choices": _choices(template, language),
        "answer_rule": str(template["gold_policy"]["rule"]),
        "answer_evidence_ids": evidence_ids,
    }
    if is_free_text(template):
        row["_free_text_template"] = template
    return row


def _template_order(template: dict[str, Any]) -> tuple[int, int, str]:
    protocol = str(template["protocol"])
    skill = str(template.get("skill") or template.get("forecast_step"))
    return (
        STAGE_ORDERS[protocol].index(skill),
        int((template.get("cot") or {}).get("stage_item_order", 1)),
        str(template["template_id"]),
    )


def _five_region_answer(
    segmentation: dict[str, Any],
    video: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[str, str]:
    centroid = segmentation["annotation"].get("centroid_xy")
    if not isinstance(centroid, list) or len(centroid) != 2:
        raise ValueError("Five-region gold requires centroid_xy")
    x = float(centroid[0]) / float(video["width"])
    y = float(centroid[1]) / float(video["height"])
    x0, x1 = (float(value) for value in policy["center_x_normalized"])
    y0, y1 = (float(value) for value in policy["center_y_normalized"])
    if x0 <= x <= x1 and y0 <= y <= y1:
        return "E", "centroid_inside_center_box"
    return ("A" if x < 0.5 and y < 0.5 else "B" if y < 0.5 else "C" if x < 0.5 else "D"), "centroid_quadrant"


def _area_series(by_type: dict[str, list[dict[str, Any]]], num_frames: int) -> list[int]:
    rows = by_type.get("lesion_segmentation", [])
    by_frame = {
        int(row["frame_start"]): int(row["annotation"]["mask_area_pixels"])
        for row in rows
        if row.get("frame_start") == row.get("frame_end")
    }
    if set(by_frame) != set(range(num_frames)) or any(area <= 0 for area in by_frame.values()):
        raise ValueError("Automatic thyroid gold requires one nonempty mask per frame")
    return [by_frame[index] for index in range(num_frames)]


def derive_p4_max_area_target(areas: list[int]) -> int | None:
    """Return the earliest frame attaining the sequence-global mask-area maximum."""
    if not areas or max(areas) <= 0:
        return None
    maximum = max(areas)
    return next(index for index, area in enumerate(areas) if area == maximum)


def derive_p1_representative_interval_phase_action(
    areas: list[int],
) -> tuple[str, dict[str, Any]]:
    """Map the center of the 90%-of-maximum interval to a video third."""
    interval = derive_high_information_interval(enumerate(areas))
    if interval is None:
        raise ValueError("P1 representative-interval gold requires a positive mask area")
    midpoint = (interval.event_start_frame + interval.event_end_frame) // 2
    phase_index = min(2, 3 * midpoint // len(areas))
    return ("A", "B", "C")[phase_index], {
        "policy_id": "p1_representative_interval_phase_action_v1",
        **interval.as_dict(),
        "interval_midpoint_frame": midpoint,
        "phase_index": phase_index,
        "phase": ("early", "middle", "late")[phase_index],
    }


def derive_p1_coverage_gold(areas: list[int], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    maximum = max(areas)
    threshold = float(policy["p1_high_information_area_ratio"]) * maximum
    flags = [area >= threshold for area in areas]
    longest = 0
    current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    coverage = sum(flags) / len(flags)
    longest_ratio = longest / len(flags)
    if coverage >= float(policy["p1_high_coverage_min"]) and longest_ratio >= float(policy["p1_high_longest_run_min"]):
        answer = "A"
    elif coverage >= float(policy["p1_partial_coverage_min"]) and longest_ratio >= float(policy["p1_partial_longest_run_min"]):
        answer = "B"
    else:
        answer = "C"
    return answer, {
        "policy_id": "p1_high_information_coverage_v1",
        "maximum_area_pixels": maximum,
        "high_information_threshold_pixels": threshold,
        "high_information_frame_count": sum(flags),
        "coverage_ratio": round(coverage, 6),
        "longest_run_frames": longest,
        "longest_run_ratio": round(longest_ratio, 6),
    }


def derive_p2_readiness_gold(
    areas: list[int], frame: int, policy: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    prefix_peak = max(areas[: frame + 1])
    ratio = areas[frame] / prefix_peak
    if ratio >= float(policy["p2_ready_prefix_peak_ratio_min"]):
        answer = "A"
    elif ratio < float(policy["p2_low_prefix_peak_ratio_max_exclusive"]):
        answer = "B"
    else:
        answer = "C"
    peak_frame = max(range(frame + 1), key=lambda index: (areas[index], -index))
    return answer, {
        "policy_id": "p2_current_to_prefix_peak_v1",
        "current_area_pixels": areas[frame],
        "prefix_peak_area_pixels": prefix_peak,
        "prefix_peak_frame": peak_frame,
        "current_to_prefix_peak_ratio": round(ratio, 6),
    }


def derive_p2_interval_readiness_gold(
    interval: KeyframeInterval, frame: int
) -> tuple[str, dict[str, Any]]:
    state = interval.state(frame)
    answer = "A" if state == "active" else "B"
    return answer, interval.derivation(frame, policy_id="p2_current_keyframe_interval_v1")


def derive_p2_interval_comparison_gold(
    interval: KeyframeInterval, frame: int, prior_frame: int
) -> tuple[str, dict[str, Any]]:
    current_state = interval.state(frame)
    prior_state = interval.state(prior_frame)
    if current_state == "active" and prior_state != "active":
        answer = "A"
    elif current_state == prior_state:
        answer = "B"
    else:
        answer = "C"
    derivation = interval.derivation(frame, policy_id="p2_interval_state_comparison_v1")
    derivation.update({"prior_frame_index": int(prior_frame), "prior_interval_state": prior_state})
    return answer, derivation


def derive_p3_support_gold(
    areas: list[int], frame: int, policy: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    prefix_peak = max(areas[: frame + 1])
    threshold = float(policy["p3_stable_prefix_peak_ratio_min"]) * prefix_peak
    run = 0
    for index in range(frame, -1, -1):
        if areas[index] < threshold:
            break
        run += 1
    if run >= int(policy["p3_stable_run_min_frames"]):
        answer = "A"
    elif run == int(policy["p3_limited_run_frames"]):
        answer = "C"
    else:
        answer = "B"
    return answer, {
        "policy_id": "p3_causal_high_area_suffix_support_v1",
        "current_area_pixels": areas[frame],
        "prefix_peak_area_pixels": prefix_peak,
        "high_area_threshold_pixels": threshold,
        "consecutive_suffix_frames": run,
    }


def derive_p3_peak_refresh_gold(
    areas: list[int], frame: int, policy: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    if frame == 0:
        return "D", {
            "policy_id": "p3_current_to_previous_prefix_peak_v1",
            "comparison_status": "no_prior_frame",
        }
    previous_peak = max(areas[:frame])
    previous_peak_frame = max(range(frame), key=lambda index: (areas[index], -index))
    ratio = areas[frame] / previous_peak
    if ratio >= float(policy["p3_peak_refresh_large_ratio_min"]):
        answer = "A"
    elif ratio >= float(policy["p3_peak_refresh_small_ratio_min"]):
        answer = "B"
    else:
        answer = "C"
    return answer, {
        "policy_id": "p3_current_to_previous_prefix_peak_v1",
        "current_area_pixels": areas[frame],
        "previous_prefix_peak_area_pixels": previous_peak,
        "previous_prefix_peak_frame": previous_peak_frame,
        "current_to_previous_prefix_peak_ratio": round(ratio, 6),
    }


def _runtime_input(
    *,
    protocol: str,
    query: dict[str, Any],
    frame_map: dict[tuple[str, int], dict[str, Any]],
    video_id: str,
    designated: list[tuple[str, int]],
) -> dict[str, Any]:
    result = {
        "input_mode": (
            "full_video"
            if protocol == "P1"
            else "fixed_history_window"
            if protocol == "P4"
            else "causal_prefix"
        ),
        "frame_manifest": DEFAULT_FRAMES.as_posix(),
        "visible_frame_start": query["visible_frame_start"],
        "visible_frame_end": query["visible_frame_end"],
        "designated_frames": [
            {
                "role": role,
                "frame_index": frame,
                "path": str(frame_map[(video_id, frame)]["path"]),
            }
            for role, frame in designated
        ],
        "offline_selection_metadata_visible_to_model": False,
    }
    if protocol == "P4":
        result["sampled_frames"] = [
            {
                "frame_index": frame,
                "path": str(frame_map[(video_id, frame)]["path"]),
            }
            for frame in query["sampled_frame_indices"]
        ]
    return result


def _append_p4_records(
    *,
    repo_root: Path,
    asset_root: Path,
    language: str,
    video: dict[str, Any],
    frame_rows: list[dict[str, Any]],
    by_type: dict[str, list[dict[str, Any]]],
    frame_map: dict[tuple[str, int], dict[str, Any]],
    templates: list[dict[str, Any]],
    case: dict[str, Any],
    areas: list[int],
    keyframe_interval: KeyframeInterval | None,
    distractor_targets: dict[str, int],
    video_map: dict[str, dict[str, Any]],
    spec: P4TimingSpec,
    seed: int,
    audit_rows: list[dict[str, Any]],
    asset_rows: dict[str, dict[str, Any]],
    skipped: list[dict[str, Any]],
) -> None:
    video_id = str(video["video_id"])
    query_frame = int(case["query"])
    target_frame = int(case["target"]) if case["target"] is not None else None
    observed = _at(by_type, "lesion_segmentation", query_frame)
    if observed is None:
        raise ValueError(f"Missing P4 query-frame segmentation for {video_id}")
    future = (
        _at(by_type, "lesion_segmentation", target_frame)
        if target_frame is not None
        else None
    )
    query = fixed_history_query(
        video_id=video_id,
        query_frame=query_frame,
        indices=case["timeline_indices"],
        timestamps=case["timeline_timestamps"],
        spec=spec,
        seed=seed,
    )
    if not case["positive"] or target_frame is None or future is None:
        raise AssertionError("Thyroid P4 only permits complete positive chains")
    correct_path = _path(repo_root, str(frame_map[(video_id, target_frame)]["path"]))
    candidate_set_id = "fs_" + _stable_token(
        f"{video_id}|{query_frame}|{target_frame}|benchmark_clock", 24
    )
    selected_negative = select_same_video_non_history_candidate(
        correct_frame_path=correct_path,
        candidates=[
            (frame, _path(repo_root, str(frame_map[(video_id, frame)]["path"])))
            for frame, area in enumerate(areas)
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
        source_evidence_ids=[str(future["evidence_id"])],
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
        evidence_ids = [str(observed["evidence_id"])]
        row = _base_record(
            template=template,
            language=language,
            video_id=video_id,
            chain_id=chain_id,
            step=step,
            query=query,
            evidence_ids=evidence_ids,
            suffix=f"f{query_frame:06d}",
        )
        row.pop("answer_evidence_ids", None)
        row.pop("skill", None)
        row["forecast_step"] = forecast_step
        row["observed_evidence_ids"] = evidence_ids
        row["forecast_target_evidence_ids"] = (
            [str(future["evidence_id"])] if future is not None else []
        )
        row["runtime_input"] = _runtime_input(
            protocol="P4",
            query=query,
            frame_map=frame_map,
            video_id=video_id,
            designated=[],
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
            asset_rows[candidate_set_id] = p4_asset_row
        row["proposed_answer"] = answer
        row["proposed_answer_source"] = "deterministic_benchmark_clock_rule"
        row["gold_derivation"] = {
            "policy_id": "thyroid_p4_canonical_interval_onset_v1",
            "benchmark_fps": spec.sampling_fps,
            "query_frame": query_frame,
            "target_frame": target_frame,
            "target_area_pixels": areas[target_frame] if target_frame is not None else None,
            "w2_bin_index": int(case["bin"]) + 1 if case["bin"] is not None else None,
            **(
                keyframe_interval.derivation(
                    query_frame, policy_id="thyroid_p4_canonical_interval_onset_v1"
                )
                if keyframe_interval is not None
                else {}
            ),
        }
        row["per_item_review_required"] = False
        audit_rows.append(row)


def _build_p3_instance(
    *,
    video: dict[str, Any],
    language: str,
    policy: dict[str, Any],
    trigger_gold: dict[str, Any],
    supporting_evidence_ids: list[str],
    template_ids: list[str],
) -> dict[str, Any]:
    video_id = str(video["video_id"])
    source_event = trigger_gold["gold_event"]
    frame = int(source_event["confirmation_frame"])
    event_start = int(source_event.get("event_start_frame", frame))
    event_end = int(source_event.get("event_end_frame", frame))
    event_id = str(source_event["event_id"])
    causal = policy["evaluation_type"] == "causal_event_detection"
    result = {
        "schema_version": "p3_instance.v1",
        "p3_instance_id": str(trigger_gold["p3_instance_id"]),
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
            "gold_stream_label": "positive_event" if causal else "hindsight_reference",
        },
        "gold_event": {
            "status": "present",
            "event_id": event_id,
            "event_start_frame": event_start,
            "confirmation_frame": frame,
            "event_end_frame": event_end,
            "valid_detection_window": (
                {"start_frame": frame, "end_frame": event_end} if causal else None
            ),
            "supporting_evidence_ids": supporting_evidence_ids,
            "visibility": "evaluator_only",
            "gold_before_confirmation": "No",
            "gold_at_confirmation": "Yes",
        },
        "execution_tracks": {
            "model_triggered": {
                "chain_id": f"{video_id}__p3__model_triggered__chain01",
                "gate_execution": "framewise_from_frame_0",
                "query_frame_source": "first_model_positive_frame",
                "run_s_chain": True,
            },
        },
        "same_query_frame_within_track": True,
        "s_chain_template_ids": template_ids,
        "semantic_scope": trigger_gold.get("semantic_scope"),
    }
    if trigger_gold.get("gold_derivation") is not None:
        result["gold_derivation"] = dict(trigger_gold["gold_derivation"])
    return result


def _optimized_p3_trigger(video: dict[str, Any], by_type: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    video_id = str(video["video_id"])
    areas = _area_series(by_type, int(video["num_frames"]))
    interval = derive_high_information_interval(enumerate(areas))
    if interval is None:
        raise ValueError(f"Thyroid video has no positive mask area: {video_id}")
    onset = interval.event_start_frame
    event_id = f"{video_id}__p3__lesion_high_mask_area_onset__f{onset:06d}"
    return {
        "p3_instance_id": f"{video_id}__p3__high_mask_area_onset",
        "video_id": video_id,
        "trigger_policy_id": OPTIMIZED_P3_POLICY_ID,
        "gold_event": {
            "event_id": event_id,
            "event_start_frame": onset,
            "confirmation_frame": onset,
            "event_end_frame": interval.event_end_frame,
        },
        "gold_derivation": interval.as_dict(),
        "semantic_scope": "dataset_defined_roi_high_area_interval_not_clinical_standard_plane",
    }


def _materialize_records(
    queue: list[dict[str, Any]],
    answers: dict[str, str],
    *,
    status: str,
    language: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source in queue:
        answer = answers.get(str(source["qa_id"]))
        if answer is None:
            continue
        row = copy.deepcopy(source)
        row.pop("proposed_answer", None)
        row.pop("proposed_answer_source", None)
        free_text_template = row.pop("_free_text_template", None)
        if row.get("response_type") == "free_text":
            row.pop("choices", None)
            row.pop("answer", None)
            if not isinstance(free_text_template, dict):
                raise ValueError("Free-text audit row is missing its template metadata")
            row.update(free_text_fields(free_text_template, language, answer))
        else:
            row["answer"] = answer
        row["generation_status"] = status
        records.append(row)
    assign_stage_bundle_dependencies(records)
    records.sort(key=lambda row: (str(row["video_id"]), str(row["protocol"]), str(row["chain_id"]), int(row["step"])))
    return records


def _filter_asset_index(asset_index: list[dict[str, Any]], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    referenced = {
        Path(str(path)).parent.name
        for row in records
        for path in (row.get("choice_assets") or {}).values()
    }
    return [row for row in asset_index if row["overlay_set_id"] in referenced]


def build_thyroid_qa(
    repo_root: Path,
    *,
    language: str = "zh",
    profile_id: str = "thyroid_p1_p3_v1",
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
    videos = read_jsonl(repo_root / DEFAULT_VIDEOS)
    frames = read_jsonl(repo_root / DEFAULT_FRAMES)
    evidence_rows = read_jsonl(repo_root / DEFAULT_EVIDENCE)
    area_rows = read_jsonl(repo_root / DEFAULT_AREA_GOLD)
    trigger_rows = [] if p3_optimized else read_jsonl(repo_root / DEFAULT_P3_GOLD)
    keyframe_intervals = keyframe_intervals_from_instances(p3_plans)
    evidence = {str(row["evidence_id"]): row for row in evidence_rows}
    grouped = _group_evidence(evidence_rows)
    frame_map = {(str(row["video_id"]), int(row["frame_index"])): row for row in frames}
    frames_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame_row in frames:
        frames_by_video[str(frame_row["video_id"])].append(frame_row)
    area_gold = {
        (str(row["video_id"]), str(row["template_id"]), row.get("checkpoint")): row
        for row in area_rows
    }
    trigger_gold = {str(row["video_id"]): row for row in trigger_rows}

    split_options = (
        {"expected_digest": frozen_assignment_expected_digest}
        if frozen_assignment_expected_digest is not None
        else {}
    )
    split_rows = frozen_splits(repo_root, DATASET_ID, videos, **split_options)
    assigned = {str(row["video_id"]): str(row["split"]) for row in split_rows}
    selected_splits = splits or set(profile["output_splits"])
    selected_videos = [
        dict(video, split=assigned[str(video["video_id"])])
        for video in videos
        if assigned[str(video["video_id"])] in selected_splits
    ]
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

    policy_registry = OPTIMIZED_TRIGGER_REGISTRY if p3_optimized else DEFAULT_TRIGGER_REGISTRY
    registry = json.loads((repo_root / policy_registry).read_text(encoding="utf-8"))
    policy_id = OPTIMIZED_P3_POLICY_ID if p3_optimized else profile["p3_trigger_policy_id"]
    policy = next(
        item
        for item in registry["p3_dataset_policies"][DATASET_ID]
        if item["policy_id"] == policy_id
    )
    ordered_templates = sorted(templates.values(), key=lambda item: (item["protocol"], _template_order(item)))
    if template_filter is not None:
        ordered_templates = [item for item in ordered_templates if template_filter in str(item["template_id"])]

    p4_templates = [item for item in ordered_templates if item["protocol"] == "P4"]
    p4_areas_by_video: dict[str, list[int]] = {}
    p4_target_by_video: dict[str, int] = {}
    p4_selected_cases: dict[str, dict[str, Any]] = {}
    p4_target_mismatch_count = 0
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
            raise ValueError("Thyroid P4 requires p4_chain_policy=complete_positive_only")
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
            by_type = grouped[video_id]
            areas = _area_series(by_type, int(video["num_frames"]))
            interval = keyframe_intervals.get(video_id)
            if interval is None:
                continue
            target = interval.start_frame
            if target < 0 or target >= len(areas):
                continue
            p4_areas_by_video[video_id] = areas
            p4_target_by_video[video_id] = target
            by_bin, negative = enumerate_single_target_cases(
                video=video,
                frame_rows=frames_by_video.get(video_id, []),
                target_frame=target,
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
            "target_frame_count": len(p4_target_by_video),
            "target_reference_mismatch_count": p4_target_mismatch_count,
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

    audit_rows: list[dict[str, Any]] = []
    asset_rows: dict[str, dict[str, Any]] = {}
    p3_instances: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for video in selected_videos:
        video_id = str(video["video_id"])
        by_type = grouped[video_id]
        keyframe_interval = keyframe_intervals.get(video_id)
        metadata = _one(by_type, "acquisition_view_label")
        summary = _one(by_type, "lesion_roi_sequence_summary")
        reference = _one(by_type, "lesion_max_area_reference_frame")
        trigger = _optimized_p3_trigger(video, by_type) if p3_optimized else trigger_gold.get(video_id)
        if metadata is None or summary is None or reference is None or trigger is None:
            raise ValueError(f"Incomplete core evidence for {video_id}")
        if keyframe_interval is None:
            raise ValueError(f"Missing final P3 interval for {video_id}")
        c = int(keyframe_interval.start_frame)
        if not p3_optimized and c != int(reference["frame_start"]):
            raise ValueError(f"P3 trigger and max-area reference disagree for {video_id}")
        segmentation_c = _at(by_type, "lesion_segmentation", c)
        if segmentation_c is None:
            raise ValueError(f"Missing trigger-frame segmentation for {video_id}")
        areas = p4_areas_by_video.get(video_id) or _area_series(
            by_type, int(video["num_frames"])
        )
        automatic_policy = profile["automatic_gold_policy"]

        p3_template_ids = [str(item["template_id"]) for item in ordered_templates if item["protocol"] == "P3"]
        if p3_template_ids:
            p3_instances.append(
                _build_p3_instance(
                    video=video,
                    language=language,
                    policy=policy,
                    trigger_gold=trigger,
                    supporting_evidence_ids=(
                        [segmentation_c["evidence_id"]]
                        if p3_optimized
                        else [reference["evidence_id"], segmentation_c["evidence_id"]]
                    ),
                    template_ids=p3_template_ids,
                )
            )

        contexts: list[tuple[str, str, str | None, int, str]] = []
        if any(item["protocol"] == "P1" for item in ordered_templates):
            contexts.append(("P1", f"{video_id}__p1__chain01", None, int(video["num_frames"]) - 1, "end"))
        if any(item["protocol"] == "P2" for item in ordered_templates):
            for checkpoint, numerator, denominator in CHECKPOINTS:
                q = numerator * (int(video["num_frames"]) - 1) // denominator
                contexts.append(("P2", f"{video_id}__p2__{checkpoint}__chain01", checkpoint, q, checkpoint))
        if p3_template_ids:
            p3_query_frame = (
                int(p3_runtime_query_frames[video_id])
                if p3_runtime_query_frames is not None
                else c
            )
            if (video_id, p3_query_frame) not in frame_map:
                raise ValueError(
                    f"P3 runtime query frame is unavailable: {video_id}:{p3_query_frame}"
                )
            contexts.append(
                (
                    "P3",
                    f"{video_id}__p3__{p3_execution_track}__chain01",
                    None,
                    p3_query_frame,
                    f"{p3_execution_track}__f{p3_query_frame:06d}",
                )
            )

        for protocol, chain_id, checkpoint, query_frame, suffix in contexts:
            step = 0
            query = _query(protocol, query_frame, checkpoint)
            if protocol == "P3" and p3_execution_track == "model_triggered":
                query["frame_role"] = "first_model_positive_frame"
            for template in (item for item in ordered_templates if item["protocol"] == protocol):
                template_id = str(template["template_id"])
                proposal: str | None = None
                proposal_source = "deterministic_rule"
                gold_derivation: dict[str, Any] = {}
                evidence_ids: list[str] = []
                designated: list[tuple[str, int]] = []
                skip_reason: str | None = None
                target_frame: int | None = None

                view_annotation = metadata["annotation"]
                if template_id == "p1_s1_task_context":
                    proposal, proposal_source = "A", "dataset_scope_rule"
                    gold_derivation = {"policy_id": "thyroid_focal_roi_task_context_v1"}
                    evidence_ids = [metadata["evidence_id"], summary["evidence_id"]]
                elif template_id in {"p1_s1_view_context", "p2_s1_view_context", "p3_s1_view_context"}:
                    proposal = VIEW_ANSWERS.get((view_annotation.get("side"), view_annotation.get("plane")))
                    proposal_source = "acquisition_metadata_rule"
                    gold_derivation = {
                        "policy_id": "thyroid_side_plane_mapping_v1",
                        "side": view_annotation.get("side"),
                        "plane": view_annotation.get("plane"),
                    }
                    evidence_ids = [metadata["evidence_id"]]
                    if proposal is None:
                        skip_reason = "side_or_plane_missing_or_conflicted"
                elif template_id == "p1_s1_region":
                    proposal = REGION_ANSWERS.get(view_annotation.get("region"))
                    proposal_source = "acquisition_metadata_rule"
                    gold_derivation = {
                        "policy_id": "thyroid_region_mapping_v1",
                        "region": view_annotation.get("region"),
                    }
                    evidence_ids = [metadata["evidence_id"]]
                    if proposal is None:
                        skip_reason = "region_missing_or_conflicted"
                elif template_id == "p1_s2_roi_coverage":
                    proposal, gold_derivation = derive_p1_coverage_gold(areas, automatic_policy)
                    proposal_source = "mask_area_coverage_rule"
                    evidence_ids = [summary["evidence_id"], reference["evidence_id"]]
                elif template_id == "p1_s3_peak_area_phase":
                    phase_index = min(2, 3 * c // int(video["num_frames"]))
                    proposal = ("A", "B", "C")[phase_index]
                    proposal_source = "p3_valid_detection_window_onset_phase"
                    gold_derivation = keyframe_interval.derivation(
                        c, policy_id="p1_canonical_interval_onset_phase_v1"
                    )
                    gold_derivation.update({"phase_index": phase_index})
                    evidence_ids = [str(segmentation_c["evidence_id"])]
                elif template_id in {"p1_s4_mask_overlay", "p1_s4_lesion_quadrant"}:
                    target_frame = c
                    designated = [("offline_selected_target_frame", c)]
                    evidence_ids = [reference["evidence_id"], segmentation_c["evidence_id"]]
                    if template_id.endswith("lesion_quadrant"):
                        proposal, proposal_source = _five_region_answer(
                            segmentation_c, video, profile["quadrant_policy"]
                        )
                        gold_derivation = {
                            "policy_id": profile["quadrant_policy"]["policy_id"],
                            "centroid_xy": segmentation_c["annotation"]["centroid_xy"],
                            "boundary_behavior": profile["quadrant_policy"]["boundary_behavior"],
                        }
                elif template_id == "p2_s2_roi_readiness":
                    segmentation = _at(by_type, "lesion_segmentation", query_frame)
                    proposal, gold_derivation = derive_p2_readiness_gold(
                        areas, query_frame, automatic_policy
                    )
                    proposal_source = "mask_area_prefix_peak_rule"
                    evidence_ids = [segmentation["evidence_id"]] if segmentation else []
                    designated = [("current_checkpoint_frame", query_frame)]
                    if segmentation is None:
                        skip_reason = "checkpoint_segmentation_missing"
                elif template_id == "p2_s3_area_vs_prefix":
                    gold = area_gold.get((video_id, template_id, checkpoint)) or {}
                    prior = int(gold.get("prior_frame_index", query_frame // 2))
                    current_seg = _at(by_type, "lesion_segmentation", query_frame)
                    prior_seg = _at(by_type, "lesion_segmentation", prior)
                    proposal, gold_derivation = derive_p2_interval_comparison_gold(
                        keyframe_interval, query_frame, prior
                    )
                    proposal_source = "p3_valid_detection_window_state_comparison"
                    evidence_ids = [item["evidence_id"] for item in (current_seg, prior_seg) if item]
                    designated = [("designated_prior_frame", prior), ("current_checkpoint_frame", query_frame)]
                    if current_seg is None or prior_seg is None:
                        skip_reason = "checkpoint_segmentation_missing"
                elif template_id == "p2_s4_mask_overlay":
                    target_frame = query_frame
                    segmentation = _at(by_type, "lesion_segmentation", query_frame)
                    evidence_ids = [segmentation["evidence_id"]] if segmentation else []
                    designated = [("current_checkpoint_frame", query_frame)]
                    if segmentation is None:
                        skip_reason = "checkpoint_segmentation_missing"
                elif template_id == "p2_s5_roi_action":
                    segmentation = _at(by_type, "lesion_segmentation", query_frame)
                    interval_state = keyframe_interval.state(query_frame)
                    proposal = action_from_interval_state(interval_state)
                    proposal_source = "p3_valid_detection_window_action_rule"
                    gold_derivation = {
                        **keyframe_interval.derivation(query_frame, policy_id="p2_interval_action_v1"),
                    }
                    evidence_ids = [segmentation["evidence_id"]] if segmentation else []
                    designated = [("current_checkpoint_frame", query_frame)]
                    if segmentation is None:
                        skip_reason = "checkpoint_segmentation_missing"
                elif template_id == "p3_s2_roi_trigger_readiness":
                    segmentation_query = _at(by_type, "lesion_segmentation", query_frame)
                    proposal, gold_derivation = derive_p3_support_gold(areas, query_frame, automatic_policy)
                    proposal_source = "causal_high_area_suffix_rule"
                    evidence_ids = [segmentation_query["evidence_id"]] if segmentation_query else []
                    if not p3_optimized and segmentation_query:
                        evidence_ids.insert(0, reference["evidence_id"])
                    designated = [("current_trigger_frame", query_frame)]
                    if segmentation_query is None:
                        skip_reason = "runtime_trigger_segmentation_missing"
                elif template_id == "p3_s3_relative_area_change":
                    segmentation_query = _at(by_type, "lesion_segmentation", query_frame)
                    proposal, gold_derivation = derive_p3_peak_refresh_gold(areas, query_frame, automatic_policy)
                    proposal_source = "current_to_previous_prefix_peak_rule"
                    evidence_ids = [segmentation_query["evidence_id"]] if segmentation_query else []
                    if not p3_optimized:
                        evidence_ids.append(reference["evidence_id"])
                    if query_frame > 0:
                        previous_peak = _at(
                            by_type,
                            "lesion_segmentation",
                            int(gold_derivation["previous_prefix_peak_frame"]),
                        )
                        evidence_ids.append(previous_peak["evidence_id"])
                    designated = [("current_trigger_frame", query_frame)]
                    if segmentation_query is None:
                        skip_reason = "runtime_trigger_segmentation_missing"
                elif template_id == "p3_s4_mask_overlay":
                    segmentation_query = _at(by_type, "lesion_segmentation", query_frame)
                    target_frame = query_frame
                    evidence_ids = [segmentation_query["evidence_id"]] if segmentation_query else []
                    if not p3_optimized and segmentation_query:
                        evidence_ids.insert(0, reference["evidence_id"])
                    designated = [("current_trigger_frame", query_frame)]
                    if segmentation_query is None:
                        skip_reason = "runtime_trigger_segmentation_missing"
                elif template_id == "p3_s5_roi_action":
                    segmentation_query = _at(by_type, "lesion_segmentation", query_frame)
                    support, support_derivation = derive_p3_support_gold(areas, query_frame, automatic_policy)
                    proposal = action_from_evidence(affirmative_valid=support == "A")
                    proposal_source = "p3_support_to_action_rule"
                    gold_derivation = {
                        "policy_id": "p3_support_to_roi_action_v1",
                        "source_s2_answer": support,
                        "source_s2_derivation": support_derivation,
                    }
                    evidence_ids = [segmentation_query["evidence_id"]] if segmentation_query else []
                    if not p3_optimized and segmentation_query:
                        evidence_ids.insert(0, reference["evidence_id"])
                    designated = [("current_trigger_frame", query_frame)]
                    if segmentation_query is None:
                        skip_reason = "runtime_trigger_segmentation_missing"
                else:
                    raise ValueError(f"No thyroid QA generation rule for {template_id}")

                if skip_reason:
                    skipped.append(
                        {
                            "video_id": video_id,
                            "template_id": template_id,
                            "checkpoint": checkpoint,
                            "reason": skip_reason,
                        }
                    )
                    continue
                if not evidence_ids:
                    raise ValueError(f"No answer evidence for {video_id} / {template_id}")
                step += 1
                row = _base_record(
                    template=template,
                    language=language,
                    video_id=video_id,
                    chain_id=chain_id,
                    step=step,
                    query=query,
                    evidence_ids=evidence_ids,
                    suffix=suffix,
                )
                row["runtime_input"] = _runtime_input(
                    protocol=protocol,
                    query=query,
                    frame_map=frame_map,
                    video_id=video_id,
                    designated=designated,
                )

                if template_id == "p2_s2_roi_readiness":
                    row["reference_asset"] = str(
                        frame_map[(video_id, int(gold_derivation["prefix_peak_frame"]))]["path"]
                    )

                if template_id.endswith("mask_overlay"):
                    if target_frame is None:
                        raise ValueError(f"Overlay target frame missing for {row['qa_id']}")
                    frame_row = frame_map[(video_id, target_frame)]
                    segmentation = _at(by_type, "lesion_segmentation", target_frame)
                    if segmentation is None:
                        raise ValueError(f"Overlay segmentation missing for {row['qa_id']}")
                    overlay_id = "os_" + _stable_token(
                        f"{video_id}|{template_id}|{target_frame}|thyroid_overlay_v1", 24
                    )
                    output_dir = repo_root / asset_root / "overlays" / overlay_id
                    assets, proposal, variants, overlaps = generate_lesion_overlay_set(
                        repo_root=repo_root,
                        overlay_set_id=overlay_id,
                        frame_path=_path(repo_root, str(frame_row["path"])),
                        mask_path=_path(repo_root, str(segmentation["annotation"]["mask_path"])),
                        output_dir=output_dir,
                        seed_key=overlay_id,
                        threshold=int(profile["overlay_policy"]["mask_binarization_threshold"]),
                        maximum_wrong_iou=float(profile["overlay_policy"]["maximum_wrong_mask_iou"]),
                    )
                    proposal_source = "deterministic_overlay_geometry"
                    gold_derivation = {
                        "policy_id": "deterministic_overlay_geometry_v1",
                        "overlay_set_id": overlay_id,
                        "correct_choice": proposal,
                        "mask_iou_with_gold_by_choice": overlaps,
                    }
                    reference_asset = str(frame_row["path"])
                    row["choice_assets"] = assets
                    row["reference_asset"] = reference_asset
                    row["overlay_set_id"] = overlay_id
                    asset_rows[overlay_id] = asset_row(
                        overlay_set_id=overlay_id,
                        video_id=video_id,
                        frame=target_frame,
                        asset_type="thyroid_lesion_mask_overlay_with_reference_frame",
                        reference_asset=reference_asset,
                        source_evidence_ids=evidence_ids,
                        correct_choice=proposal,
                        variant_by_choice=variants,
                        iou_by_choice=overlaps,
                    )
                elif template_id == "p1_s4_lesion_quadrant":
                    row["reference_asset"] = str(frame_map[(video_id, c)]["path"])

                if protocol == "P3":
                    row["p3_instance_id"] = str(trigger["p3_instance_id"])
                    row["trigger_policy_id"] = str(trigger["trigger_policy_id"])
                    row["trigger_event_id"] = (
                        f"{row['p3_instance_id']}__model_trigger__f{query_frame:06d}"
                    )
                    row["runtime_gold_policy"] = {
                        "model_triggered": "first_model_positive_frame",
                        "future_frames_visible": False,
                    }
                    row["execution_track"] = p3_execution_track
                    if template_id == "p3_s4_mask_overlay":
                        row["runtime_gold_policy"]["asset_lookup"] = {
                            "strategy": "deterministic_on_demand_cache",
                            "generator": "usvqa.datasets.thyroid_cine_clip.overlays.generate_lesion_overlay_set",
                            "key": "video_id+query.frame+asset_type",
                            "ineligible_query_frame_behavior": "skip_s4_without_frame_substitution",
                        }

                if proposal not in row["choices"]:
                    raise ValueError(f"Automatic gold is missing or invalid for {row['qa_id']}")
                row["proposed_answer"] = proposal
                row["proposed_answer_source"] = proposal_source
                row["gold_derivation"] = gold_derivation
                row["per_item_review_required"] = False
                audit_rows.append(row)

        p4_case = p4_selected_cases.get(video_id)
        if p4_case is not None and p4_spec is not None:
            _append_p4_records(
                repo_root=repo_root,
                asset_root=asset_root,
                language=language,
                video=video,
                frame_rows=frames_by_video.get(video_id, []),
                by_type=by_type,
                frame_map=frame_map,
                templates=p4_templates,
                case=p4_case,
                areas=areas,
                keyframe_interval=keyframe_interval,
                distractor_targets=p4_target_by_video,
                video_map=video_map,
                spec=p4_spec,
                seed=int(profile["p4_selection_seed"]),
                audit_rows=audit_rows,
                asset_rows=asset_rows,
                skipped=skipped,
            )

    assign_stage_bundle_dependencies(audit_rows)
    audit_rows.sort(key=lambda row: (str(row["video_id"]), str(row["protocol"]), str(row["chain_id"]), int(row["step"])))
    answers = {
        str(row["qa_id"]): str(row["proposed_answer"])
        for row in audit_rows
        if row.get("proposed_answer") in row["choices"]
    }
    records = _materialize_records(
        audit_rows,
        answers,
        status="automatic_rule_gold",
        language=language,
    )
    asset_index = [asset_rows[key] for key in sorted(asset_rows)]
    final_asset_index = _filter_asset_index(asset_index, records)

    errors: list[dict[str, Any]] = []
    if len({row["qa_id"] for row in audit_rows}) != len(audit_rows):
        errors.append({"message": "rule audit contains duplicate qa_id values"})
    for row in audit_rows:
        proposal = row.get("proposed_answer")
        if proposal not in row["choices"]:
            errors.append({"qa_id": row["qa_id"], "message": "proposed_answer is not a choice key"})
    if len(records) != len(audit_rows):
        errors.append({"message": "not every audit row materialized into a QA record"})
    errors.extend(validate_qa_records(records, video_map, evidence, repo_root=repo_root))
    errors.extend(validate_p3_instances(p3_instances, video_map, evidence))
    errors.extend(validate_p3_qa_links(records, p3_instances))
    errors.extend(
        validate_asset_index(
            final_asset_index,
            records,
            repo_root=repo_root,
            expected_size=None,
        )
    )

    report = {
        "dataset": DATASET_ID,
        "profile_id": profile_id,
        "language": language,
        "generation_mode": "automatic_rule_gold",
        "splits": sorted(selected_splits),
        "video_count": len(selected_videos),
        "rule_audit_count": len(audit_rows),
        "qa_count": len(records),
        "qa_by_protocol": dict(sorted(Counter(row["protocol"] for row in records).items())),
        "qa_by_template": dict(sorted(Counter(row["template_id"] for row in records).items())),
        "answer_distribution_by_template": {
            template_id: dict(
                sorted(
                    Counter(
                        str(row.get("answer", "free_text"))
                        for row in records
                        if row["template_id"] == template_id
                    ).items()
                )
            )
            for template_id in sorted({str(row["template_id"]) for row in records})
        },
        "unresolved_answer_count": len(audit_rows) - len(records),
        "asset_set_count": len(asset_index),
        "p3_instance_count": len(p3_instances),
        "skipped_count": len(skipped),
        "skipped_by_reason": dict(sorted(Counter(row["reason"] for row in skipped).items())),
        "error_count": len(errors),
        "split_counts": dict(sorted(Counter(row["split"] for row in split_rows).items())),
        "deferred_protocols": profile["deferred_protocols"],
        "p4_audit": {
            **p4_audit,
            **complete_positive_chain_audit(records),
            "generated_p4_qa_count": sum(
                row["protocol"] == "P4" for row in records
            ),
        },
        "template_version": template_payload["version"],
    }
    return {
        "audit_rows": audit_rows,
        "records": records,
        "asset_index": asset_index,
        "final_asset_index": final_asset_index,
        "p3_instances": p3_instances,
        "p3_trigger_gold": [
            _optimized_p3_trigger(video, grouped[str(video["video_id"])])
            for video in selected_videos
        ] if p3_optimized else trigger_rows,
        "splits": split_rows,
        "report": report,
        "errors": errors,
        "skipped": skipped,
    }
