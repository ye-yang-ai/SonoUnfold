"""Evidence-driven 5S3W QA generation for IUGC2024 benchmark v1.4."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from usvqa.paths import repository_path
from usvqa.qa.action_policy import action_from_interval_state, validate_s5_template_policy
from usvqa.qa.frozen_splits import frozen_splits
from usvqa.qa.staging import require_staging_asset_root
from usvqa.qa.chains import assign_stage_bundle_dependencies
from usvqa.qa.jsonl import read_jsonl
from usvqa.qa.keyframe_interval import (
    KeyframeInterval,
    keyframe_intervals_from_instances,
)
from usvqa.qa.p4 import (
    P4TimingSpec,
    build_benchmark_timeline,
    complete_positive_chain_audit,
    complete_window,
    first_future_target,
    fixed_history_query,
    frames_in_window,
    select_balanced_positive_cases,
    select_same_video_non_history_candidate,
    source_time_audit,
    time_to_bin,
)
from usvqa.qa.responses import materialize_response
from usvqa.qa.validation import (
    validate_asset_index,
    validate_p3_instances,
    validate_p3_qa_links,
    validate_qa_records,
)

from .overlays import generate_future_candidate_set, generate_overlay_set


DATASET_ID = "maternal_fetal_iugc2024"
DEFAULT_VIDEOS = Path("data/manifests/frames_v1/maternal_fetal_iugc2024/videos.jsonl")
DEFAULT_FRAMES = Path("data/manifests/frames_v1/maternal_fetal_iugc2024/frame_index.jsonl")
DEFAULT_EVIDENCE = Path("data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/evidence.jsonl")
DEFAULT_TEMPLATES = Path("configs/datasets/maternal_fetal_iugc2024/qa_templates.json")
DEFAULT_PROFILES = Path("configs/datasets/maternal_fetal_iugc2024/qa_profiles.json")
DEFAULT_TRIGGER_REGISTRY = Path("configs/benchmark_v1.4/trigger_policies_v2.json")
DEFAULT_OUTPUT = Path("data/annotations/benchmark_v1.4/maternal_fetal_iugc2024/qa.zh.jsonl")
DEFAULT_ASSET_INDEX = Path("data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/p1_p2_p4_qa_asset_index.jsonl")
DEFAULT_P3_INSTANCES = Path("data/annotations/benchmark_v1.4/maternal_fetal_iugc2024/p3_instances.zh.jsonl")
DEFAULT_REPORT = Path("data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/runs/qa_generation_report.json")

_RUNTIME_TRIGGER_BY_POLICY_ID = {
    "p1.video_end": "video_end",
    "p2.checkpoints": "checkpoint",
    "p3.iugc.standard_plane_end": "plane_end",
    "p3.iugc.annotated_frame": "labeled_frame",
    "p3.iugc.standard_plane_onset": "standard_plane_onset",
    "p3.iugc.measurement_ready": "measurement_frame",
    "p4.future_forecast": "future_forecast",
}

_OVERLAY_TASK_VARIANTS = {"landmark_overlay", "mask_overlay", "measurement_overlay"}
_CANONICAL_INTERVAL_KINDS = {
    "standard_plane_exists",
    "plane_stage",
    "current_plane_status",
    "historical_plane_state",
    "plane_transition",
    "measurement_available",
    "historical_measurement_readiness",
    "action",
    "future_target_occurrence",
    "future_target_onset_bin",
    "future_target_view_selection",
}


def _slug(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(" ", "_")


def _stable_token(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _runtime_template(template: dict[str, Any]) -> dict[str, Any]:
    """Adapt the canonical registry record to the existing QA generation engine."""
    runtime = dict(template)
    runtime["kind"] = str(template.get("task_variant", ""))
    policy_id = str(template.get("trigger_policy_id", ""))
    if policy_id not in _RUNTIME_TRIGGER_BY_POLICY_ID:
        raise ValueError(f"Unsupported IUGC trigger policy: {policy_id}")
    runtime["trigger_policy"] = _RUNTIME_TRIGGER_BY_POLICY_ID[policy_id]

    question = template.get("question", {})
    for language in ("zh", "en"):
        if language in question:
            runtime[f"question_{language}"] = question[language]
        if isinstance(question.get("legend"), dict) and language in question["legend"]:
            runtime[f"legend_{language}"] = question["legend"][language]

    response = template.get("response", {})
    if response.get("options"):
        for language in ("zh", "en"):
            choices = {
                chr(ord("A") + index): option["text"][language]
                for index, option in enumerate(response.get("options", []))
                if language in option.get("text", {})
            }
            if choices:
                runtime[f"choices_{language}"] = choices
    if response.get("metric") and response.get("interval_width"):
        runtime["metric"] = response["metric"]
        runtime["interval_width"] = response["interval_width"]
        for language, unit in response.get("unit", {}).items():
            runtime[f"display_unit_{language}"] = unit
    return runtime


def _question_text(template: dict[str, Any], language: str) -> str:
    question = template[f"question_{language}"]
    legend = template.get(f"legend_{language}")
    if template.get("kind") in _OVERLAY_TASK_VARIANTS and not legend:
        raise ValueError(
            f"Overlay template {template.get('template_id', '<unknown>')} requires a {language} color legend"
        )
    return f"{legend} {question}" if legend else question


def _plane_transition_choices(
    template: dict[str, Any],
    language: str,
    query_frame: int,
    *,
    first_frame_standard: bool,
) -> dict[str, str]:
    choices = dict(template[f"choices_{language}"])
    if query_frame == 0 and first_frame_standard:
        choices["A"] = _localized_rule(
            language,
            "当前帧即为序列首帧",
            "The current frame is the first frame of the sequence",
        )
    return choices


def _read_templates(path: Path, checkpoint_ratios: list[float] | None = None) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    expanded: list[dict[str, Any]] = []
    for canonical_template in value["templates"]:
        validate_s5_template_policy(canonical_template)
        if not canonical_template.get("enabled", False):
            continue
        template = _runtime_template(canonical_template)
        if template["trigger_policy"] == "checkpoint":
            ratios = checkpoint_ratios or [0.25, 0.50, 0.75]
            for ratio in ratios:
                suffix = f"{round(float(ratio) * 100):g}"
                copy = dict(template)
                copy["template_id"] = f"{template['template_id']}__{suffix}"
                copy["checkpoint_ratio"] = ratio
                expanded.append(copy)
        else:
            expanded.append(template)
    return expanded


def _ratio_frame(video: dict[str, Any], ratio: float) -> int:
    return min(int(video["num_frames"]) - 1, max(0, math.floor((int(video["num_frames"]) - 1) * ratio)))


def _visible(item: dict[str, Any], frame: int) -> bool:
    if item.get("annotation", {}).get("temporal_resolution") == "video_uniform":
        return True
    end = item.get("frame_end")
    return end is None or int(end) <= frame


def _group(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["evidence_type"])].append(row)
    for values in grouped.values():
        values.sort(key=lambda item: (item.get("frame_start") is None, item.get("frame_start") or -1, item["evidence_id"]))
    return grouped


def _frame_index(rows: list[dict[str, Any]]) -> dict[tuple[str, int], str]:
    return {(str(row["video_id"]), int(row["frame_index"])): str(row["path"]) for row in rows}


def _runtime_input(
    *,
    protocol: str,
    query: dict[str, Any],
    frame_paths: dict[tuple[str, int], str],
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
                "path": frame_paths[(video_id, query_frame)],
            }
        ],
        "offline_selection_metadata_visible_to_model": False,
    }
    if protocol == "P4":
        result["sampled_frames"] = [
            {
                "frame_index": int(frame),
                "path": frame_paths[(video_id, int(frame))],
            }
            for frame in query["sampled_frame_indices"]
        ]
    return result


def _measurement_frame(grouped: dict[str, list[dict[str, Any]]], preferred: int | None = None) -> int | None:
    values = grouped.get("fetal_head_measurement", [])
    if not values:
        return None
    frames = sorted({int(item["frame_start"]) for item in values})
    if preferred is not None and preferred in frames:
        return preferred
    return frames[len(frames) // 2]


def _first_measurement_ready_frame(grouped: dict[str, list[dict[str, Any]]]) -> int | None:
    shared = _measurement_ready_frames(grouped)
    return shared[0] if shared else None


def _same_frame(grouped: dict[str, list[dict[str, Any]]], frame: int, kind: str) -> list[dict[str, Any]]:
    return [item for item in grouped.get(kind, []) if item.get("frame_start") == frame and item.get("frame_end") == frame]


def _measurement_ready_frames(grouped: dict[str, list[dict[str, Any]]]) -> list[int]:
    measurement_frames = {int(item["frame_start"]) for item in grouped.get("fetal_head_measurement", [])}
    segmentation_frames = {int(item["frame_start"]) for item in grouped.get("segmentation", [])}
    return sorted(measurement_frames & segmentation_frames)


def _standard_plane_frames(grouped: dict[str, list[dict[str, Any]]]) -> list[int]:
    return sorted(
        {
            int(item["frame_start"])
            for item in grouped.get("standard_plane_frame", [])
            if isinstance(item.get("frame_start"), int)
            and item.get("frame_start") == item.get("frame_end")
        }
    )


def _first_standard_plane_run(grouped: dict[str, list[dict[str, Any]]]) -> tuple[int, int] | None:
    frames = _standard_plane_frames(grouped)
    if not frames:
        return None
    frame_set = set(frames)
    start = frames[0]
    end = start
    while end + 1 in frame_set:
        end += 1
    return start, end


def _latest_measurement_ready_frame(
    grouped: dict[str, list[dict[str, Any]]],
    query_frame: int,
) -> int | None:
    visible = [frame for frame in _measurement_ready_frames(grouped) if frame <= query_frame]
    return visible[-1] if visible else None


def _plane_frame_status(
    grouped: dict[str, list[dict[str, Any]]],
    frame: int,
) -> tuple[str, list[dict[str, Any]]] | None:
    standard = _same_frame(grouped, frame, "standard_plane_frame")
    nonstandard = _same_frame(grouped, frame, "non_standard_plane_frame")
    if standard and nonstandard:
        raise ValueError(f"Frame {frame} has conflicting standard-plane labels")
    if standard:
        return "standard", standard
    if nonstandard:
        return "nonstandard", nonstandard
    return None


def _plane_frames_at_or_before(
    grouped: dict[str, list[dict[str, Any]]],
    query_frame: int,
    evidence_type: str,
) -> list[dict[str, Any]]:
    return [
        item
        for item in grouped.get(evidence_type, [])
        if isinstance(item.get("frame_start"), int) and int(item["frame_start"]) <= query_frame
    ]


def _causal_plane_evidence(
    grouped: dict[str, list[dict[str, Any]]],
    query_frame: int,
    keyframe_interval: KeyframeInterval,
) -> list[dict[str, Any]]:
    """Return only evidence visible at q while interval remains evaluator-only."""
    del keyframe_interval
    candidates = [
        *_plane_frames_at_or_before(grouped, query_frame, "standard_plane_frame"),
        *_plane_frames_at_or_before(grouped, query_frame, "non_standard_plane_frame"),
    ]
    if not candidates:
        return []
    latest = max(int(item["frame_start"]) for item in candidates)
    return [item for item in candidates if int(item["frame_start"]) == latest]


def _select_trigger(template: dict[str, Any], grouped: dict[str, list[dict[str, Any]]], video: dict[str, Any], representative_frame: int | None = None) -> tuple[int, list[dict[str, Any]]] | None:
    policy = template["trigger_policy"]
    if template["protocol"] == "P1" and policy == "measurement_frame":
        # P1 asks after the complete video; the answer may still cite a mid-video key frame.
        return int(video["num_frames"]) - 1, []
    if policy == "video_end":
        return int(video["num_frames"]) - 1, []
    if policy == "protocol_entry":
        return _ratio_frame(video, float(template.get("checkpoint_ratio", 0.25))), []
    if policy == "checkpoint":
        return _ratio_frame(video, float(template.get("checkpoint_ratio", 0.5))), []
    if policy == "standard_plane_onset":
        event = _first_standard_plane_run(grouped)
        if event is None:
            return None
        frame = event[0]
        return frame, _same_frame(grouped, frame, "standard_plane_frame")
    if policy == "measurement_frame":
        frame = (
            _first_measurement_ready_frame(grouped)
            if template.get("protocol") == "P3"
            else _measurement_frame(grouped, representative_frame)
        )
        if frame is None:
            return None
        items = _same_frame(grouped, frame, "fetal_head_measurement") + _same_frame(grouped, frame, "segmentation")
        return frame, items
    if policy == "labeled_frame":
        values = grouped.get("labeled_frame", [])
        if not values:
            return None
        frame = int(values[0]["frame_start"])
        return frame, [values[0]]
    if policy == "annotated_measurement_frame":
        frame = _measurement_frame(grouped, representative_frame)
        if frame is None:
            return None
        items = _same_frame(grouped, frame, "fetal_head_measurement") + _same_frame(grouped, frame, "segmentation")
        return (frame, items) if items else None
    if policy == "plane_start":
        values = grouped.get("standard_plane_interval", []) + grouped.get("non_standard_plane_interval", [])
        if not values:
            return None
        values.sort(key=lambda item: (int(item["frame_start"]), item["evidence_id"]))
        item = values[0]
        return int(item["frame_start"]), [item]
    if policy == "plane_end":
        values = grouped.get("standard_plane_interval", []) + grouped.get("non_standard_plane_interval", [])
        if not values:
            return None
        values.sort(key=lambda item: (int(item["frame_end"]), item["evidence_id"]))
        item = values[0]
        return int(item["frame_end"]), [item]
    return None


def _enumerate_forecast_cases(
    grouped: dict[str, list[dict[str, Any]]],
    video: dict[str, Any],
    frame_rows: list[dict[str, Any]],
    spec: P4TimingSpec,
    keyframe_interval: KeyframeInterval | None,
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Enumerate legal IUGC P4-short queries without selecting adjacent duplicates."""
    timeline = build_benchmark_timeline(video, frame_rows, spec.sampling_fps)
    if timeline is None:
        return {}, []
    indices, timestamps = timeline
    if keyframe_interval is None:
        return {}, []
    standard = sorted(
        grouped.get("standard_plane_interval", []),
        key=lambda item: (int(item["frame_start"]), str(item["evidence_id"])),
    )
    target = next(
        (
            item
            for item in standard
            if int(item["frame_start"]) <= keyframe_interval.start_frame <= int(item["frame_end"])
        ),
        None,
    )
    if target is None:
        return {}, []
    targets_by_frame = {keyframe_interval.start_frame: target}
    target_frames = [keyframe_interval.start_frame]
    positive: dict[int, list[dict[str, Any]]] = defaultdict(list)
    negative: list[dict[str, Any]] = []

    for query_frame in indices:
        if not complete_window(timestamps, query_frame, spec):
            continue
        query_time = timestamps[query_frame]
        history_positions = frames_in_window(
            timestamps,
            query_time - spec.history_seconds,
            query_time,
        )
        history_evidence: list[dict[str, Any]] = []
        history_valid = True
        for frame in history_positions:
            status = _plane_frame_status(grouped, frame)
            if status is None or status[0] != "nonstandard":
                history_valid = False
                break
            history_evidence.extend(status[1])
        if not history_valid:
            continue
        observed = _plane_frame_status(grouped, query_frame)
        if observed is None or observed[0] != "nonstandard":
            continue
        target_frame = first_future_target(
            timestamps,
            query_frame,
            target_frames,
            spec.horizon_seconds,
        )
        case: dict[str, Any] = {
            "query": query_frame,
            "observed": observed[1],
            "history_evidence_ids": sorted({str(item["evidence_id"]) for item in history_evidence}),
            "target": target_frame,
            "future": targets_by_frame.get(target_frame),
            "timeline_indices": indices,
            "timeline_timestamps": timestamps,
            "source_time_audit": source_time_audit(
                video,
                frame_rows,
                query_frame=query_frame,
                target_frame=target_frame,
            ),
        }
        if target_frame is None:
            case.update({"positive": False, "bin": None, "delta_seconds": None})
            negative.append(case)
            continue
        delta = timestamps[target_frame] - query_time
        bin_index = time_to_bin(delta, spec.bins_seconds)
        case.update({"positive": True, "bin": bin_index, "delta_seconds": delta})
        positive[bin_index].append(case)
    return dict(positive), negative


def _p4_onset_answer(
    template: dict[str, Any],
    seconds: float,
    language: str,
) -> tuple[str, str]:
    bins = template.get("gold_policy", {}).get("parameters", {}).get(
        "bins_seconds", [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
    )
    for key, bounds in zip(("A", "B", "C"), bins):
        lower, upper = float(bounds[0]), float(bounds[1])
        if lower < seconds <= upper + 1e-9:
            return key, _localized_rule(
                language,
                f"首个未来目标在 query 后 {seconds:.3f} 秒出现，映射到 ({lower:g}, {upper:g}] 秒区间。",
                f"The first future target appears {seconds:.3f} seconds after the query and maps to the ({lower:g}, {upper:g}] second interval.",
            )
    raise ValueError(f"Future target onset {seconds:.3f}s is outside configured P4 bins")


def _localized_rule(language: str, zh: str, en: str) -> str:
    if language == "zh":
        return zh
    if language == "en":
        return en
    raise ValueError(f"Unsupported language: {language}")


def _format_interval(lower: float, upper: float, metric: str, language: str, unit: str) -> str:
    suffix = unit if language == "zh" else (f" {unit}" if unit else "")
    label = "AOP" if metric == "aop" else "HSD"
    if language == "zh":
        return f"{lower:.0f}{suffix} ≤ {label} < {upper:.0f}{suffix}"
    return f"{lower:.0f}{suffix} <= {label} < {upper:.0f}{suffix}"


def _numeric_interval_choices(
    value: float,
    template: dict[str, Any],
    language: str,
    seed: int,
) -> tuple[dict[str, str], str, str]:
    metric = str(template["metric"])
    width = float(template.get("interval_width", 10))
    if width <= 0:
        raise ValueError(f"interval_width must be positive for {metric}")
    minimum = 0.0
    maximum = 180.0 if metric == "aop" else None
    raw = float(value)
    if raw < minimum or (maximum is not None and raw > maximum):
        raise ValueError(f"{metric} value is outside the supported range: {raw}")

    lower = math.floor((raw + width / 2) / width) * width - width / 2
    upper = lower + width
    if lower < minimum:
        lower, upper = minimum, minimum + width
    if maximum is not None and upper > maximum:
        lower, upper = maximum - width, maximum
    if not (lower <= raw < upper) and not (raw == maximum == upper):
        raise ValueError(f"Could not place {metric} value {raw} in an interval")

    distractor_bounds = [
        (lower - width, upper - width),
        (lower + width, upper + width),
        (lower - 2 * width, upper - 2 * width),
        (lower + 2 * width, upper + 2 * width),
    ]
    distractors: list[tuple[float, float]] = []
    for candidate_lower, candidate_upper in distractor_bounds:
        if candidate_lower < minimum:
            continue
        if maximum is not None and candidate_upper > maximum:
            continue
        distractors.append((candidate_lower, candidate_upper))
    if len(distractors) < 2:
        raise ValueError(f"Could not create distinct {metric} interval distractors for {raw}")

    unit = str(template.get(f"display_unit_{language}", ""))
    correct_text = _format_interval(lower, upper, metric, language, unit)
    values = [
        correct_text,
        _format_interval(*distractors[0], metric, language, unit),
        _format_interval(*distractors[1], metric, language, unit),
        "当前帧不足以支持测量" if language == "zh" else "Insufficient evidence for measurement",
    ]
    rng = random.Random(seed)
    rng.shuffle(values)
    keys = ["A", "B", "C", "D"]
    choices = dict(zip(keys, values))
    answer = next(key for key, text in choices.items() if text == correct_text)
    rule = (
        f"答案来自 measurement evidence 的 {metric} 原始值，按宽度 {width:g} 的半开区间映射。"
        if language == "zh"
        else f"The answer uses the {metric} value from measurement evidence and maps it to a {width:g}-wide half-open interval."
    )
    return choices, answer, rule


def _answer_for(
    template: dict[str, Any],
    grouped: dict[str, list[dict[str, Any]]],
    query_frame: int,
    video: dict[str, Any],
    language: str,
    seed: int,
    measurement_frame_override: int | None = None,
    forecast_target: dict[str, Any] | None = None,
    forecast_delta_seconds: float | None = None,
    keyframe_interval: KeyframeInterval | None = None,
) -> tuple[dict[str, str], str, list[dict[str, Any]], str] | None:
    kind = template["kind"]
    available = {key: values for key, values in grouped.items()}
    if kind == "future_target_occurrence":
        if forecast_target is None:
            return template[f"choices_{language}"], "B", [], _localized_rule(
                language,
                "预测窗内没有目标标准切面 onset。",
                "No target standard-plane onset occurs within the forecast window.",
            )
        return template[f"choices_{language}"], "A", [forecast_target], _localized_rule(
            language,
            "预测窗内存在目标标准切面 onset。",
            "A target standard-plane onset occurs within the forecast window.",
        )
    if kind == "future_target_onset_bin":
        if forecast_target is None or forecast_delta_seconds is None:
            return None
        answer, rule = _p4_onset_answer(template, forecast_delta_seconds, language)
        return template[f"choices_{language}"], answer, [forecast_target], rule
    if kind == "future_target_view_selection":
        if forecast_target is None:
            return None
        return template[f"choices_{language}"], "A", [forecast_target], _localized_rule(
            language,
            "正确候选图来自该序列预测窗内实际出现的首个目标标准切面。",
            "The correct candidate is the first target standard plane that actually appears within this sequence's forecast window.",
        )
    if kind == "context":
        values = available.get("video_level_classification", [])
        if not values:
            return None
        choices = template[f"choices_{language}"]
        return choices, "A" if values[0].get("label") == "positive" else "B", [values[0]], _localized_rule(
            language,
            "视频级分类 evidence 支持该检查语境。",
            "Video-level classification evidence supports this examination context.",
        )
    if kind == "standard_plane_exists":
        if keyframe_interval is not None:
            values = available.get("standard_plane_interval", [])
            return template[f"choices_{language}"], "A", values[:1], _localized_rule(
                language,
                "最终 P3 valid_detection_window 表明视频中存在标准平面区间。",
                "The final P3 valid_detection_window establishes that a standard-plane interval is present.",
            )
        values = available.get("standard_plane_interval", [])
        if not values:
            return None
        return template[f"choices_{language}"], "A", values[:1], _localized_rule(
            language,
            "视频中存在标准平面区间。",
            "A standard-plane interval is present in the video.",
        )
    if kind == "uniform_plane_status":
        standard = [v for v in available.get("standard_plane_interval", []) if v.get("annotation", {}).get("uniform")]
        nonstandard = [v for v in available.get("non_standard_plane_interval", []) if v.get("annotation", {}).get("uniform")]
        if standard:
            return template[f"choices_{language}"], "A", standard[:1], _localized_rule(
                language,
                "train 的统一视频标签表明整段视频为标准平面。",
                "The uniform training-video label indicates that the entire video shows a standard plane.",
            )
        if nonstandard:
            return template[f"choices_{language}"], "B", nonstandard[:1], _localized_rule(
                language,
                "train 的统一视频标签表明整段视频为非标准平面。",
                "The uniform training-video label indicates that the entire video shows a non-standard plane.",
            )
        return None
    if kind == "plane_stage":
        if keyframe_interval is not None:
            denominator = max(1, int(video["num_frames"]))
            phase = min(2, keyframe_interval.start_frame * 3 // denominator)
            values = available.get("standard_plane_interval", [])[:1]
            return template[f"choices_{language}"], ("A", "B", "C")[phase], values, _localized_rule(
                language,
                "标准平面所在阶段按最终 P3 valid_detection_window 的起始帧确定。",
                "The video-third stage is determined by the start frame of the final P3 valid_detection_window.",
            )
        values = available.get("standard_plane_interval", [])
        if not values:
            return None
        counts = [0, 0, 0]
        denominator = max(1, int(video["num_frames"]))
        for item in values:
            for frame in range(int(item["frame_start"]), int(item["frame_end"]) + 1):
                counts[min(2, frame * 3 // denominator)] += 1
        answer = ("A", "B", "C")[max(range(3), key=lambda index: counts[index])]
        return template[f"choices_{language}"], answer, values, _localized_rule(
            language,
            "按标准平面 evidence 覆盖帧数统计其主要所在的视频三分之一阶段。",
            "The answer is the video third containing the greatest number of frames covered by standard-plane evidence.",
        )
    if kind == "current_plane_status":
        if keyframe_interval is not None:
            state = keyframe_interval.state(query_frame)
            values = _causal_plane_evidence(available, query_frame, keyframe_interval)
            answer = "A" if state == "active" else "B"
            return template[f"choices_{language}"], answer, values, _localized_rule(
                language,
                f"当前帧相对最终 P3 valid_detection_window 的状态为 {state}。",
                f"The current frame is {state} relative to the final P3 valid_detection_window.",
            )
        status = _plane_frame_status(available, query_frame)
        if status is None:
            return None
        label, values = status
        answer = "A" if label == "standard" else "B"
        rule = _localized_rule(
            language,
            "当前最新帧的 SP_index 帧级标签为标准平面。" if label == "standard" else "当前最新帧的 NSP_index 帧级标签为非标准平面。",
            "The SP_index frame label marks the latest visible frame as a standard plane." if label == "standard" else "The NSP_index frame label marks the latest visible frame as a non-standard plane.",
        )
        return template[f"choices_{language}"], answer, values, rule
    if kind == "historical_plane_state":
        if keyframe_interval is not None:
            values = _causal_plane_evidence(available, query_frame, keyframe_interval)
            answer = "A" if query_frame >= keyframe_interval.start_frame else "B"
            return template[f"choices_{language}"], answer, values, _localized_rule(
                language,
                "截至 query，是否出现过标准平面由最终 P3 valid_detection_window 起始帧确定。",
                "Whether a standard plane has appeared by the query is determined by the start of the final P3 valid_detection_window.",
            )
        standard = _plane_frames_at_or_before(available, query_frame, "standard_plane_frame")
        if standard:
            return template[f"choices_{language}"], "A", standard[-1:], _localized_rule(
                language,
                "截至当前可见历史，至少已有一帧被 SP_index 标为标准平面。",
                "At least one frame in the visible history is labeled as a standard plane by SP_index.",
            )
        nonstandard = _plane_frames_at_or_before(available, query_frame, "non_standard_plane_frame")
        if nonstandard:
            return template[f"choices_{language}"], "B", nonstandard, _localized_rule(
                language,
                "截至当前可见历史没有 SP_index 帧，已观察帧均由 NSP_index 支持。",
                "The visible history contains no SP_index frame; the observed frames are supported only by NSP_index evidence.",
            )
        return None
    if kind == "plane_transition":
        if keyframe_interval is not None:
            state = keyframe_interval.state(query_frame)
            previous_state = keyframe_interval.state(query_frame - 1) if query_frame > 0 else "before"
            if state == "active" and previous_state != "active":
                answer = "A"
            elif state == "active":
                answer = "B"
            else:
                answer = "C"
            choices = _plane_transition_choices(
                template,
                language,
                query_frame,
                first_frame_standard=answer == "A",
            )
            values = _causal_plane_evidence(available, query_frame, keyframe_interval)
            if query_frame == 0:
                rule = _localized_rule(
                    language,
                    "当前标准平面触发帧为序列首帧。",
                    "The current standard-plane trigger is the first frame of the sequence.",
                )
            else:
                rule = _localized_rule(
                    language,
                    "当前帧与前一帧的标准平面状态按最终 P3 valid_detection_window 比较。",
                    "The current and previous standard-plane states are compared using the final P3 valid_detection_window.",
                )
            return choices, answer, values, rule
        current = _plane_frame_status(available, query_frame)
        if current is None:
            return None
        current_label, current_evidence = current
        if current_label == "nonstandard":
            return template[f"choices_{language}"], "C", current_evidence, _localized_rule(
                language,
                "当前最新帧由 NSP_index 标为非标准平面。",
                "NSP_index labels the latest visible frame as a non-standard plane.",
            )
        previous = _plane_frame_status(available, query_frame - 1) if query_frame > 0 else None
        if query_frame > 0 and previous is None:
            return None
        if previous is not None and previous[0] == "standard":
            return (
                template[f"choices_{language}"],
                "B",
                previous[1] + current_evidence,
                _localized_rule(
                    language,
                    "当前帧和前一帧都由 SP_index 标为标准平面，因此标准平面状态仍在持续。",
                    "SP_index labels both the current and previous frames as standard planes, so the standard-plane state is continuing.",
                ),
            )
        evidence = current_evidence if previous is None else previous[1] + current_evidence
        choices = _plane_transition_choices(
            template,
            language,
            query_frame,
            first_frame_standard=True,
        )
        if query_frame == 0:
            rule = _localized_rule(
                language,
                "当前标准平面帧即为序列首帧。",
                "The current standard-plane frame is the first frame of the sequence.",
            )
        else:
            rule = _localized_rule(
                language,
                "当前帧为标准平面，且前一帧不是标准平面，因此当前首次进入标准平面。",
                "The current frame is a standard plane and the previous frame is not, so this frame first enters the standard-plane state.",
            )
        return choices, "A", evidence, rule
    if kind == "measurement_available":
        if keyframe_interval is not None:
            values = _causal_plane_evidence(available, query_frame, keyframe_interval)
            return template[f"choices_{language}"], "A", values, _localized_rule(
                language,
                "最终 P3 valid_detection_window 提供可回选的合格标准切面。",
                "The final P3 valid_detection_window provides an eligible standard plane for retrospective measurement.",
            )
        standard = [
            item
            for item in available.get("standard_plane_interval", [])
            if _visible(item, query_frame)
        ]
        if standard:
            return template[f"choices_{language}"], "A", standard, _localized_rule(
                language,
                "完整视频中存在标准平面区间，因此有合格帧可供回选并完成 HSD/AOP 测量。",
                "The complete video contains a standard-plane interval, so an eligible frame can be selected retrospectively for HSD/AOP measurement.",
            )
        nonstandard = [
            item
            for item in available.get("non_standard_plane_interval", [])
            if _visible(item, query_frame)
        ]
        if nonstandard:
            return template[f"choices_{language}"], "B", nonstandard, _localized_rule(
                language,
                "完整视频中没有标准平面区间，只有非标准平面证据，因此不能进入 HSD/AOP 测量。",
                "The complete video has no standard-plane interval and contains only non-standard-plane evidence, so HSD/AOP measurement cannot proceed.",
            )
        return None
    if kind == "historical_measurement_readiness":
        if keyframe_interval is not None:
            values = _causal_plane_evidence(available, query_frame, keyframe_interval)
            answer = "A" if query_frame >= keyframe_interval.start_frame else "B"
            return template[f"choices_{language}"], answer, values, _localized_rule(
                language,
                "测量准备状态按截至 query 是否进入最终 P3 valid_detection_window 确定。",
                "Measurement readiness is determined by whether the query has entered the final P3 valid_detection_window.",
            )
        standard = _plane_frames_at_or_before(available, query_frame, "standard_plane_frame")
        if standard:
            return (
                template[f"choices_{language}"],
                "A",
                standard[-1:],
                _localized_rule(
                    language,
                    "截至当前可见视频片段至少出现过一帧标准平面，因此已有合格帧可供回选并进行 HSD/AOP 测量。",
                    "At least one standard-plane frame has appeared in the currently visible video segment, so an eligible frame can be selected retrospectively for HSD/AOP measurement.",
                ),
            )
        nonstandard = _plane_frames_at_or_before(available, query_frame, "non_standard_plane_frame")
        if nonstandard:
            return (
                template[f"choices_{language}"],
                "B",
                nonstandard,
                _localized_rule(
                    language,
                    "截至当前可见视频片段尚未出现标准平面，因此应继续扫查或调整探头。",
                    "No standard plane has appeared in the currently visible video segment, so scanning should continue or the probe should be adjusted.",
                ),
            )
        return None
    if kind == "action":
        if keyframe_interval is not None:
            state = keyframe_interval.state(query_frame)
            answer = action_from_interval_state(state)
            values = _causal_plane_evidence(available, query_frame, keyframe_interval)
            return template[f"choices_{language}"], answer, values, _localized_rule(
                language,
                f"测量动作按最终 P3 valid_detection_window 状态 {state} 确定。",
                f"The measurement action is determined by the final P3 valid_detection_window state: {state}.",
            )
        plane_status = _plane_frame_status(available, query_frame)
        standard = plane_status[1] if plane_status is not None and plane_status[0] == "standard" else []
        if template.get("protocol") == "P3" and standard:
            return (
                template[f"choices_{language}"],
                "B",
                standard,
                _localized_rule(
                    language,
                    "当前帧由 SP_index 标为标准平面，应保持或冻结当前切面并准备 HSD/AOP 测量。",
                    "SP_index labels the current frame as a standard plane, so the plane should be held or frozen in preparation for HSD/AOP measurement.",
                ),
            )
        seg = [v for v in available.get("segmentation", []) if _visible(v, query_frame)]
        measurement = [v for v in available.get("fetal_head_measurement", []) if _visible(v, query_frame)]
        if measurement_frame_override is not None:
            seg_at = _same_frame(available, measurement_frame_override, "segmentation")
            measurement_at = _same_frame(available, measurement_frame_override, "fetal_head_measurement")
            if seg_at and measurement_at:
                seg, measurement = seg_at, measurement_at
        if standard and seg and measurement:
            answer = "B"
            return template[f"choices_{language}"], answer, [standard[0], seg[0], measurement[0]], _localized_rule(
                language,
                "当前时刻已有标准平面、mask 和 measurement evidence，因此可进入测量动作。",
                "Standard-plane, mask, and measurement evidence are available at the current time, so measurement can begin.",
            )
        if plane_status is not None and plane_status[0] == "nonstandard":
            return template[f"choices_{language}"], "A", plane_status[1], _localized_rule(
                language,
                "当前帧为非标准平面，应继续扫查或调整探头。",
                "The current frame is a non-standard plane, so scanning should continue or the probe should be adjusted.",
            )
        return None
    if kind == "numeric_interval":
        preferred = measurement_frame_override
        values = [v for v in available.get("fetal_head_measurement", []) if _visible(v, query_frame)]
        if preferred is not None:
            preferred_values = _same_frame(available, preferred, "fetal_head_measurement")
            if preferred_values:
                values = preferred_values
        if not values:
            return None
        value = values[0].get("annotation", {}).get(template["metric"])
        if not isinstance(value, (int, float)):
            return None
        choices, answer, rule = _numeric_interval_choices(float(value), template, language, seed)
        return choices, answer, [values[0]], rule
    if kind in {"landmark_overlay", "mask_overlay", "measurement_overlay"}:
        frame = (
            _latest_measurement_ready_frame(available, query_frame)
            if kind == "measurement_overlay"
            else _measurement_frame(available, measurement_frame_override)
        )
        if frame is None:
            return None
        mask = _same_frame(available, frame, "segmentation")
        measurement = _same_frame(available, frame, "fetal_head_measurement")
        if not mask or (kind in {"landmark_overlay", "measurement_overlay"} and not measurement):
            return None
        if kind == "measurement_overlay":
            return (
                template[f"choices_{language}"],
                "A",
                mask[:1] + measurement[:1],
                _localized_rule(
                    language,
                    "正确 overlay 与截至 query 可见历史中最近的标注测量帧原图、mask 和 landmark 一致。",
                    "The correct overlay matches the original image, mask, and landmarks of the latest annotated measurement frame visible by the query.",
                ),
            )
        if kind == "landmark_overlay":
            return template[f"choices_{language}"], "A", mask[:1] + measurement[:1], _localized_rule(
                language,
                "正确 overlay 与所提供参考帧的 landmark evidence 一致。",
                "The correct overlay matches the landmark evidence in the provided reference frame.",
            )
        return template[f"choices_{language}"], "A", mask[:1], _localized_rule(
            language,
            "正确 overlay 与所提供参考帧的 mask evidence 一致。",
            "The correct overlay matches the mask evidence in the provided reference frame.",
        )
    return None


def derive_iugc_p3_state_gold(
    canonical_template: dict[str, Any],
    evidence_rows: list[dict[str, Any]],
    query_frame: int,
    *,
    language: str = "zh",
) -> dict[str, Any] | None:
    """Recompute frame-dependent P3 S2/S3 gold at c or a model trigger t_hat."""
    template = _runtime_template(canonical_template)
    if template.get("protocol") != "P3" or template.get("kind") not in {
        "current_plane_status",
        "plane_transition",
    }:
        raise ValueError("Runtime P3 state gold only supports current plane status and plane transition templates")
    answer_data = _answer_for(
        template,
        _group(evidence_rows),
        query_frame,
        {"num_frames": query_frame + 1},
        language,
        0,
    )
    if answer_data is None:
        return None
    choices, answer, answer_evidence, answer_rule = answer_data
    return {
        "choices": choices,
        "answer": answer,
        "answer_evidence_ids": [item["evidence_id"] for item in answer_evidence],
        "answer_rule": answer_rule,
    }


def _asset_for(
    template: dict[str, Any],
    *,
    repo_root: Path,
    video_id: str,
    frame: int,
    frame_paths: dict[tuple[str, int], str],
    evidence_rows: list[dict[str, Any]],
    assets_root: Path,
    allow_external_assets: bool = False,
) -> tuple[dict[str, str], dict[str, Any]] | None:
    asset_type = {
        "landmark_overlay": "landmark_overlay",
        "mask_overlay": "mask_overlay",
        "measurement_overlay": "measurement_overlay",
    }[template["kind"]]
    mask = next((row for row in evidence_rows if row["evidence_type"] == "segmentation" and row.get("frame_start") == frame), None)
    measurement = next((row for row in evidence_rows if row["evidence_type"] == "fetal_head_measurement" and row.get("frame_start") == frame), None)
    if mask is None or (asset_type in {"landmark_overlay", "measurement_overlay"} and measurement is None):
        return None
    frame_rel = frame_paths.get((video_id, frame))
    mask_rel = mask.get("annotation", {}).get("mask_path")
    if not frame_rel or not mask_rel:
        return None
    overlay_id = f"os_{_stable_token(f'{video_id}|{frame}|{asset_type}') }"
    output_dir = assets_root / overlay_id
    paths, correct_choice, variant_by_choice = generate_overlay_set(
        repo_root=repo_root,
        overlay_set_id=overlay_id,
        frame_path=repository_path(repo_root, frame_rel),
        mask_path=repository_path(repo_root, mask_rel),
        annotation=(measurement or {}).get("annotation"),
        asset_type=asset_type,
        output_dir=output_dir,
        seed_key=overlay_id,
        allow_external_output=allow_external_assets,
    )
    asset_row = {
        "overlay_set_id": overlay_id,
        "video_id": video_id,
        "frame": frame,
        "asset_type": asset_type,
        "reference_asset": frame_rel,
        "source_evidence_ids": [row["evidence_id"] for row in evidence_rows if row.get("frame_start") == frame and row["evidence_type"] in {"segmentation", "fetal_head_measurement"}],
        "generator_version": "iugc_overlay_v2_reference_frame",
        "correct_choice": correct_choice,
        "variant_by_choice": variant_by_choice,
        "validation_status": "pending",
    }
    return paths, asset_row


def _future_asset_for(
    *,
    repo_root: Path,
    video_id: str,
    target: dict[str, Any],
    frame_paths: dict[tuple[str, int], str],
    candidate_pool: list[tuple[str, int, str]],
    query_frame: int,
    history_frames: set[int],
    assets_root: Path,
) -> tuple[dict[str, str], dict[str, Any]] | None:
    target_frame = int(target["frame_start"])
    correct_rel = frame_paths.get((video_id, target_frame))
    if not correct_rel:
        return None
    candidate_set_id = f"fs_{_stable_token(f'{video_id}|{target_frame}|future_target') }"
    eligible = [item for item in candidate_pool if item[0] == video_id and (item[0], item[1]) in frame_paths]
    selected = select_same_video_non_history_candidate(
        correct_frame_path=repository_path(repo_root, correct_rel),
        candidates=[
            (frame, repository_path(repo_root, frame_paths[(video_id, frame)]))
            for _, frame, _ in eligible
        ],
        history_frames=history_frames,
        query_frame=query_frame,
        seed_key=candidate_set_id,
    )
    if selected is None:
        return None
    negative_frame, negative_path, source_policy = selected
    evidence_id = next(evidence for _, frame, evidence in eligible if frame == negative_frame)
    paths, correct_choice, variant_by_choice = generate_future_candidate_set(
        repo_root=repo_root,
        candidate_set_id=candidate_set_id,
        correct_frame_path=repository_path(repo_root, correct_rel),
        negative_frame_paths=[negative_path],
        output_dir=assets_root / candidate_set_id,
        seed_key=candidate_set_id,
    )
    asset_row = {
        "overlay_set_id": candidate_set_id,
        "video_id": video_id,
        "frame": target_frame,
        "asset_type": "future_target_frame_candidates",
        "source_evidence_ids": [target["evidence_id"], evidence_id],
        "negative_video_ids": [video_id],
        "negative_frame_indices": [negative_frame],
        "candidate_source_policy": source_policy,
        "generator_version": "iugc_future_candidates_v2_same_video_pair",
        "correct_choice": correct_choice,
        "variant_by_choice": variant_by_choice,
        "validation_status": "pending",
    }
    return paths, asset_row


def _load_profiles(path: Path) -> dict[str, dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return {str(item["profile_id"]): item for item in value.get("profiles", [])}


def _resolve_profile(repo_root: Path, profile_id: str | None, splits: set[str] | None, profile_path: Path | None) -> tuple[str, dict[str, Any]]:
    profiles = _load_profiles(repo_root / (profile_path or DEFAULT_PROFILES))
    if profile_id:
        if profile_id not in profiles:
            raise ValueError(f"Unknown IUGC QA profile: {profile_id}")
        return profile_id, profiles[profile_id]
    requested = splits or {"test"}
    if requested == {"test"}:
        source_splits = {"val", "test"}
    elif requested == {"train"}:
        source_splits = {"train"}
    else:
        raise ValueError("IUGC 1.5 builds require a single benchmark split: train or test")
    for key, profile in profiles.items():
        if set(profile.get("splits", [])) == source_splits:
            return key, profile
    raise ValueError(f"No IUGC QA profile matches splits={sorted(requested)}")


def _load_p3_policy(repo_root: Path, policy_id: str) -> dict[str, Any]:
    registry = json.loads((repo_root / DEFAULT_TRIGGER_REGISTRY).read_text(encoding="utf-8"))
    policies = registry.get("p3_dataset_policies", {}).get(DATASET_ID, [])
    matches = [policy for policy in policies if policy.get("policy_id") == policy_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one IUGC P3 policy for {policy_id!r}, found {len(matches)}")
    return matches[0]


def _build_p3_instance(
    *,
    video_id: str,
    num_frames: int,
    policy: dict[str, Any],
    trigger_frame: int,
    event_end_frame: int,
    trigger_evidence: list[dict[str, Any]],
    template_ids: list[str],
    language: str,
) -> dict[str, Any]:
    evidence_ids = sorted({str(item["evidence_id"]) for item in trigger_evidence})
    event_gate = policy["event_gate"]
    instance_id = f"{video_id}__p3__instance01"
    event_id = f"{video_id}__p3__{policy['event_code']}__f{trigger_frame}"
    return {
        "schema_version": "p3_instance.v1",
        "p3_instance_id": instance_id,
        "video_id": video_id,
        "protocol": "P3",
        "trigger_policy_id": policy["policy_id"],
        "trigger_policy_type": policy["type"],
        "evaluation_type": policy["evaluation_type"],
        "event_type": policy["event_code"],
        "event_gate": {
            "question": event_gate["question"][language],
            "negative_answer": event_gate["negative_answer"],
            "positive_answer": event_gate["positive_answer"],
        },
        "stream": {
            "start_frame": 0,
            "evaluator_end_frame": num_frames - 1,
            "frame_stride": int(policy["frame_stride"]),
            "input_policy": "incremental_prefix_only",
            "stop_conditions": list(policy["stop_conditions"]),
            "end_of_stream": False,
            "source_end_known": False,
            "gold_stream_label": "positive_event",
        },
        "gold_event": {
            "status": "present",
            "event_id": event_id,
            "event_start_frame": trigger_frame,
            "confirmation_frame": trigger_frame,
            "event_end_frame": event_end_frame,
            "valid_detection_window": {
                "start_frame": trigger_frame,
                "end_frame": event_end_frame,
            },
            "supporting_evidence_ids": evidence_ids,
            "visibility": "evaluator_only",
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
    }


def build_iugc_qa(
    repo_root: Path,
    *,
    language: str = "zh",
    splits: set[str] | None = None,
    template_filter: str | None = None,
    limit_videos: int | None = None,
    seed: int = 20260910,
    templates_path: Path | None = None,
    template_kinds: set[str] | None = None,
    profile_id: str | None = None,
    p3_plans: list[dict[str, Any]] | None = None,
    profile_path: Path | None = None,
    asset_root: Path | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    asset_root = require_staging_asset_root(repo_root, asset_root)
    if p3_plans is None:
        raise ValueError("Explicit current-build P3 plans are required")
    profile_id, profile = _resolve_profile(repo_root, profile_id, splits, profile_path)
    profile_splits = set(profile.get("splits", []))
    expected_split = "train" if profile_splits == {"train"} else "test" if profile_splits == {"val", "test"} else None
    if expected_split is None or (splits is not None and splits != {expected_split}):
        raise ValueError("IUGC profile must resolve to one frozen benchmark split")
    splits = {expected_split}
    source_videos = read_jsonl(repo_root / DEFAULT_VIDEOS)
    assigned = {row["video_id"]: row["split"] for row in frozen_splits(repo_root, DATASET_ID, source_videos)}
    videos = {}
    for row in source_videos:
        video_id = str(row["video_id"])
        source_split = row.get("split")
        expected = "train" if source_split == "train" else "test" if source_split in {"val", "test"} else None
        if expected is None or assigned[video_id] != expected:
            raise ValueError(f"IUGC source split differs from frozen assignment: {video_id}")
        videos[video_id] = dict(row, source_split=source_split, split=assigned[video_id])
    frame_rows = read_jsonl(repo_root / DEFAULT_FRAMES)
    frame_paths = _frame_index(frame_rows)
    frames_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame_row in frame_rows:
        frames_by_video[str(frame_row["video_id"])].append(frame_row)
    selected_videos = [video for video in videos.values() if video.get("split") in splits]
    selected_videos.sort(key=lambda row: str(row["video_id"]))
    if limit_videos is not None:
        selected_videos = selected_videos[:limit_videos]
    selected_video_ids = {str(video["video_id"]) for video in selected_videos}
    keyframe_intervals = keyframe_intervals_from_instances(p3_plans)
    evidence_rows = [row for row in read_jsonl(repo_root / DEFAULT_EVIDENCE) if str(row["video_id"]) in selected_video_ids]
    evidence = {str(row["evidence_id"]): row for row in evidence_rows}
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence_rows:
        by_video[str(row["video_id"])].append(row)
    future_candidate_pool = sorted(
        (str(row["video_id"]), frame, str(row["evidence_id"]))
        for row in evidence_rows
        if row.get("evidence_type") == "non_standard_plane_interval"
        for frame in range(int(row["frame_start"]), int(row["frame_end"]) + 1)
    )
    template_config_path = repo_root / (templates_path or DEFAULT_TEMPLATES)
    template_payload = json.loads(template_config_path.read_text(encoding="utf-8"))
    templates = _read_templates(template_config_path, profile.get("p2_checkpoint_ratios"))
    enabled_protocols = set(profile.get("enabled_protocols", []))
    enabled_template_ids = set(profile.get("enabled_template_ids", []))
    if enabled_protocols:
        templates = [template for template in templates if template.get("protocol") in enabled_protocols]
    if enabled_template_ids:
        templates = [
            template for template in templates
            if template["template_id"] in enabled_template_ids
            or template["template_id"].split("__", 1)[0] in enabled_template_ids
        ]
    if template_kinds:
        templates = [template for template in templates if template["kind"] in template_kinds]
    if template_filter:
        templates = [template for template in templates if template["template_id"] == template_filter]
    templates = [template for template in templates if template.get("protocol") != "P3"]
    p3_templates = [template for template in templates if template.get("protocol") == "P3"]
    p3_policy_ids = {str(template.get("trigger_policy_id")) for template in p3_templates}
    if len(p3_policy_ids) > 1:
        raise ValueError(f"One IUGC video cannot use multiple P3 trigger policies: {sorted(p3_policy_ids)}")
    p3_policy = _load_p3_policy(repo_root, next(iter(p3_policy_ids))) if p3_policy_ids else None
    p3_template_ids = [str(template["template_id"]) for template in p3_templates]
    p4_templates = [template for template in templates if template.get("protocol") == "P4"]
    p4_selected_cases: dict[str, dict[str, Any]] = {}
    p4_audit: dict[str, Any] = {
        "track": profile.get("p4_track"),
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
            raise ValueError("IUGC P4 requires p4_chain_policy=complete_positive_only")
        bins = tuple(
            (float(bounds[0]), float(bounds[1]))
            for bounds in profile["p4_bins_seconds"]
        )
        p4_spec = P4TimingSpec(
            history_seconds=float(profile["p4_history_seconds"]),
            sampling_fps=float(profile["p4_input_sampling_fps"]),
            horizon_seconds=float(profile["forecast_horizon_seconds"]),
            bins_seconds=bins,
            track=str(profile["p4_track"]),
        )
        positive_candidates: dict[str, dict[int, list[dict[str, Any]]]] = {}
        negative_candidates: dict[str, list[dict[str, Any]]] = {}
        for video in selected_videos:
            video_id = str(video["video_id"])
            by_bin, negative = _enumerate_forecast_cases(
                _group(by_video.get(video_id, [])),
                video,
                frames_by_video.get(video_id, []),
                p4_spec,
                keyframe_intervals.get(video_id),
            )
            if by_bin:
                positive_candidates[video_id] = by_bin
            if negative:
                negative_candidates[video_id] = negative
        p4_seed = int(profile.get("p4_selection_seed", seed))
        selected_positive = select_balanced_positive_cases(
            positive_candidates,
            bin_count=len(bins),
            seed=p4_seed,
        )
        for case in selected_positive.values():
            case["subset"] = "primary_positive"
        p4_selected_cases = selected_positive
        p4_audit = {
            "track": p4_spec.track,
            "time_basis": "benchmark_clock",
            "source_time_role": "audit_only",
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
    else:
        p4_spec = None
    records: list[dict[str, Any]] = []
    asset_rows: list[dict[str, Any]] = []
    p3_instances: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    asset_cache: dict[tuple[str, int, str], tuple[dict[str, str], dict[str, Any]]] = {}
    for video in selected_videos:
        video_id = str(video["video_id"])
        video_record_start = len(records)
        grouped = _group(by_video.get(video_id, []))
        keyframe_interval = keyframe_intervals.get(video_id)
        if p3_templates and keyframe_interval is None:
            raise ValueError(f"Missing final P3 valid_detection_window for IUGC video {video_id}")
        representative_frame = _measurement_frame(grouped) if profile.get("representative_frames_per_video") == 1 else None
        chain_steps: dict[str, int] = defaultdict(int)
        p3_trigger = None
        if p3_templates:
            interval_evidence = _same_frame(grouped, keyframe_interval.start_frame, "standard_plane_frame")
            if not interval_evidence:
                interval_evidence = [
                    item
                    for item in grouped.get("standard_plane_interval", [])
                    if int(item["frame_start"]) <= keyframe_interval.start_frame <= int(item["frame_end"])
                ]
            p3_trigger = (keyframe_interval.start_frame, interval_evidence)
        if p3_trigger is not None and p3_policy is not None:
            event_end_frame = keyframe_interval.end_frame
            p3_instances.append(
                _build_p3_instance(
                    video_id=video_id,
                    num_frames=int(video["num_frames"]),
                    policy=p3_policy,
                    trigger_frame=p3_trigger[0],
                    event_end_frame=event_end_frame,
                    trigger_evidence=p3_trigger[1],
                    template_ids=p3_template_ids,
                    language=language,
                )
            )
        p4_case = p4_selected_cases.get(video_id)
        p4_future_asset: tuple[dict[str, str], dict[str, Any]] | None = None
        if p4_case is not None:
            if (
                not p4_case["positive"]
                or p4_case["target"] is None
                or p4_case["future"] is None
                or p4_spec is None
            ):
                raise AssertionError("IUGC P4 only permits complete positive chains")
            p4_query_frame = int(p4_case["query"])
            p4_query = fixed_history_query(
                video_id=video_id,
                query_frame=p4_query_frame,
                indices=p4_case["timeline_indices"],
                timestamps=p4_case["timeline_timestamps"],
                spec=p4_spec,
                seed=int(profile.get("p4_selection_seed", seed)),
            )
            p4_future_asset = _future_asset_for(
                repo_root=repo_root,
                video_id=video_id,
                target=p4_case["future"],
                frame_paths=frame_paths,
                candidate_pool=future_candidate_pool,
                query_frame=p4_query_frame,
                history_frames=set(p4_query["sampled_frame_indices"]),
                assets_root=repo_root / asset_root / "P4_future_candidates",
            )
            if p4_future_asset is None:
                skipped.append(
                    {
                        "video_id": video_id,
                        "protocol": "P4",
                        "reason": "incomplete_chain_future_candidate_pool_too_small",
                    }
                )
        for template in templates:
            effective_template = dict(template)
            forecast_target: dict[str, Any] | None = None
            forecast_delta_seconds: float | None = None
            forecast_case: dict[str, Any] | None = None
            if template["protocol"] == "P4":
                forecast_case = p4_selected_cases.get(video_id)
                if forecast_case is None:
                    skipped.append({"video_id": video_id, "template_id": template["template_id"], "reason": "missing_forecast_anchor"})
                    continue
                if p4_future_asset is None:
                    continue
                query_frame = int(forecast_case["query"])
                trigger_evidence = list(forecast_case["observed"])
                forecast_target = forecast_case["future"]
                forecast_delta_seconds = forecast_case["delta_seconds"]
            elif template["protocol"] == "P3":
                if p3_trigger is None:
                    skipped.append({"video_id": video_id, "template_id": template["template_id"], "reason": "missing_trigger_evidence"})
                    continue
                query_frame, trigger_evidence = p3_trigger
            else:
                trigger = _select_trigger(effective_template, grouped, video, representative_frame)
                if trigger is None:
                    skipped.append({"video_id": video_id, "template_id": template["template_id"], "reason": "missing_trigger_evidence"})
                    continue
                query_frame, trigger_evidence = trigger
            answer_data = _answer_for(
                effective_template,
                grouped,
                query_frame,
                video,
                language,
                seed + len(records),
                query_frame if template["protocol"] == "P3" else representative_frame,
                forecast_target,
                forecast_delta_seconds,
                keyframe_interval,
            )
            if answer_data is None:
                skipped.append({"video_id": video_id, "template_id": template["template_id"], "reason": "insufficient_evidence"})
                continue
            choices, answer, answer_evidence, answer_rule = answer_data
            checkpoint_suffix = ""
            if template["protocol"] == "P2" and template.get("checkpoint_ratio") is not None:
                checkpoint_suffix = f"__cp{round(float(template['checkpoint_ratio']) * 100):g}"
            chain_id = f"{video_id}__{template['protocol'].lower()}{checkpoint_suffix}__chain01"
            chain_steps[chain_id] += 1
            step = chain_steps[chain_id]
            stage = str(template.get("skill") or template.get("forecast_step"))
            qa_id = f"{video_id}__{template['protocol'].lower()}_{stage.lower()}__{template['template_id'].split('_', 2)[-1]}__{query_frame}__{step:03d}"
            query: dict[str, Any] = {"frame": query_frame}
            if template["protocol"] == "P1":
                query.update(
                    {
                        "trigger": "video_end",
                        "mode": "offline_full_video",
                        "input_policy": "full_video",
                        "visible_frame_end": int(video["num_frames"]) - 1,
                        "end_of_stream": True,
                        "source_end_known": True,
                    }
                )
            elif template["protocol"] == "P2" and template["trigger_policy"] in {"checkpoint", "protocol_entry"}:
                query.update(
                    {
                        "checkpoint": f"{round(float(template['checkpoint_ratio']) * 100)}_percent",
                        "trigger": "checkpoint",
                        "mode": "causal_snapshot",
                        "input_policy": "prefix_only",
                        "visible_frame_end": query_frame,
                        "end_of_stream": False,
                        "source_end_known": False,
                        "checkpoint_visible_to_model": False,
                        "total_frames_visible_to_model": False,
                    }
                )
            elif template["protocol"] == "P3":
                query.update(
                    {
                        "trigger": "p3_event_gate",
                        "mode": "p3_s_chain_anchor",
                        "frame_role": "gold_confirmation_frame",
                        "input_policy": "prefix_only",
                        "visible_frame_end": query_frame,
                        "end_of_stream": False,
                        "source_end_known": False,
                    }
                )
            else:
                if forecast_case is None or p4_spec is None:
                    raise AssertionError("P4 query requires a selected case and timing spec")
                query = fixed_history_query(
                    video_id=video_id,
                    query_frame=query_frame,
                    indices=forecast_case["timeline_indices"],
                    timestamps=forecast_case["timeline_timestamps"],
                    spec=p4_spec,
                    seed=int(profile.get("p4_selection_seed", seed)),
                )
            row: dict[str, Any] = {
                "qa_id": qa_id,
                "template_id": template["template_id"],
                "video_id": video_id,
                "protocol": template["protocol"],
                "chain_id": chain_id,
                "step": step,
                "depends_on": [],
                "context_from": [],
                "cot": dict(template.get("cot") or {}),
                "query": query,
                "runtime_input": _runtime_input(
                    protocol=str(template["protocol"]),
                    query=query,
                    frame_paths=frame_paths,
                    video_id=video_id,
                ),
                "question": _question_text(template, language),
                "response_type": template["response"]["type"],
                "choices": choices,
                "answer_rule": answer_rule,
            }
            if keyframe_interval is not None and template["kind"] in _CANONICAL_INTERVAL_KINDS:
                row["gold_derivation"] = keyframe_interval.derivation(
                    query_frame,
                    policy_id=f"{template['protocol'].lower()}_canonical_p3_interval_v1",
                )
            materialize_response(
                row,
                template,
                language,
                answer,
                reference_answer=choices.get(answer),
            )
            if template["protocol"] == "P4":
                row["forecast_step"] = template["forecast_step"]
                row["observed_evidence_ids"] = [item["evidence_id"] for item in trigger_evidence]
                row["forecast_target_evidence_ids"] = [item["evidence_id"] for item in answer_evidence]
                row["p4_subset"] = str(forecast_case["subset"])
                row["p4_selection"] = {
                    "policy": "w2_stratified_seeded_random",
                    "seed": int(profile.get("p4_selection_seed", seed)),
                    "time_basis": "benchmark_clock",
                    "target_frame": forecast_case["target"],
                    "target_timestamp_sec": (
                        round(
                            forecast_case["timeline_timestamps"][int(forecast_case["target"])],
                            6,
                        )
                        if forecast_case["target"] is not None
                        else None
                    ),
                    "time_to_target_seconds": (
                        round(float(forecast_delta_seconds), 6)
                        if forecast_delta_seconds is not None
                        else None
                    ),
                    "w2_bin_index": (
                        int(forecast_case["bin"]) + 1
                        if forecast_case["bin"] is not None
                        else None
                    ),
                    "source_time_audit": forecast_case["source_time_audit"],
                }
            else:
                row["skill"] = template["skill"]
                row["answer_evidence_ids"] = [item["evidence_id"] for item in answer_evidence]
                if template["protocol"] == "P3":
                    row["p3_instance_id"] = f"{video_id}__p3__instance01"
                    row["trigger_policy_id"] = template["trigger_policy_id"]
                    row["trigger_event_id"] = f"{video_id}__p3__{p3_policy['event_code']}__f{query_frame}"
                    if template["kind"] in {"current_plane_status", "plane_transition"}:
                        row["runtime_gold_policy"] = {
                            "rule": template["gold_policy"]["rule"],
                            "recompute_at_query_frame": True,
                            "query_frame_source_by_track": {
                                "model_triggered": "first_model_positive_frame",
                            },
                        }
            if template["kind"] in {"landmark_overlay", "mask_overlay", "measurement_overlay"}:
                if template["kind"] == "measurement_overlay":
                    asset_frame = _latest_measurement_ready_frame(grouped, query_frame)
                elif template["protocol"] == "P1":
                    asset_frame = representative_frame if representative_frame is not None else _measurement_frame(grouped)
                else:
                    asset_frame = query_frame
                asset_frame = asset_frame if asset_frame is not None else query_frame
                asset_key = (video_id, asset_frame, template["kind"])
                asset = asset_cache.get(asset_key)
                if asset is None:
                    asset = _asset_for(template, repo_root=repo_root, video_id=video_id, frame=asset_frame, frame_paths=frame_paths, evidence_rows=by_video[video_id], assets_root=repo_root / asset_root / "overlays")
                if asset is None:
                    skipped.append({"video_id": video_id, "template_id": template["template_id"], "reason": "overlay_source_missing"})
                    chain_steps[chain_id] -= 1
                    continue
                row["choice_assets"], asset_row = asset
                row["reference_asset"] = asset_row["reference_asset"]
                row["answer"] = asset_row["correct_choice"]
                if asset_key not in asset_cache:
                    asset_cache[asset_key] = asset
                    asset_rows.append(asset_row)
            if template["kind"] == "future_target_view_selection":
                if forecast_target is None:
                    raise AssertionError("W3 cannot be generated without a future target")
                asset_key = (video_id, int(forecast_target["frame_start"]), template["kind"])
                asset = asset_cache.get(asset_key)
                if asset is None:
                    asset = p4_future_asset
                if asset is None:
                    raise AssertionError("IUGC P4 preflight asset is missing")
                row["choice_assets"], asset_row = asset
                row["answer"] = asset_row["correct_choice"]
                if asset_key not in asset_cache:
                    asset_cache[asset_key] = asset
                    asset_rows.append(asset_row)
            records.append(row)
        assign_stage_bundle_dependencies(records[video_record_start:])
    qa_errors = validate_qa_records(records, {key: value for key, value in videos.items() if value.get("split") in splits}, evidence, repo_root=repo_root)
    p3_instance_errors = validate_p3_instances(
        p3_instances,
        {key: value for key, value in videos.items() if value.get("split") in splits},
        evidence,
    )
    p3_link_errors = validate_p3_qa_links(records, p3_instances)
    asset_errors = validate_asset_index(asset_rows, records, repo_root=repo_root)
    errors = [*qa_errors, *p3_instance_errors, *p3_link_errors, *asset_errors]
    asset_status = "passed" if not asset_errors else "failed"
    for asset_row in asset_rows:
        asset_row["validation_status"] = asset_status
    skip_counts = Counter(item["reason"] for item in skipped)
    qa_counts = Counter(f"{item['protocol']}/{item.get('skill') or item.get('forecast_step')}" for item in records)
    return {
        "records": records,
        "asset_index": asset_rows,
        "p3_instances": p3_instances,
        "errors": errors,
        "skipped": skipped,
        "report": {
            "dataset": DATASET_ID,
            "profile_id": profile_id,
            "language": language,
            "splits": sorted(splits),
            "template_version": str(template_payload["version"]),
            "asset_generator_version": "iugc_assets_v3_reference_frame",
            "random_seed": seed,
            "video_count": len(selected_videos),
            "qa_count": len(records),
            "asset_set_count": len(asset_rows),
            "p3_instance_count": len(p3_instances),
            "error_count": len(errors),
            "qa_validation_error_count": len(qa_errors),
            "p3_instance_validation_error_count": len(p3_instance_errors),
            "p3_link_validation_error_count": len(p3_link_errors),
            "asset_validation_error_count": len(asset_errors),
            "skipped_count": len(skipped),
            "skipped_by_reason": dict(sorted(skip_counts.items())),
            "qa_by_protocol_stage": dict(sorted(qa_counts.items())),
            "p4_audit": {**p4_audit, **complete_positive_chain_audit(records)},
            "status": "complete" if not errors else "failed",
        },
    }
