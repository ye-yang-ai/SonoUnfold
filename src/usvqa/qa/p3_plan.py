"""Validation of UTEval 1.5 P3 plans, before any model or media execution."""
from __future__ import annotations

from typing import Any, Iterable

AREA_POLICIES = {
    "p3.busv.single_high_bbox_area_onset",
    "p3.thyroid.high_mask_area_onset",
    "p3.brachial.no_needle_high_mask_area_onset",
}
POLICY_DATASET = {
    "p3.iugc.standard_plane_onset": "maternal_fetal_iugc2024",
    "p3.busv.single_high_bbox_area_onset": "busv_breastvid",
    "p3.busv.multi_first_confirmed_window": "busv_breastvid",
    "p3.thyroid.high_mask_area_onset": "thyroid_cine_clip",
    "p3.brachial.no_needle_high_mask_area_onset": "brachial_plexus_us",
}


def audit_p3_plans(plans: Iterable[dict[str, Any]], videos: dict[str, dict[str, Any]]) -> list[str]:
    """Report structural and policy errors; never materialize data or assets."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_videos: set[str] = set()
    for plan in plans:
        instance = plan.get("p3_instance_id")
        video_id = plan.get("video_id")
        label = str(instance or "<missing>")
        if not isinstance(instance, str) or not instance or instance in seen_ids:
            errors.append(f"{label}: missing or duplicate instance ID")
        else:
            seen_ids.add(instance)
        if not isinstance(video_id, str) or not video_id or video_id in seen_videos:
            errors.append(f"{label}: missing or duplicate video ID")
        else:
            seen_videos.add(video_id)
        video = videos.get(str(video_id))
        if not isinstance(video, dict):
            errors.append(f"{label}: unknown video")
            continue
        policy = plan.get("trigger_policy_id")
        if POLICY_DATASET.get(policy) != video.get("dataset_id", video.get("dataset")):
            errors.append(f"{label}: policy and dataset mismatch")
        if video.get("split") not in {"train", "test"}:
            errors.append(f"{label}: invalid split")
        if policy == "p3.brachial.no_needle_high_mask_area_onset":
            needle_count = video.get("needle_mask_count")
            if not isinstance(needle_count, int) or isinstance(needle_count, bool) or needle_count != 0:
                errors.append(f"{label}: no-needle eligibility is missing or false")
        stream = plan.get("stream") or {}
        n = video.get("num_frames")
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0 or stream.get("start_frame") != 0 or stream.get("frame_stride") != 1 or stream.get("evaluator_end_frame") != n - 1:
            errors.append(f"{label}: invalid complete frame stream")
        tracks = plan.get("execution_tracks")
        if not isinstance(tracks, dict) or set(tracks) != {"model_triggered"}:
            errors.append(f"{label}: core plan must contain only model-triggered track")
        gate = plan.get("event_gate") or {}
        if not isinstance(gate.get("question"), str) or not gate["question"].strip() or gate.get("negative_answer") != "No" or gate.get("positive_answer") != "Yes":
            errors.append(f"{label}: invalid S0 gate")
        template_ids = plan.get("s_chain_template_ids")
        if (not isinstance(template_ids, list) or not template_ids
                or any(not isinstance(value, str) or not value for value in template_ids)
                or len(template_ids) != len(set(template_ids))):
            errors.append(f"{label}: missing or duplicate registered S-chain templates")
        event = plan.get("gold_event") or {}
        a, c, b = (event.get(key) for key in ("event_start_frame", "confirmation_frame", "event_end_frame"))
        ints = all(isinstance(value, int) and not isinstance(value, bool) for value in (a, c, b))
        if (event.get("status") != "present" or not ints or not isinstance(n, int)
                or isinstance(n, bool) or not (0 <= a <= c <= b < n)):
            errors.append(f"{label}: invalid positive event interval")
            continue
        if event.get("valid_detection_window") != {"start_frame": c, "end_frame": b}:
            errors.append(f"{label}: detection window differs from confirmation interval")
        if not event.get("supporting_evidence_ids"):
            errors.append(f"{label}: missing event evidence")
        if policy in AREA_POLICIES:
            derivation = plan.get("gold_derivation") or {}
            anchor = derivation.get("anchor_frame")
            maximum = derivation.get("maximum_area")
            if (a != c or not isinstance(anchor, int) or isinstance(anchor, bool) or not (a <= anchor <= b)
                    or not isinstance(maximum, int) or isinstance(maximum, bool) or maximum <= 0
                    or derivation.get("threshold_numerator") != 9 or derivation.get("threshold_denominator") != 10):
                errors.append(f"{label}: invalid high-information area derivation")
        if policy == "p3.iugc.standard_plane_onset" and a != c:
            errors.append(f"{label}: IUGC confirmation must equal onset")
        if policy == "p3.busv.multi_first_confirmed_window" and c != a + 2:
            errors.append(f"{label}: multi-target confirmation must be third frame")
    return errors


def derive_p3_plan(*, video: dict[str, Any], policy_id: str, event_type: str, gate_question: str,
                   template_ids: list[str], frame_evidence: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Derive one core P3 instance from canonical per-frame evidence, without writing assets.

    SP rows must explicitly identify the official SP_index. Area rows provide
    ``area`` and evidence IDs; Brachial additionally requires consistent-positive
    and QA-eligible flags. Multi-target rows provide ``roi_count``. Missing and
    ineligible frames interrupt a contiguous interval.
    """
    from usvqa.qa.p3 import derive_high_information_interval

    video_id = video.get("video_id")
    n = video.get("num_frames")
    dataset = video.get("dataset_id", video.get("dataset"))
    if (not isinstance(video_id, str) or not video_id or not isinstance(n, int) or isinstance(n, bool) or n <= 0
            or video.get("split") not in {"train", "test"} or POLICY_DATASET.get(policy_id) != dataset):
        raise ValueError("Invalid P3 video identity or policy")
    if policy_id == "p3.brachial.no_needle_high_mask_area_onset":
        needle_count = video.get("needle_mask_count")
        if not isinstance(needle_count, int) or isinstance(needle_count, bool) or needle_count < 0:
            raise ValueError("Brachial no-needle eligibility must be explicit")
        if needle_count > 0:
            return None
    if not isinstance(event_type, str) or not event_type or not isinstance(gate_question, str) or not gate_question.strip() or not template_ids:
        raise ValueError("P3 plan requires a gate and registered S-chain templates")
    frames: dict[int, dict[str, Any]] = {}
    for row in frame_evidence:
        frame = row.get("frame_index")
        if not isinstance(frame, int) or isinstance(frame, bool) or not 0 <= frame < n or frame in frames:
            raise ValueError("P3 evidence has an invalid or duplicate frame")
        ids = row.get("evidence_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(value, str) or not value for value in ids):
            raise ValueError("P3 evidence frame requires evidence IDs")
        frames[frame] = row
    derivation: dict[str, Any] = {}
    if policy_id == "p3.iugc.standard_plane_onset":
        marked = sorted(frame for frame, row in frames.items() if row.get("source") == "SP_index" and row.get("is_standard") is True)
        marked_set = set(marked)
        if not marked:
            return None
        a = marked[0]; b = a
        while b + 1 in marked_set:
            b += 1
        c = a
        derivation = {"policy_id": policy_id, "source": "SP_index"}
    elif policy_id in AREA_POLICIES:
        samples = []
        for frame, row in frames.items():
            allowed = row.get("eligible") is True
            if policy_id == "p3.brachial.no_needle_high_mask_area_onset":
                allowed = allowed and row.get("annotation_consistency") == "consistent_positive" and row.get("qa_eligible") is True
            area = row.get("area") if allowed else None
            if area is not None and (not isinstance(area, int) or isinstance(area, bool) or area < 0):
                raise ValueError("P3 area must be a non-negative integer or missing")
            samples.append((frame, area))
        interval = derive_high_information_interval(samples)
        if interval is None:
            return None
        a, b, c = interval.event_start_frame, interval.event_end_frame, interval.event_start_frame
        derivation = {"policy_id": policy_id, **interval.as_dict()}
    elif policy_id == "p3.busv.multi_first_confirmed_window":
        def multi(frame: int) -> bool:
            count = frames.get(frame, {}).get("roi_count")
            return isinstance(count, int) and not isinstance(count, bool) and count >= 2
        first = next((frame for frame in sorted(frames) if multi(frame) and multi(frame + 1) and multi(frame + 2)), None)
        if first is None:
            return None
        a = first; c = a + 2; b = c
        while multi(b + 1):
            b += 1
        derivation = {"policy_id": policy_id, "confirmation_frames": 3}
    else:
        raise ValueError("Unsupported P3 policy")
    support = list(dict.fromkeys(eid for frame in range(a, b + 1) for eid in frames[frame]["evidence_ids"]))
    instance_id = f"{video_id}__p3__instance01"
    result = {"schema_version": "p3_instance.v1", "p3_instance_id": instance_id, "video_id": video_id,
              "protocol": "P3", "trigger_policy_id": policy_id, "trigger_policy_type": "streaming_event",
              "evaluation_type": "causal_event_detection", "event_type": event_type,
              "event_gate": {"question": gate_question, "negative_answer": "No", "positive_answer": "Yes"},
              "stream": {"start_frame": 0, "frame_stride": 1, "evaluator_end_frame": n - 1,
                         "input_policy": "incremental_prefix_only", "stop_conditions": ["first_positive", "video_end"],
                         "gold_stream_label": "positive_event", "end_of_stream": False, "source_end_known": False},
              "gold_event": {"status": "present", "event_id": f"{instance_id}__event", "event_start_frame": a,
                             "confirmation_frame": c, "event_end_frame": b,
                             "valid_detection_window": {"start_frame": c, "end_frame": b},
                             "supporting_evidence_ids": support, "visibility": "evaluator_only"},
              "gold_derivation": derivation, "execution_tracks": {"model_triggered": {
                  "chain_id": f"{video_id}__p3__model_triggered__chain01", "gate_execution": "framewise_from_frame_0",
                  "query_frame_source": "first_model_positive_frame", "run_s_chain": True}},
              "same_query_frame_within_track": True, "s_chain_template_ids": list(template_ids)}
    errors = audit_p3_plans([result], {video_id: video})
    if errors:
        raise ValueError("Invalid derived P3 plan: " + "; ".join(errors))
    return result




def frame_evidence_from_records(*, video_id: str, policy_id: str,
                                evidence_records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert source evidence to P3 samples without reading or writing media."""
    if policy_id not in POLICY_DATASET:
        raise ValueError("Unsupported P3 policy")
    selected = [row for row in evidence_records if row.get("video_id") == video_id]
    frames: dict[int, dict[str, Any]] = {}
    if policy_id == "p3.iugc.standard_plane_onset":
        source_frame_indices: list[int] | None = None
        interval_frames: set[int] = set()
        for row in selected:
            if row.get("evidence_type") != "standard_plane_interval":
                continue
            source = row.get("source") or {}
            if "column=SP_index" not in str(source.get("selector", "")):
                continue
            start, end, eid = row.get("frame_start"), row.get("frame_end"), row.get("evidence_id")
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or start > end or not isinstance(eid, str) or not eid:
                raise ValueError("Invalid official SP_index evidence interval")
            source_indices = (row.get("annotation") or {}).get("source_frame_indices")
            if (
                not isinstance(source_indices, list)
                or any(
                    not isinstance(frame, int) or isinstance(frame, bool) or frame < 0
                    for frame in source_indices
                )
                or source_indices != sorted(set(source_indices))
            ):
                raise ValueError("SP_index source frame indices are invalid")
            if source_frame_indices is None:
                source_frame_indices = source_indices
            elif source_indices != source_frame_indices:
                raise ValueError("SP_index intervals disagree on source frame indices")
            current_interval = set(range(start, end + 1))
            if not current_interval.issubset(source_indices):
                raise ValueError("SP_index source indices do not cover the interval")
            interval_frames.update(current_interval)
            for frame in range(start, end + 1):
                if frame in frames:
                    raise ValueError("Overlapping SP_index evidence intervals")
                frames[frame] = {"frame_index":frame, "evidence_ids":[eid], "source":"SP_index", "is_standard":True}
        if source_frame_indices is not None and interval_frames != set(source_frame_indices):
            raise ValueError("SP_index source indices do not match the interval union")
    elif policy_id in {"p3.brachial.no_needle_high_mask_area_onset", "p3.thyroid.high_mask_area_onset"}:
        wanted = "nerve_target_geometry" if policy_id.startswith("p3.brachial.") else "lesion_segmentation"
        for row in selected:
            if row.get("evidence_type") != wanted:
                continue
            frame, eid = row.get("frame_start"), row.get("evidence_id")
            if not isinstance(frame, int) or isinstance(frame, bool) or row.get("frame_end") != frame or not isinstance(eid, str) or not eid or frame in frames:
                raise ValueError("Invalid or duplicate P3 area evidence frame")
            annotation = row.get("annotation") or {}
            if policy_id.startswith("p3.brachial."):
                consistency, qa_eligible = annotation.get("annotation_consistency"), annotation.get("qa_eligible")
                eligible = consistency == "consistent_positive" and qa_eligible is True
                frames[frame] = {"frame_index":frame, "evidence_ids":[eid], "area":annotation.get("mask_area_pixels"),
                                 "eligible":eligible, "annotation_consistency":consistency, "qa_eligible":qa_eligible}
            else:
                frames[frame] = {"frame_index":frame, "evidence_ids":[eid], "area":annotation.get("mask_area_pixels"),
                                 "eligible":annotation.get("mask_nonempty") is True}
    else:
        grouped: dict[int, dict[int, dict[str, Any]]] = {}
        for row in selected:
            if row.get("evidence_type") != "lesion_roi":
                continue
            frame, eid = row.get("frame_start"), row.get("evidence_id")
            annotation = row.get("annotation") or {}
            instance = annotation.get("instance_id")
            if (not isinstance(frame, int) or isinstance(frame, bool) or row.get("frame_end") != frame
                    or not isinstance(instance, int) or isinstance(instance, bool) or not isinstance(eid, str) or not eid):
                raise ValueError("Invalid BUSV ROI evidence")
            at_frame = grouped.setdefault(frame, {})
            if instance in at_frame:
                raise ValueError("Duplicate BUSV instance in frame")
            at_frame[instance] = row
        if policy_id == "p3.busv.single_high_bbox_area_onset":
            all_ids = {instance for values in grouped.values() for instance in values}
            if len(all_ids) > 1:
                raise ValueError("BUSV single-target policy cannot include multiple instances")
        for frame, values in grouped.items():
            ids = sorted(str(row["evidence_id"]) for row in values.values())
            if policy_id == "p3.busv.multi_first_confirmed_window":
                frames[frame] = {"frame_index":frame, "evidence_ids":ids, "roi_count":len(values)}
            else:
                row = next(iter(values.values()))
                frames[frame] = {"frame_index":frame, "evidence_ids":ids,
                                 "area":(row.get("annotation") or {}).get("area"), "eligible":True}
    return [frames[frame] for frame in sorted(frames)]
