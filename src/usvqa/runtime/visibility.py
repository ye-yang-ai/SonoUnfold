"""Causal-visibility and forbidden-field audits for compiled inputs."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any


FORBIDDEN_KEYS = {
    "answer",
    "answer_rule",
    "proposed_answer",
    "answer_evidence_ids",
    "observed_evidence_ids",
    "forecast_target_evidence_ids",
    "gold_derivation",
    "p4_selection",
    "correct_choice",
    "variant_by_choice",
    "review_status",
    "generation_status",
}


def audit_eval_item(
    item: dict[str, Any],
    source_row: dict[str, Any],
    *,
    repo_root: Path,
) -> list[str]:
    errors: list[str] = []
    _find_forbidden_keys(item.get("model_input"), "model_input", errors)
    routing = item["routing"]
    model_input = item["model_input"]
    media = model_input["media"]
    query = source_row["query"]
    protocol = routing["protocol"]
    condition = item["audit"]["input_condition"]

    if condition == "text_only" and media:
        errors.append("text_only input must not contain media")
    if condition != "future_leakage_oracle" and any(entry["role"] == "oracle" for entry in media):
        errors.append("oracle media is forbidden outside future_leakage_oracle")

    sequence_indices = [entry["sequence_index"] for entry in media]
    if sequence_indices != list(range(len(media))):
        errors.append("media sequence_index must be contiguous and ordered")
    for entry in media:
        stored_path = str(entry["path"])
        posix_path = PurePosixPath(stored_path)
        if "\\" in stored_path or posix_path.is_absolute() or ".." in posix_path.parts:
            errors.append(f"invalid repository-relative media path: {stored_path}")
        elif not (repo_root / stored_path).is_file():
            errors.append(f"missing media file: {stored_path}")

    video_media = [entry for entry in media if str(entry.get("mime_type", "")).startswith("video/")]
    frame_media = [
        entry
        for entry in media
        if entry["role"] in {"history", "current"}
        and not str(entry.get("mime_type", "")).startswith("video/")
    ]
    if protocol in {"P1", "P2"}:
        if len(video_media) != 1:
            errors.append(f"{protocol} must contain exactly one native video media item")
        if frame_media:
            errors.append(f"{protocol} must not contain frame-sequence media")
    elif protocol in {"P3", "P4"} and video_media:
        errors.append(f"{protocol} must use multi_image frame media, not video media")
    frame_indices = [entry["frame_index"] for entry in frame_media]
    query_frame = int(query["frame"])
    if any(frame is not None and frame > query_frame for frame in frame_indices):
        errors.append("causal frame media extends beyond query.frame")
    reference_indices = [
        entry["frame_index"]
        for entry in media
        if entry["role"] == "reference" and entry["frame_index"] is not None
    ]
    if any(frame > query_frame for frame in reference_indices):
        errors.append("reference media extends beyond query.frame")

    visibility = model_input["visibility"]
    if protocol == "P1":
        if not visibility["end_of_stream"] or not visibility["source_end_known"]:
            errors.append("P1 must expose end_of_stream and source_end_known")
    elif protocol == "P2":
        if visibility["end_of_stream"] or visibility["source_end_known"]:
            errors.append("P2 must hide stream end and source length")
        if visibility["time_metadata_visible_to_model"]:
            errors.append("P2 must hide checkpoint time metadata")
    elif protocol == "P4":
        expected = list(query.get("sampled_frame_indices") or [])
        if condition == "shuffled_frames" and sorted(frame_indices) != sorted(expected):
            errors.append(f"P4 shuffled frame set differs from sampled_frame_indices: {frame_indices}")
        elif condition not in {"text_only", "single_frame", "shuffled_frames"} and frame_indices != expected:
            errors.append(f"P4 frame order differs from sampled_frame_indices: {frame_indices} != {expected}")
        if visibility["end_of_stream"] or visibility["source_end_known"]:
            errors.append("P4 must not expose stream end")
    elif protocol == "P3":
        if source_row.get("execution_track") not in {"model_triggered", "gold_triggered"}:
            errors.append("P3 source must declare an execution track")
        if visibility["end_of_stream"] or visibility["source_end_known"]:
            errors.append("streaming P3 must hide stream end and source length")
        if visibility["time_metadata_visible_to_model"]:
            errors.append("streaming P3 must hide absolute time metadata")
        if not frame_media or frame_indices[-1] != query_frame:
            errors.append("streaming P3 frame media must end at query.frame")

    visible_until = visibility["observed_until_frame"]
    if condition == "text_only" and visible_until is not None:
        errors.append("text_only observed_until_frame must be null")
    if condition != "text_only" and visible_until != query_frame:
        errors.append("observed_until_frame must equal query.frame")
    return errors


def _find_forbidden_keys(value: Any, location: str, errors: list[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_KEYS:
                errors.append(f"forbidden field at {location}.{key}")
            _find_forbidden_keys(child, f"{location}.{key}", errors)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _find_forbidden_keys(child, f"{location}[{index}]", errors)
