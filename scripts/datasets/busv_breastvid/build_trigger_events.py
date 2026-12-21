"""Materialize BUSV single- and multi-instance trigger evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = DEFAULT_REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.qa.p3 import derive_high_information_interval  # noqa: E402


DATASET_ID = "busv_breastvid"
EVIDENCE_TYPE = "single_instance_high_bbox_area_interval"
POLICY_ID = "p3.busv.single_high_bbox_area_onset"
MULTI_EVIDENCE_TYPE = "multi_instance_first_confirmed_window"
MULTI_POLICY_ID = "p3.busv.multi_first_confirmed_window"
EVIDENCE_RELATIVE_PATH = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/evidence.jsonl"
)
OUTPUT_RELATIVE_PATH = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/trigger_events.jsonl"
)
REPORT_RELATIVE_PATH = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/trigger_events_build_report.json"
)
RULES_RELATIVE_PATH = Path(
    "configs/datasets/busv_breastvid/trigger_evidence_rules.json"
)
VIDEOS_RELATIVE_PATH = Path(
    "data/manifests/frames_v1/busv_breastvid/videos.jsonl"
)
MULTI_MANIFEST_RELATIVE_PATH = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/busv_breastvid/multi_instance_sample_manifest.json"
)


class TriggerEventBuildError(RuntimeError):
    """Raised when BUSV evidence cannot support deterministic trigger events."""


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
                raise TriggerEventBuildError(
                    f"Invalid JSONL at {path}:{line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise TriggerEventBuildError(
                    f"Expected an object at {path}:{line_number}"
                )
            rows.append(row)
    return rows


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


def _validate_candidate(
    row: dict[str, Any], video: dict[str, Any], seen_frames: set[int]
) -> None:
    frame_index = int(row["frame_start"])
    if int(row["frame_end"]) != frame_index:
        raise TriggerEventBuildError(f"ROI spans multiple frames: {row['evidence_id']}")
    if not 0 <= frame_index < int(video["num_frames"]):
        raise TriggerEventBuildError(f"ROI frame is out of range: {row['evidence_id']}")
    seen_frames.add(frame_index)

    annotation = row["annotation"]
    bbox = annotation["bbox"]
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise TriggerEventBuildError(f"Invalid bbox: {row['evidence_id']}")
    x, y, width, height = (int(value) for value in bbox)
    area = int(annotation["area"])
    if width <= 0 or height <= 0 or area != width * height:
        raise TriggerEventBuildError(f"Invalid bbox area: {row['evidence_id']}")
    if (
        x < 0
        or y < 0
        or x + width > int(video["width"])
        or y + height > int(video["height"])
    ):
        raise TriggerEventBuildError(f"Out-of-bounds bbox: {row['evidence_id']}")


def build_single_instance_events(
    repo_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    videos = _load_jsonl(repo_root / VIDEOS_RELATIVE_PATH)
    evidence = _load_jsonl(repo_root / EVIDENCE_RELATIVE_PATH)
    rules_path = repo_root / RULES_RELATIVE_PATH
    with rules_path.open("r", encoding="utf-8") as handle:
        rules = json.load(handle)
    output_rule = Path(rules["derived_event_record"]["recommended_output"])
    if output_rule.as_posix() != OUTPUT_RELATIVE_PATH.as_posix():
        raise TriggerEventBuildError(
            "Configured trigger-event output does not match the builder output"
        )

    videos_by_id = {str(row["video_id"]): row for row in videos}
    if len(videos_by_id) != len(videos):
        raise TriggerEventBuildError("Duplicate video_id in BUSV videos.jsonl")

    roi_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    trajectory_by_key: dict[tuple[str, int], str] = {}
    evidence_ids: set[str] = set()
    for row in evidence:
        evidence_id = str(row["evidence_id"])
        if evidence_id in evidence_ids:
            raise TriggerEventBuildError(f"Duplicate evidence_id: {evidence_id}")
        evidence_ids.add(evidence_id)
        video_id = str(row["video_id"])
        if video_id not in videos_by_id:
            raise TriggerEventBuildError(f"Evidence references unknown video: {video_id}")
        if row["evidence_type"] == "lesion_roi":
            roi_by_video[video_id].append(row)
        elif row["evidence_type"] == "lesion_roi_trajectory":
            key = (video_id, int(row["annotation"]["instance_id"]))
            if key in trajectory_by_key:
                raise TriggerEventBuildError(f"Duplicate trajectory evidence: {key}")
            trajectory_by_key[key] = evidence_id

    events: list[dict[str, Any]] = []
    excluded_multi_instance_videos = 0
    onset_at_frame_zero = 0
    videos_with_max_area_ties = 0
    maximum_tie_count = 0
    p3_s3_option_a = 0
    p3_s3_option_b = 0
    p3_s3_option_c = 0
    for video_id, video in sorted(videos_by_id.items()):
        candidates = roi_by_video.get(video_id, [])
        if not candidates:
            raise TriggerEventBuildError(f"Video has no lesion ROI evidence: {video_id}")
        instance_ids = sorted(
            {int(row["annotation"]["instance_id"]) for row in candidates}
        )
        if len(instance_ids) != 1:
            excluded_multi_instance_videos += 1
            continue

        seen_frames: set[int] = set()
        for row in candidates:
            _validate_candidate(row, video, seen_frames)
        expected_frames = set(range(int(video["num_frames"])))
        if seen_frames != expected_frames:
            missing = sorted(expected_frames - seen_frames)
            raise TriggerEventBuildError(
                f"Incomplete single-instance ROI sequence for {video_id}; "
                f"missing frames: {missing[:10]}"
            )

        candidates.sort(
            key=lambda row: (
                int(row["frame_start"]),
                int(row["annotation"]["source_annotation_id"]),
            )
        )
        interval = derive_high_information_interval(
            (int(row["frame_start"]), int(row["annotation"]["area"])) for row in candidates
        )
        if interval is None:
            raise TriggerEventBuildError(f"No positive high-area interval: {video_id}")
        selected_frame = interval.event_start_frame
        selected = next(row for row in candidates if int(row["frame_start"]) == selected_frame)
        tie_count = sum(
            int(row["annotation"]["area"]) == interval.maximum_area for row in candidates
        )
        annotation = selected["annotation"]
        instance_id = instance_ids[0]
        trajectory_id = trajectory_by_key.get((video_id, instance_id))
        if trajectory_id is None:
            raise TriggerEventBuildError(
                f"Missing trajectory evidence for {video_id}/instance {instance_id}"
            )
        if selected_frame == 0:
            onset_at_frame_zero += 1
        if tie_count > 1:
            videos_with_max_area_ties += 1
        maximum_tie_count = max(maximum_tie_count, tie_count)

        if selected_frame == 0:
            relative_area_gold: dict[str, Any] = {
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
            previous_frame = selected_frame - 1
            previous_candidates = [
                row
                for row in candidates
                if int(row["frame_start"]) == previous_frame
            ]
            if len(previous_candidates) != 1:
                p3_s3_option_c += 1
                relative_area_gold = {
                    "status": "insufficient_previous_frame_roi_evidence",
                    "previous_frame_index": previous_frame,
                    "previous_source_evidence_ids": [
                        str(row["evidence_id"]) for row in previous_candidates
                    ],
                    "previous_bbox_area": None,
                    "area_increase_numerator": None,
                    "area_increase_denominator": None,
                    "threshold_numerator": 1,
                    "threshold_denominator": 10,
                    "gold_option": "C",
                }
            else:
                previous = previous_candidates[0]
                previous_area = int(previous["annotation"]["area"])
                current_area = int(annotation["area"])
                area_increase = current_area - previous_area
                if area_increase < 0:
                    raise TriggerEventBuildError(
                        f"Selected peak is smaller than its previous frame: {video_id}"
                    )
                gold_option = "A" if 10 * area_increase >= previous_area else "B"
                if gold_option == "A":
                    p3_s3_option_a += 1
                else:
                    p3_s3_option_b += 1
                relative_area_gold = {
                    "status": "ready",
                    "previous_frame_index": previous_frame,
                    "previous_source_evidence_ids": [str(previous["evidence_id"])],
                    "previous_frame_path": str(previous["annotation"]["frame_path"]),
                    "previous_bbox_area": previous_area,
                    "area_increase_numerator": area_increase,
                    "area_increase_denominator": previous_area,
                    "threshold_numerator": 1,
                    "threshold_denominator": 10,
                    "gold_option": gold_option,
                }

        trigger_id = (
            f"{video_id}__trigger__single_high_bbox_area_onset__f{selected_frame:06d}"
        )
        events.append(
            {
                "evidence_id": trigger_id,
                "trigger_id": trigger_id,
                "video_id": video_id,
                "instance_scope": "single_instance",
                "evidence_type": EVIDENCE_TYPE,
                "frame_start": selected_frame,
                "frame_end": selected_frame,
                "event_start_frame": selected_frame,
                "event_end_frame": interval.event_end_frame,
                "query_frame": selected_frame,
                "trigger_policy": POLICY_ID,
                "label": "single_instance_high_bbox_area_onset",
                "annotation": {
                    "selected_frame_index": selected_frame,
                    "interval_start_frame": interval.event_start_frame,
                    "anchor_frame": interval.anchor_frame,
                    "interval_end_frame": interval.event_end_frame,
                    "maximum_area": interval.maximum_area,
                    "threshold_numerator": interval.threshold_numerator,
                    "threshold_denominator": interval.threshold_denominator,
                    "bbox": [int(value) for value in annotation["bbox"]],
                    "bbox_format": "xywh",
                    "bbox_area": int(annotation["area"]),
                    "source_annotation_id": int(annotation["source_annotation_id"]),
                    "selected_source_evidence_id": str(selected["evidence_id"]),
                    "candidate_frame_count": len(seen_frames),
                    "candidate_roi_count": len(candidates),
                    "max_area_tie_count": tie_count,
                    "tie_breaker": "earliest global maximum anchors the contiguous 90 percent interval",
                    "frame_path": str(annotation["frame_path"]),
                    "gold_only_instance_id": instance_id,
                    "p3_s3_relative_bbox_area_gold": relative_area_gold,
                },
                "source_evidence_ids": [
                    str(row["evidence_id"]) for row in candidates
                ],
                "source": {
                    "evidence_file": EVIDENCE_RELATIVE_PATH.as_posix(),
                    "trajectory_evidence_id": trajectory_id,
                    "rule_file": RULES_RELATIVE_PATH.as_posix(),
                },
                "causal_mode": "streaming_high_information_interval_onset",
                "model_triggered_supported": True,
            }
        )

    events.sort(key=lambda row: (str(row["video_id"]), str(row["trigger_id"])))
    audit = {
        "single_instance_trigger_records": len(events),
        "excluded_multi_instance_videos": excluded_multi_instance_videos,
        "onset_at_frame_zero": onset_at_frame_zero,
        "onset_after_frame_zero": len(events) - onset_at_frame_zero,
        "videos_with_max_area_ties": videos_with_max_area_ties,
        "maximum_tie_count": maximum_tie_count,
        "p3_s3_eligible_records": p3_s3_option_a + p3_s3_option_b + p3_s3_option_c,
        "p3_s3_skipped_frame_zero": onset_at_frame_zero,
        "p3_s3_option_A_increase_ge_10pct": p3_s3_option_a,
        "p3_s3_option_B_increase_lt_10pct": p3_s3_option_b,
        "p3_s3_option_C_insufficient": p3_s3_option_c,
    }
    return events, audit


def build_multi_instance_events(
    repo_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    videos = _load_jsonl(repo_root / VIDEOS_RELATIVE_PATH)
    evidence = _load_jsonl(repo_root / EVIDENCE_RELATIVE_PATH)
    manifest = json.loads(
        (repo_root / MULTI_MANIFEST_RELATIVE_PATH).read_text(encoding="utf-8")
    )
    videos_by_id = {str(row["video_id"]): row for row in videos}
    eligible = {
        str(row["video_id"]): row for row in manifest.get("eligible_videos", [])
    }
    if len(eligible) != 9:
        raise TriggerEventBuildError(
            f"Expected 9 eligible multi-instance videos, found {len(eligible)}"
        )

    roi_by_video_frame: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    trajectory_by_video: dict[str, list[str]] = defaultdict(list)
    for row in evidence:
        video_id = str(row["video_id"])
        if video_id not in eligible:
            continue
        if row["evidence_type"] == "lesion_roi":
            roi_by_video_frame[video_id][int(row["frame_start"])].append(row)
        elif row["evidence_type"] == "lesion_roi_trajectory":
            trajectory_by_video[video_id].append(str(row["evidence_id"]))

    events: list[dict[str, Any]] = []
    starts_at_frame_zero = 0
    formation_observed_count = 0
    max_simultaneous_instances = 0
    for video_id, manifest_row in sorted(eligible.items()):
        video = videos_by_id.get(video_id)
        if video is None:
            raise TriggerEventBuildError(
                f"Multi-instance manifest references unknown video: {video_id}"
            )
        frame_rows = roi_by_video_frame.get(video_id, {})
        num_frames = int(video["num_frames"])
        counts: list[int] = []
        for frame in range(num_frames):
            instance_ids = {
                int(row["annotation"]["instance_id"])
                for row in frame_rows.get(frame, [])
                if int(row["annotation"]["area"]) > 0
            }
            counts.append(len(instance_ids))
        starts = [
            frame
            for frame in range(max(0, num_frames - 2))
            if all(counts[index] >= 2 for index in range(frame, frame + 3))
        ]
        if not starts:
            raise TriggerEventBuildError(
                f"No three-frame multi-instance window for {video_id}"
            )
        event_start = starts[0]
        query_frame = event_start + 2
        if event_start != int(manifest_row["event_start_frame"]):
            raise TriggerEventBuildError(
                f"Derived multi-instance event start disagrees with manifest: {video_id}"
            )
        if query_frame != int(manifest_row["query_frame"]):
            raise TriggerEventBuildError(
                f"Derived multi-instance query frame disagrees with manifest: {video_id}"
            )
        formation_observed = event_start > 0 and counts[event_start - 1] < 2
        if formation_observed != bool(manifest_row["formation_observed"]):
            raise TriggerEventBuildError(
                f"Derived multi-instance formation state disagrees with manifest: {video_id}"
            )
        if event_start == 0:
            starts_at_frame_zero += 1
        if formation_observed:
            formation_observed_count += 1
        max_simultaneous_instances = max(max_simultaneous_instances, max(counts))

        window_rows = [
            row
            for frame in range(event_start, query_frame + 1)
            for row in frame_rows.get(frame, [])
        ]
        if not window_rows:
            raise TriggerEventBuildError(
                f"Multi-instance event has no supporting ROI evidence: {video_id}"
            )
        query_rows = frame_rows.get(query_frame, [])
        query_instance_ids = sorted(
            {int(row["annotation"]["instance_id"]) for row in query_rows}
        )
        frame_paths = {
            str(row["annotation"]["frame_path"]) for row in query_rows
        }
        if len(frame_paths) != 1:
            raise TriggerEventBuildError(
                f"Multi-instance query frame has inconsistent frame paths: {video_id}"
            )

        trigger_id = (
            f"{video_id}__trigger__multi_first_confirmed_window__f{query_frame:06d}"
        )
        events.append(
            {
                "evidence_id": trigger_id,
                "trigger_id": trigger_id,
                "video_id": video_id,
                "instance_scope": "multi_instance",
                "evidence_type": MULTI_EVIDENCE_TYPE,
                "frame_start": query_frame,
                "frame_end": query_frame,
                "event_start_frame": event_start,
                "query_frame": query_frame,
                "trigger_policy": MULTI_POLICY_ID,
                "label": "first_confirmed_multi_instance_window",
                "annotation": {
                    "window_start_frame": event_start,
                    "window_end_frame": query_frame,
                    "confirmation_window_frames": 3,
                    "visible_instance_count_by_frame": {
                        str(frame): counts[frame]
                        for frame in range(event_start, query_frame + 1)
                    },
                    "formation_observed": formation_observed,
                    "starts_multi_instance": event_start == 0,
                    "query_frame_path": next(iter(frame_paths)),
                    "gold_only_instance_ids_at_query": query_instance_ids,
                    "max_simultaneous_instances_in_video": max(counts),
                },
                "source_evidence_ids": sorted(
                    str(row["evidence_id"]) for row in window_rows
                ),
                "source": {
                    "evidence_file": EVIDENCE_RELATIVE_PATH.as_posix(),
                    "trajectory_evidence_ids": sorted(
                        trajectory_by_video.get(video_id, [])
                    ),
                    "sample_manifest": MULTI_MANIFEST_RELATIVE_PATH.as_posix(),
                    "rule_file": RULES_RELATIVE_PATH.as_posix(),
                },
                "causal_mode": "streaming_first_confirmed_window",
                "model_triggered_supported": True,
            }
        )

    audit = {
        "multi_instance_trigger_records": len(events),
        "multi_instance_starts_at_frame_zero": starts_at_frame_zero,
        "multi_instance_formation_observed": formation_observed_count,
        "multi_instance_max_simultaneous_instances": max_simultaneous_instances,
    }
    return events, audit


def build_trigger_events(
    repo_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    single_events, single_audit = build_single_instance_events(repo_root)
    multi_events, multi_audit = build_multi_instance_events(repo_root)
    events = single_events + multi_events
    events.sort(
        key=lambda row: (
            str(row["video_id"]),
            str(row["evidence_type"]),
            str(row["trigger_id"]),
        )
    )
    trigger_ids = [str(row["trigger_id"]) for row in events]
    evidence_ids = [str(row["evidence_id"]) for row in events]
    if len(trigger_ids) != len(set(trigger_ids)):
        raise TriggerEventBuildError("Duplicate trigger_id in generated trigger events")
    if len(evidence_ids) != len(set(evidence_ids)):
        raise TriggerEventBuildError("Duplicate evidence_id in generated trigger events")
    return events, {**single_audit, **multi_audit}


def materialize(repo_root: Path) -> dict[str, Any]:
    events, audit = build_trigger_events(repo_root)
    output_path = repo_root / OUTPUT_RELATIVE_PATH
    _atomic_write_jsonl(output_path, events)

    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "complete",
        "trigger_policies": [POLICY_ID, MULTI_POLICY_ID],
        "evidence_types": [EVIDENCE_TYPE, MULTI_EVIDENCE_TYPE],
        **audit,
        "total_trigger_records": len(events),
        "source_evidence_file": EVIDENCE_RELATIVE_PATH.as_posix(),
        "source_evidence_sha256": _sha256(repo_root / EVIDENCE_RELATIVE_PATH),
        "trigger_rules_file": RULES_RELATIVE_PATH.as_posix(),
        "trigger_rules_sha256": _sha256(repo_root / RULES_RELATIVE_PATH),
        "output_file": OUTPUT_RELATIVE_PATH.as_posix(),
        "output_sha256": _sha256(output_path),
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    _atomic_write_json(repo_root / REPORT_RELATIVE_PATH, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    try:
        if args.dry_run:
            events, audit = build_trigger_events(repo_root)
            report: dict[str, Any] = {
                "status": "dry_run",
                "trigger_policies": [POLICY_ID, MULTI_POLICY_ID],
                **audit,
                "total_trigger_records": len(events),
            }
        else:
            report = materialize(repo_root)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, TriggerEventBuildError) as exc:
        print(f"BUSV trigger-event generation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
