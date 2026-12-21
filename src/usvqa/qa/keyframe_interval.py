"""Shared evaluator-only gold helpers derived from final P3 instances."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from usvqa.qa.jsonl import read_jsonl


@dataclass(frozen=True)
class KeyframeInterval:
    """Canonical interval used to derive cross-protocol gold answers."""

    video_id: str
    p3_instance_id: str
    trigger_policy_id: str
    confirmation_frame: int
    event_end_frame: int
    event_start_frame: int
    start_frame: int
    end_frame: int
    gold_event_id: str

    @classmethod
    def from_instance(cls, instance: dict[str, Any]) -> "KeyframeInterval | None":
        event = instance.get("gold_event") or {}
        window = event.get("valid_detection_window")
        if not isinstance(window, dict):
            return None
        start = window.get("start_frame")
        end = window.get("end_frame")
        if not isinstance(start, int) or not isinstance(end, int) or start > end:
            return None
        confirmation = int(event.get("confirmation_frame", start))
        event_end = int(event.get("event_end_frame", end))
        event_start = int(event.get("event_start_frame", start))
        return cls(
            video_id=str(instance["video_id"]),
            p3_instance_id=str(instance["p3_instance_id"]),
            trigger_policy_id=str(instance.get("trigger_policy_id", "")),
            confirmation_frame=confirmation,
            event_end_frame=event_end,
            event_start_frame=event_start,
            start_frame=int(start),
            end_frame=int(end),
            gold_event_id=str(event.get("event_id", "")),
        )

    def state(self, query_frame: int) -> str:
        if query_frame < self.start_frame:
            return "before"
        if query_frame <= self.end_frame:
            return "active"
        return "after"

    def derivation(self, query_frame: int, *, policy_id: str) -> dict[str, Any]:
        state = self.state(query_frame)
        return {
            "policy_id": policy_id,
            "p3_instance_id": self.p3_instance_id,
            "trigger_policy_id": self.trigger_policy_id,
            "gold_event_id": self.gold_event_id,
            "query_frame": int(query_frame),
            "window_start_frame": self.start_frame,
            "window_end_frame": self.end_frame,
            "event_start_frame": self.event_start_frame,
            "confirmation_frame": self.confirmation_frame,
            "event_end_frame": self.event_end_frame,
            "interval_state": state,
            "entered_by_query": query_frame >= self.start_frame,
            "current_frame_in_window": state == "active",
        }


def keyframe_intervals_from_instances(
    instances: list[dict[str, Any]],
) -> dict[str, KeyframeInterval]:
    """Build the interval index from P3 plans in the current build."""
    result: dict[str, KeyframeInterval] = {}
    for instance in instances:
        interval = KeyframeInterval.from_instance(instance)
        if interval is None:
            continue
        if interval.video_id in result:
            raise ValueError(f"Multiple P3 intervals for video: {interval.video_id}")
        result[interval.video_id] = interval
    return result


def load_keyframe_intervals(path: Path) -> dict[str, KeyframeInterval]:
    """Load final P3 instances and retain only instances with valid windows."""

    return keyframe_intervals_from_instances(read_jsonl(path))


def p3_instances_path(repo_root: Path, dataset: str, language: str) -> Path:
    return repo_root / "data/annotations/benchmark" / dataset / f"p3_instances.{language}.jsonl"
