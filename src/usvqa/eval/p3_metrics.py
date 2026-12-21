"""Instance-level metrics for P3 streaming event gates."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

from usvqa.runtime.schemas import validate_contract


def score_p3_gate_result(
    *,
    repo_root: Path,
    instance: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    if result.get("p3_instance_id") != instance.get("p3_instance_id"):
        raise ValueError("P3 gate result does not belong to the supplied instance")
    if result.get("video_id") != instance.get("video_id"):
        raise ValueError("P3 gate result video does not match the supplied instance")

    gold = instance["gold_event"]
    gold_status = str(gold["status"])
    predicted = result.get("predicted_trigger_frame")
    system_failure = result.get("status") != "completed"
    confirmation = gold.get("confirmation_frame")
    window = gold.get("valid_detection_window")
    window_start = window.get("start_frame") if isinstance(window, dict) else None
    window_end = window.get("end_frame") if isinstance(window, dict) else None

    exact_hit: bool | None = None
    window_hit: bool | None = None
    delay: int | None = None
    signed_offset: int | None = None
    negative_correct: bool | None = None

    if system_failure:
        outcome = "system_failure"
    elif gold_status == "absent":
        negative_correct = predicted is None
        outcome = "negative_stream_correct" if negative_correct else "negative_false_trigger"
    else:
        if not all(isinstance(value, int) for value in (confirmation, window_start, window_end)):
            raise ValueError("Positive P3 instance is missing a valid gold confirmation window")
        if predicted is None:
            exact_hit = False
            window_hit = False
            outcome = "missed_event"
        else:
            signed_offset = int(predicted) - int(confirmation)
            exact_hit = predicted == confirmation
            window_hit = int(window_start) <= predicted <= int(window_end)
            if exact_hit:
                delay = 0
                outcome = "exact_onset"
            elif predicted < int(window_start):
                outcome = "early_false_trigger"
            elif window_hit:
                delay = predicted - int(confirmation)
                outcome = "detected_with_delay"
            else:
                outcome = "late_outside_window"

    metric = {
        "schema_version": "p3_gate_metric.v1",
        "run_id": str(result["run_id"]),
        "p3_instance_id": str(instance["p3_instance_id"]),
        "dataset": str(result["dataset"]),
        "video_id": str(instance["video_id"]),
        "event_type": str(instance["event_type"]),
        "gold_event_status": gold_status,
        "gold_confirmation_frame": confirmation,
        "gold_window_start_frame": window_start,
        "gold_window_end_frame": window_end,
        "predicted_trigger_frame": predicted,
        "outcome": outcome,
        "exact_onset_hit": exact_hit,
        "event_window_hit": window_hit,
        "detection_delay_frames": delay,
        "signed_frame_offset": signed_offset,
        "negative_stream_correct": negative_correct,
        "system_failure": system_failure,
    }
    validate_contract(repo_root, "p3_gate_metric", metric)
    return metric


def summarize_p3_gate_metrics(
    *,
    repo_root: Path,
    run_group_id: str,
    identity: dict[str, Any],
    metrics: list[dict[str, Any]],
    resources: dict[str, Any],
) -> dict[str, Any]:
    if not metrics:
        raise ValueError("Cannot aggregate an empty P3 gate metric collection")
    for metric in metrics:
        validate_contract(repo_root, "p3_gate_metric", metric)
    instance_ids = [str(metric["p3_instance_id"]) for metric in metrics]
    if len(instance_ids) != len(set(instance_ids)):
        raise ValueError("P3 gate aggregation contains duplicate instance IDs")

    outcomes = Counter(str(metric["outcome"]) for metric in metrics)
    outcome_names = (
        "exact_onset",
        "detected_with_delay",
        "early_false_trigger",
        "late_outside_window",
        "missed_event",
        "negative_stream_correct",
        "negative_false_trigger",
        "system_failure",
    )
    positive_count = sum(metric["gold_event_status"] == "present" for metric in metrics)
    negative_count = sum(metric["gold_event_status"] == "absent" for metric in metrics)
    exact_hits = sum(metric["exact_onset_hit"] is True for metric in metrics)
    window_hits = sum(metric["event_window_hit"] is True for metric in metrics)
    negative_correct = sum(metric["negative_stream_correct"] is True for metric in metrics)
    delays = [
        int(metric["detection_delay_frames"])
        for metric in metrics
        if metric["detection_delay_frames"] is not None
    ]

    summary = {
        "schema_version": "p3_gate_metrics_summary.v1",
        "run_group_id": run_group_id,
        **identity,
        "source_run_ids": [str(metric["run_id"]) for metric in metrics],
        "instance_count": len(metrics),
        "positive_instance_count": positive_count,
        "negative_instance_count": negative_count,
        "system_failure_count": outcomes["system_failure"],
        "outcome_counts": {name: outcomes[name] for name in outcome_names},
        "exact_onset_hits": exact_hits,
        "event_window_hits": window_hits,
        "negative_stream_correct_count": negative_correct,
        "rates": {
            "s0_window_hit_rate": _rate(window_hits, len(metrics)),
            "exact_onset_accuracy": _rate(exact_hits, positive_count),
            "event_window_recall": _rate(window_hits, positive_count),
            "early_false_trigger_rate": _rate(outcomes["early_false_trigger"], positive_count),
            "late_outside_window_rate": _rate(outcomes["late_outside_window"], positive_count),
            "missed_event_rate": _rate(outcomes["missed_event"], positive_count),
            "negative_stream_specificity": _rate(negative_correct, negative_count),
            "negative_false_trigger_rate": _rate(
                outcomes["negative_false_trigger"], negative_count
            ),
            "system_failure_rate": _rate(outcomes["system_failure"], len(metrics)),
        },
        "delay_frames_on_window_hits": {
            "count": len(delays),
            "mean": mean(delays) if delays else None,
            "median": median(delays) if delays else None,
            "minimum": min(delays) if delays else None,
            "maximum": max(delays) if delays else None,
        },
        "resources": resources,
    }
    validate_contract(repo_root, "p3_gate_metrics_summary", summary)
    return summary


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
