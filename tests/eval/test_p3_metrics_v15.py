from pathlib import Path

import pytest

from usvqa.eval.p3_metrics import score_p3_gate_result, summarize_p3_gate_metrics


REPO_ROOT = Path(__file__).resolve().parents[2]


def _instance() -> dict:
    return {
        "p3_instance_id": "video__p3__instance01",
        "video_id": "video",
        "event_type": "target_event",
        "gold_event": {
            "status": "present",
            "confirmation_frame": 2,
            "valid_detection_window": {"start_frame": 2, "end_frame": 4},
        },
    }


def _metric(predicted: int | None, index: int) -> dict:
    instance = _instance()
    instance["p3_instance_id"] += f"-{index}"
    instance["video_id"] += f"-{index}"
    return score_p3_gate_result(
        repo_root=REPO_ROOT,
        instance=instance,
        result={
            "run_id": f"run-{index}",
            "p3_instance_id": instance["p3_instance_id"],
            "dataset": "synthetic",
            "video_id": instance["video_id"],
            "status": "completed",
            "predicted_trigger_frame": predicted,
        },
    )


def test_s0_window_hit_rate_uses_every_p3_instance_as_denominator() -> None:
    metrics = [_metric(value, index) for index, value in enumerate((1, 3, 7, None), 1)]
    summary = summarize_p3_gate_metrics(
        repo_root=REPO_ROOT,
        run_group_id="uteval15-s0",
        identity={
            "benchmark_version": "1.5",
            "language": "en",
            "p3_instance_source_digest": "1" * 64,
            "trigger_policy_id": "p3.synthetic",
            "event_type": "target_event",
            "provider": "mock",
            "model": "mock-model",
            "model_config_digest": "2" * 64,
            "prompt_template_id": "mock-gate",
            "prompt_template_digest": "3" * 64,
        },
        metrics=metrics,
        resources={
            "gate_request_count": 4,
            "completed_request_count": 4,
            "failed_request_count": 0,
            "total_visible_images": 4,
            "maximum_visible_images_per_request": 1,
            "total_input_tokens": 4,
            "total_output_tokens": 4,
            "total_tokens": 8,
            "summed_request_latency_ms": 4.0,
            "mean_request_latency_ms": 1.0,
            "maximum_request_latency_ms": 1.0,
        },
    )

    assert summary["instance_count"] == 4
    assert summary["event_window_hits"] == 1
    assert summary["rates"]["s0_window_hit_rate"] == pytest.approx(0.25)
    assert summary["rates"]["event_window_recall"] == pytest.approx(0.25)


def test_s0_counts_early_late_and_miss_as_non_hits() -> None:
    outcomes = [_metric(value, index)["outcome"] for index, value in enumerate((1, 7, None), 1)]
    assert outcomes == ["early_false_trigger", "late_outside_window", "missed_event"]
