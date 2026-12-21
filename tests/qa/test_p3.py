from __future__ import annotations

import pytest

from usvqa.qa.p3 import derive_high_information_interval
from usvqa.qa.validation import validate_p3_qa_links


def test_high_information_interval_expands_around_earliest_maximum() -> None:
    interval = derive_high_information_interval(
        enumerate([60, 91, 96, 100, 94, 89, 93])
    )

    assert interval is not None
    assert interval.as_dict() == {
        "event_start_frame": 1,
        "anchor_frame": 3,
        "event_end_frame": 4,
        "maximum_area": 100,
        "threshold_numerator": 9,
        "threshold_denominator": 10,
    }


def test_high_information_interval_uses_earliest_tied_maximum() -> None:
    interval = derive_high_information_interval([(0, 90), (1, 100), (2, 100), (3, 95)])

    assert interval is not None
    assert (interval.event_start_frame, interval.anchor_frame, interval.event_end_frame) == (0, 1, 3)


def test_high_information_interval_missing_frame_breaks_run() -> None:
    interval = derive_high_information_interval([(0, 95), (1, None), (2, 100), (3, 95)])

    assert interval is not None
    assert (interval.event_start_frame, interval.anchor_frame, interval.event_end_frame) == (2, 2, 3)


def test_high_information_interval_accepts_exact_integer_boundary() -> None:
    interval = derive_high_information_interval([(0, 89), (1, 90), (2, 100)])

    assert interval is not None
    assert interval.event_start_frame == 1


@pytest.mark.parametrize("samples", [[], [(0, None)], [(0, 0), (1, None)]])
def test_high_information_interval_without_positive_area_is_absent(
    samples: list[tuple[int, int | None]],
) -> None:
    assert derive_high_information_interval(samples) is None


def test_high_information_interval_rejects_duplicate_frames() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        derive_high_information_interval([(0, 1), (0, 2)])


def test_p3_link_validation_accepts_runtime_model_trigger_frame() -> None:
    instance = {
        "p3_instance_id": "video-1__p3__instance01",
        "video_id": "video-1",
        "trigger_policy_id": "p3.example",
        "gold_event": {
            "status": "present",
            "event_id": "video-1__p3__gold__f000010",
            "confirmation_frame": 10,
        },
    }
    row = {
        "qa_id": "runtime-q1",
        "protocol": "P3",
        "p3_instance_id": instance["p3_instance_id"],
        "video_id": instance["video_id"],
        "trigger_policy_id": instance["trigger_policy_id"],
        "trigger_event_id": (
            f"{instance['p3_instance_id']}__model_trigger__f000004"
        ),
        "execution_track": "model_triggered",
        "query": {"frame": 4},
    }

    assert validate_p3_qa_links([row], [instance]) == []
    row["trigger_event_id"] = "wrong-runtime-event"
    assert validate_p3_qa_links([row], [instance]) == [
        {
            "qa_id": "runtime-q1",
            "message": "model-triggered P3 QA has an invalid runtime trigger event",
        }
    ]


def test_brachial_p3_uses_fresh_high_area_interval_with_auditable_threshold():
    from usvqa.datasets.brachial_plexus_us.qa import _p3_high_area_interval, _build_p3_instance
    def row(frame, area, eligible=True):
        return {"frame_start": frame, "evidence_id": f"e{frame}", "annotation": {
            "annotation_consistency": "consistent_positive" if eligible else "consistent_empty",
            "qa_eligible": eligible, "mask_area_pixels": area}}
    evidence = {"nerve_target_geometry": [row(0, 89), row(1, 90), row(2, 100), row(3, 95), row(4, 100, False), row(5, 100)]}
    interval, by_frame = _p3_high_area_interval(evidence)
    assert (interval.event_start_frame, interval.anchor_frame, interval.event_end_frame) == (1, 2, 3)
    assert interval.maximum_area == 100 and (interval.threshold_numerator, interval.threshold_denominator) == (9, 10)
    instance = _build_p3_instance(video={"video_id": "v", "num_frames": 6}, language="en",
        policy={"event_code": "target", "policy_id": "p3.brachial.no_needle_high_mask_area_onset",
                "type": "streaming_event", "evaluation_type": "causal_event_detection",
                "event_gate": {"question": {"en": "Is the target visible?"}}, "stop_conditions": ["first_positive"]},
        event_start_frame=interval.event_start_frame, confirmation_frame=interval.event_start_frame,
        event_end_frame=interval.event_end_frame, supporting_evidence_ids=[by_frame[1]["evidence_id"]],
        template_ids=["s1"], gold_derivation=interval.as_dict())
    assert instance["gold_event"]["valid_detection_window"] == {"start_frame": 1, "end_frame": 3}
    assert instance["gold_derivation"]["anchor_frame"] == 2


def test_retired_p3_check_blocks_before_any_asset_builder(monkeypatch, tmp_path):
    import importlib.util
    from types import SimpleNamespace
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("guarded_p3_builder", root / "scripts/build_optimized_p3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "parse_args", lambda: SimpleNamespace(replace=False, write=False, check=True,
                                                                      repo_root=tmp_path, languages=["en"]))
    def forbidden(*args, **kwargs):
        raise AssertionError("unsafe asset builder was invoked")
    monkeypatch.setattr(module, "_artifact_payloads", forbidden)
    with pytest.raises(SystemExit, match="writes assets"):
        module.main()
    assert list(tmp_path.iterdir()) == []
