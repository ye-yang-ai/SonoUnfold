from __future__ import annotations

from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from usvqa.datasets.brachial_plexus_us.overlays import (
    generate_joint_overlay_set,
    generate_target_overlay_set,
)
from usvqa.datasets.brachial_plexus_us.qa import (
    _answer,
    _enumerate_p4_cases,
    _question,
    assign_splits,
    build_brachial_qa,
)
from usvqa.qa.p4 import P4TimingSpec


def _profile() -> dict:
    return {
        "profile_id": "test",
        "split_policy": {
            "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
            "seed": 20260920,
        },
        "minimum_trend_points": 5,
        "minimum_trend_duration_sec": 0.5,
        "distance_trend_epsilon_per_sec": 0.01,
    }


def test_split_reassignment_is_rejected() -> None:
    videos = [
        {
            "video_id": f"v{index:02d}",
            "device": "Sonosite" if index < 10 else "eSaote",
            "needle_mask_count": 1 if index % 2 else 0,
        }
        for index in range(20)
    ]
    with pytest.raises(ValueError, match="forbids split reassignment"):
        assign_splits(videos, _profile())


def test_current_adequacy_and_prefix_state_gold_mapping() -> None:
    by_type = {
        "nerve_target_geometry": [
            {
                "evidence_id": "g0",
                "frame_start": 0,
                "frame_end": 0,
                "annotation": {"localizable_state": 1},
            }
        ],
        "nerve_target_temporal_window": [
            {
                "evidence_id": "t0",
                "frame_start": 0,
                "frame_end": 0,
                "annotation": {
                    "localizable_state": 1,
                    "stable_localizable": False,
                    "prior_localizable": False,
                    "prior_unknown": False,
                },
            }
        ],
    }
    video = {"needle_mask_count": 0, "fps": 10.0, "num_frames": 1}
    assert _answer("no_needle_p2_s2_current_adequacy", by_type, 0, video, _profile()) == ("A", ["g0"])
    assert _answer("no_needle_p2_s3_prefix_state", by_type, 0, video, _profile()) == ("B", ["t0"])


def test_needle_overlay_question_requires_and_prepends_color_legend() -> None:
    template = {
        "template_id": "with_needle_p3_s4_event_overlay",
        "task_variant": "needle_target_overlay",
        "question": {
            "legend": {
                "zh": "颜色说明：红色点表示针尖，蓝色点表示针尾，青色区域表示针路或针体，黄色区域表示目标神经区域。",
                "en": "Color legend: red is the tip, blue is the tail, cyan is the needle, and yellow is the target.",
            },
            "zh": "请选择正确叠加图。",
            "en": "Select the correct overlay.",
        },
    }
    rendered = _question(template, "zh")
    assert rendered.startswith(template["question"]["legend"]["zh"])
    assert rendered.endswith(template["question"]["zh"])

    template["question"].pop("legend")
    with pytest.raises(ValueError, match="requires zh/en color legends"):
        _question(template, "zh")


def test_p4_uses_stable_confirmation_not_transient_run_start() -> None:
    frame_count = 29
    temporal = []
    for frame in range(frame_count):
        temporal.append(
            {
                "evidence_id": f"t{frame}",
                "frame_start": frame,
                "frame_end": frame,
                "annotation": {
                    "localizable_state": 1 if 10 <= frame <= 11 or frame >= 16 else 0,
                    "stable_localizable": frame >= 20,
                    "first_stable_confirmation": frame == 20,
                },
            }
        )
    video = {"video_id": "v", "needle_mask_count": 0, "fps": 4.0, "num_frames": frame_count}
    frame_rows = [
        {"frame_index": frame, "timestamp_sec": frame / 4.0}
        for frame in range(frame_count)
    ]
    spec = P4TimingSpec(
        history_seconds=3.0,
        sampling_fps=4.0,
        horizon_seconds=3.0,
        bins_seconds=((0.0, 1.0), (1.0, 2.0), (2.0, 3.0)),
        track="P4-Core",
    )

    positive, _ = _enumerate_p4_cases(
        {"nerve_target_temporal_window": temporal},
        video,
        frame_rows,
        spec,
    )

    case = next(row for rows in positive.values() for row in rows if row["query"] == 12)
    assert case["target"] == 19
    assert case["delta_seconds"] == 1.75


@pytest.mark.legacy_contract
def test_p3_instances_include_only_frozen_positive_streams() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    result = build_brachial_qa(repo_root, template_filter="p3_s1")

    assert result["errors"] == []
    assert Counter(
        row["gold_event"]["status"] for row in result["p3_instances"]
    ) == {"present": 214}
    assert all(
        row["trigger_policy_id"] == "p3.brachial.no_needle_high_mask_area_onset"
        for row in result["p3_instances"]
    )


def test_overlay_choices_keep_reference_dimensions(tmp_path: Path) -> None:
    frame = tmp_path / "frame.png"
    target = tmp_path / "target.png"
    needle = tmp_path / "needle.png"
    Image.new("RGB", (80, 60), (90, 90, 90)).save(frame)
    target_image = Image.new("L", (80, 60), 0)
    ImageDraw.Draw(target_image).ellipse((28, 18, 52, 42), fill=255)
    target_image.save(target)
    needle_image = Image.new("L", (80, 60), 30)
    ImageDraw.Draw(needle_image).line((5, 50, 38, 31), fill=218, width=3)
    needle_image.save(needle)

    target_assets, target_answer, target_variants = generate_target_overlay_set(
        repo_root=tmp_path,
        overlay_set_id="target",
        frame_path=frame,
        target_mask_path=target,
        output_dir=tmp_path / "target",
        seed_key="target",
    )
    joint_assets, joint_answer, joint_variants = generate_joint_overlay_set(
        repo_root=tmp_path,
        overlay_set_id="joint",
        frame_path=frame,
        target_mask_path=target,
        needle_mask_path=needle,
        tip_xy=[38, 31],
        tail_xy=[5, 50],
        output_dir=tmp_path / "joint",
        seed_key="joint",
    )

    for assets, answer, variants in (
        (target_assets, target_answer, target_variants),
        (joint_assets, joint_answer, joint_variants),
    ):
        assert set(assets) == {"A", "B"}
        assert variants[answer] == "correct"
        assert {Image.open(tmp_path / relative).size for relative in assets.values()} == {(80, 60)}

    with Image.open(tmp_path / joint_assets[joint_answer]) as correct_joint:
        assert correct_joint.convert("RGB").getpixel((79, 59)) == (90, 90, 90)


@pytest.mark.legacy_contract
def test_p4_w3_generation_uses_two_same_video_candidates() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    result = build_brachial_qa(repo_root)
    w3_records = [
        row
        for row in result["records"]
        if row.get("protocol") == "P4" and row.get("forecast_step") == "W3"
    ]

    assert result["errors"] == []
    assert w3_records
    assert all(set(row["choice_assets"]) == {"A", "B"} for row in w3_records)
    p4_assets = [
        asset
        for asset in result["asset_index"]
        if asset.get("asset_type") == "future_target_frame_candidates"
    ]
    assert all(
        asset["negative_video_ids"] == [asset["video_id"]]
        and len(asset["negative_frame_indices"]) == 1
        for asset in p4_assets
    )
