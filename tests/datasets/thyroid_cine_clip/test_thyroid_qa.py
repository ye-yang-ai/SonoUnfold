from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from usvqa.datasets.thyroid_cine_clip.overlays import generate_lesion_overlay_set
from usvqa.datasets.thyroid_cine_clip.qa import (
    DEFAULT_P4_ASSET_ROOT,
    _five_region_answer,
    assign_splits,
    derive_p4_max_area_target,
    derive_p1_representative_interval_phase_action,
    derive_p1_coverage_gold,
    derive_p2_readiness_gold,
    derive_p3_peak_refresh_gold,
    derive_p3_support_gold,
)


def _profile() -> dict:
    return {
        "profile_id": "test",
        "split_policy": {
            "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
            "seed": 20260921,
        },
    }


def _gold_policy() -> dict:
    return {
        "p1_high_information_area_ratio": 0.8,
        "p1_high_coverage_min": 0.5,
        "p1_high_longest_run_min": 0.25,
        "p1_partial_coverage_min": 0.2,
        "p1_partial_longest_run_min": 0.1,
        "p2_ready_prefix_peak_ratio_min": 0.9,
        "p2_low_prefix_peak_ratio_max_exclusive": 0.7,
        "p3_stable_prefix_peak_ratio_min": 0.95,
        "p3_stable_run_min_frames": 3,
        "p3_limited_run_frames": 2,
        "p3_peak_refresh_large_ratio_min": 1.05,
        "p3_peak_refresh_small_ratio_min": 1.01,
    }


def test_split_reassignment_is_rejected() -> None:
    videos = [{"video_id": f"v{index:02d}"} for index in range(20)]
    grouped = {
        video["video_id"]: {
            "acquisition_view_label": [
                {
                    "annotation": {
                        "plane": "transverse" if index < 10 else "longitudinal",
                        "side": "right" if index % 2 else "left",
                    }
                }
            ]
        }
        for index, video in enumerate(videos)
    }
    with pytest.raises(ValueError, match="forbids split reassignment"):
        assign_splits(videos, grouped, _profile())


def test_five_region_answer_uses_inclusive_center_then_midlines() -> None:
    policy = {
        "center_x_normalized": [0.4, 0.6],
        "center_y_normalized": [0.4, 0.6],
    }
    video = {"width": 100, "height": 100}
    center = {"annotation": {"centroid_xy": [50, 50]}}
    upper_left = {"annotation": {"centroid_xy": [20, 20]}}
    boundary = {"annotation": {"centroid_xy": [40, 20]}}
    assert _five_region_answer(center, video, policy)[0] == "E"
    assert _five_region_answer(upper_left, video, policy)[0] == "A"
    assert _five_region_answer(boundary, video, policy)[0] == "A"


def test_overlay_generation_is_deterministic_and_distinct(tmp_path: Path) -> None:
    frame = tmp_path / "frame.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (100, 80), (80, 80, 80)).save(frame)
    mask_image = Image.new("L", (100, 80), 0)
    ImageDraw.Draw(mask_image).ellipse((30, 20, 70, 60), fill=255)
    mask_image.save(mask)

    first = generate_lesion_overlay_set(
        repo_root=tmp_path,
        overlay_set_id="set1",
        frame_path=frame,
        mask_path=mask,
        output_dir=tmp_path / "set1",
        seed_key="stable",
    )
    second = generate_lesion_overlay_set(
        repo_root=tmp_path,
        overlay_set_id="set2",
        frame_path=frame,
        mask_path=mask,
        output_dir=tmp_path / "set2",
        seed_key="stable",
    )
    assert first[1:] == second[1:]
    first_hashes = {
        hashlib.sha256((tmp_path / path).read_bytes()).hexdigest()
        for path in first[0].values()
    }
    second_hashes = {
        hashlib.sha256((tmp_path / path).read_bytes()).hexdigest()
        for path in second[0].values()
    }
    assert len(first_hashes) == 2
    assert first_hashes == second_hashes
    assert first[2][first[1]] == "correct"
    assert all(value <= 0.85 for key, value in first[3].items() if key != first[1])


def test_automatic_area_rules_use_exact_threshold_boundaries() -> None:
    policy = _gold_policy()
    assert derive_p1_coverage_gold([80, 80, 80, 80, 100, 10], policy)[0] == "A"
    assert derive_p1_coverage_gold([10, 10, 80, 80, 80, 10, 10, 10, 10, 100], policy)[0] == "B"
    assert derive_p1_coverage_gold([10, 10, 10, 10, 10, 100], policy)[0] == "C"

    areas = [100, 60, 70, 90]
    ready, ready_derivation = derive_p2_readiness_gold(areas, 3, policy)
    assert ready == "A"
    assert ready_derivation["prefix_peak_frame"] == 0
    assert derive_p2_readiness_gold(areas, 1, policy)[0] == "B"
    assert derive_p2_readiness_gold(areas, 2, policy)[0] == "C"

    assert derive_p3_support_gold([80, 96, 97, 100], 3, policy)[0] == "A"
    assert derive_p3_support_gold([80, 90, 96, 100], 3, policy)[0] == "C"
    assert derive_p3_support_gold([80, 90, 94, 100], 3, policy)[0] == "B"

    assert derive_p3_peak_refresh_gold([100, 105], 1, policy)[0] == "A"
    assert derive_p3_peak_refresh_gold([100, 103], 1, policy)[0] == "B"
    assert derive_p3_peak_refresh_gold([100, 101], 1, policy)[0] == "B"
    assert derive_p3_peak_refresh_gold([1000, 1009], 1, policy)[0] == "C"
    assert derive_p3_peak_refresh_gold([100], 0, policy)[0] == "D"


def test_p4_target_is_earliest_global_maximum_mask_area_frame() -> None:
    assert derive_p4_max_area_target([2, 7, 7, 5]) == 1
    assert derive_p4_max_area_target([0, 0]) is None
    assert derive_p4_max_area_target([]) is None


def test_p1_representative_interval_phase_uses_interval_midpoint() -> None:
    answer, derivation = derive_p1_representative_interval_phase_action(
        [10, 90, 100, 95, 20, 10]
    )
    assert answer == "B"
    assert derivation["event_start_frame"] == 1
    assert derivation["event_end_frame"] == 3
    assert derivation["interval_midpoint_frame"] == 2
    assert derivation["phase"] == "middle"

    assert derive_p1_representative_interval_phase_action([100, 90, 10, 10])[0] == "A"
    assert derive_p1_representative_interval_phase_action([10, 10, 10, 100])[0] == "C"


def test_p4_assets_use_the_common_future_candidates_root() -> None:
    assert DEFAULT_P4_ASSET_ROOT.as_posix().endswith(
        "thyroid_cine_clip/assets/P1_P2_P4/P4_future_candidates"
    )
