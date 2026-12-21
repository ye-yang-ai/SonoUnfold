from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "datasets" / "thyroid_cine_clip" / "build_evidence.py"
SPEC = importlib.util.spec_from_file_location("thyroid_evidence", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_max_area_reference_uses_earliest_frame_on_tie() -> None:
    rows = [
        {"frame_index": 7, "mask_area_pixels": 24},
        {"frame_index": 3, "mask_area_pixels": 24},
        {"frame_index": 1, "mask_area_pixels": 10},
    ]
    assert MODULE._max_area_reference(rows) == rows[1]
    assert MODULE._max_area_reference([{"frame_index": 0, "mask_area_pixels": 0}]) is None


def test_reference_validation_detects_wrong_frame(tmp_path: Path) -> None:
    frame_path = tmp_path / "frame.png"
    mask_path = tmp_path / "mask.png"
    frame_path.touch()
    mask_path.touch()
    video_id = "thyroid_cine_clip__test"
    segmentations = [
        {
            "evidence_id": f"{video_id}__segmentation__f{index:06d}",
            "video_id": video_id,
            "evidence_type": "lesion_segmentation",
            "frame_start": index,
            "frame_end": index,
            "annotation": {
                "mask_path": str(mask_path), "bbox": [0, 0, 1, 1],
                "area_pixels": area, "mask_area_pixels": area,
                "bbox_area_pixels": 1, "mask_fill_ratio": float(area),
            },
        }
        for index, area in enumerate((1, 1))
    ]
    reference = {
        "evidence_id": f"{video_id}__max_area_reference",
        "video_id": video_id,
        "evidence_type": "lesion_max_area_reference_frame",
        "frame_start": 1,
        "frame_end": 1,
        "annotation": {
            "frame_path": str(frame_path), "mask_path": str(mask_path),
            "mask_area_pixels": 1, "frames_compared": 2,
            "selection_policy_id": MODULE.REFERENCE_POLICY_ID,
        },
    }
    result = MODULE._validate_evidence(
        tmp_path, [{"video_id": video_id, "num_frames": 2, "width": 1, "height": 1}],
        [], [*segmentations, reference],
    )
    assert f"invalid_max_area_reference:{video_id}" in result["issues"]
