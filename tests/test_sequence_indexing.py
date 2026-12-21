from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from usvqa.data.sequence_indexing import build_busv_index, build_thyroid_index


def _write_png(path: Path, size: tuple[int, int] = (8, 6)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=0).save(path)


def test_busv_index_uses_existing_images_without_copying(tmp_path: Path) -> None:
    root = tmp_path / "BUSV"
    sequence = root / "rawframes" / "benign" / "case1"
    _write_png(sequence / "000000.png")
    _write_png(sequence / "000002.png")
    annotation = {
        "videos": [{"id": 1, "name": "benign/case1"}],
        "images": [
            {"id": 10, "video_id": 1, "frame_id": 0, "file_name": "benign/case1/000000.png", "width": 8, "height": 6},
            {"id": 11, "video_id": 1, "frame_id": 2, "file_name": "benign/case1/000002.png", "width": 8, "height": 6},
        ],
        "annotations": [],
    }
    (root / "train.json").write_text(json.dumps(annotation), encoding="utf-8")
    output = root / "benchmark_v1.4"

    videos, frames, summary = build_busv_index(
        root,
        output,
        {
            "frame_root": "rawframes",
            "annotation_sources": [{"path": "train.json", "split": "train"}],
        },
    )

    assert len(videos) == 1
    assert videos[0]["num_frames"] == 2
    assert videos[0]["fps"] is None
    assert [row["frame_index"] for row in frames] == [0, 1]
    assert [row["source_frame_index"] for row in frames] == [0, 2]
    assert frames[0]["path"] == "../rawframes/benign/case1/000000.png"
    assert summary["images_copied"] == 0
    assert not (output / "frames").exists()


def test_thyroid_index_preserves_gapped_source_frame_numbers(tmp_path: Path) -> None:
    root = tmp_path / "Thyroid"
    for export_index, frame_num in ((0, 1), (1, 3)):
        name = f"{export_index:06d}_annot-129__frame-{frame_num}.png"
        _write_png(root / "exported" / "images" / name)
        _write_png(
            root
            / "exported"
            / "masks"
            / f"{name.removesuffix('.png')}_mask.png"
        )
    output = root / "benchmark_v1.4"

    videos, frames, summary = build_thyroid_index(
        root,
        output,
        {"image_root": "exported/images", "mask_root": "exported/masks"},
    )

    assert len(videos) == 1
    assert videos[0]["source_frames_contiguous"] is False
    assert [row["frame_index"] for row in frames] == [0, 1]
    assert [row["source_frame_index"] for row in frames] == [1, 3]
    assert frames[0]["path"].startswith("../exported/images/")
    assert summary["masks_verified"] == 2
    assert summary["images_copied"] == 0
