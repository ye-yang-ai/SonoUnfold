from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from usvqa.data.iugc_evidence import build_iugc_evidence, write_jsonl


def _write_png(path: Path, size: tuple[int, int] = (8, 6)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=0).save(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_source_manifest(root: Path, paths: list[Path]) -> None:
    source_root = root / "data" / "sources" / "maternal_fetal_iugc2024"
    files = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": _sha256(path),
        }
        for path in paths
    ]
    (source_root / "source_manifest.json").write_text(
        json.dumps({"dataset": "maternal_fetal_iugc2024", "files": files}),
        encoding="utf-8",
    )


def _build_fixture(root: Path) -> None:
    source_root = root / "data" / "sources" / "maternal_fetal_iugc2024"
    source_root.mkdir(parents=True, exist_ok=True)
    readme = source_root / "README_EN.md"
    readme.write_text("IUGC2024 labor ultrasound standard-plane acquisition and HSD/AOP measurement.\n", encoding="utf-8")

    video_id = "maternal_fetal_iugc2024__test__case001"
    frame_dir = root / "data" / "raw" / "maternal_fetal_iugc2024" / "frames" / video_id
    mask_dir = root / "data" / "raw" / "maternal_fetal_iugc2024" / "masks" / video_id
    for index in range(3):
        _write_png(frame_dir / f"{index:06d}.png")
    _write_png(mask_dir / "000001.png")

    manifest_dir = root / "data" / "manifests" / "frames_v1" / "maternal_fetal_iugc2024"
    video = {
        "video_id": video_id,
        "dataset": "maternal_fetal_iugc2024",
        "split": "test",
        "frame_dir": f"data/raw/maternal_fetal_iugc2024/frames/{video_id}",
        "num_frames": 3,
        "width": 8,
        "height": 6,
        "fps": 24.0,
        "source_path": "upstream/test/videos/case001.avi",
    }
    write_jsonl(manifest_dir / "videos.jsonl", [video])
    write_jsonl(
        manifest_dir / "frame_index.jsonl",
        [
            {
                "video_id": video_id,
                "frame_index": index,
                "source_frame_index": index,
                "timestamp_sec": index / 24,
                "path": f"data/raw/maternal_fetal_iugc2024/frames/{video_id}/{index:06d}.png",
            }
            for index in range(3)
        ],
    )

    split_root = source_root / "test"
    split_root.mkdir(parents=True, exist_ok=True)
    info_path = split_root / "test_info.csv"
    info_path.write_text(
        "filename,SP_count,NSP_count,frame_count,labeled_frame_count,labeled_frame_index,SP_index,NSP_index\n"
        'case001.avi,2,1,3,1,1,"[0, 1]","[2]"\n',
        encoding="utf-8",
    )
    class_path = split_root / "cls_label.csv"
    class_path.write_text(
        "filename,frame_count,pos_index,neg_index\ncase001.avi,3,\"[0, 1]\",\"[2]\"\n",
        encoding="utf-8",
    )
    seg_info_path = split_root / "seg_info.csv"
    seg_info_path.write_text(
        "filename,frame_count,labeled_frame_count,labeled_frame_index\ncase001.avi,3,1,1\n",
        encoding="utf-8",
    )
    landmarks_path = split_root / "landmarks.json"
    landmarks_path.write_text(
        json.dumps({"case001_1.png": {"hsd": 12.0, "aop": 30.0}}),
        encoding="utf-8",
    )
    _write_source_manifest(root, [readme, info_path, class_path, seg_info_path, landmarks_path])


def test_iugc_evidence_dry_run_builds_plane_mask_and_measurement(tmp_path: Path) -> None:
    _build_fixture(tmp_path)
    result = build_iugc_evidence(tmp_path)

    assert not result.errors
    assert result.counts["standard_plane_interval"] == 1
    assert result.counts["non_standard_plane_interval"] == 1
    assert result.counts["standard_plane_frame"] == 2
    assert result.counts["non_standard_plane_frame"] == 1
    assert result.counts["labeled_frame"] == 1
    assert result.counts["segmentation"] == 1
    assert result.counts["fetal_head_measurement"] == 1
    assert result.counts["video_level_classification"] == 1
    context = next(row for row in result.evidence if row["evidence_type"] == "video_level_classification")
    assert context["annotation"]["scope"] == "dataset"
    assert context["source"]["file"].startswith("data/sources/maternal_fetal_iugc2024/")
    assert all(row["video_id"] == "maternal_fetal_iugc2024__test__case001" for row in result.evidence)
