from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from usvqa.data.frame_extraction import (
    ProbeInfo,
    _replace_with_retry,
    _timestamps_for_count,
    main,
)


FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg tools are not installed")
def test_extracts_complete_frame_sequence_and_manifests(tmp_path: Path) -> None:
    dataset_root = tmp_path / "source dataset"
    source_dir = dataset_root / "videos"
    source_dir.mkdir(parents=True)
    source_video = source_dir / "tiny sample.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=5:duration=0.6",
            "-c:v",
            "ffv1",
            str(source_video),
        ],
        check=True,
    )

    config = {
        "video_extensions": [".mkv"],
        "datasets": {
            "synthetic": {
                "dataset_id": "synthetic",
                "root": str(dataset_root),
                "sources": [
                    {
                        "glob": "videos/*",
                        "namespace": "test",
                        "split": "test",
                    }
                ],
            }
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output_base = tmp_path / "output"

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--repo-root",
            str(tmp_path),
            "--output-base",
            str(output_base),
            "--dataset",
            "synthetic",
            "--workers",
            "1",
        ]
    )

    assert exit_code == 0
    output_root = output_base / "synthetic"
    frame_dir = output_root / "frames" / "synthetic__test__tiny_sample"
    assert [path.name for path in sorted(frame_dir.glob("*.png"))] == [
        "000000.png",
        "000001.png",
        "000002.png",
    ]
    assert not (output_root / ".tmp").exists()

    videos = _read_jsonl(output_root / "manifests" / "videos.jsonl")
    frames = _read_jsonl(output_root / "manifests" / "frame_index.jsonl")
    assert len(videos) == 1
    assert videos[0]["num_frames"] == 3
    assert videos[0]["width"] == 64
    assert videos[0]["height"] == 48
    assert videos[0]["source_path"] == "videos/tiny sample.mkv"
    assert [frame["frame_index"] for frame in frames] == [0, 1, 2]
    assert [frame["timestamp_sec"] for frame in frames] == [0.0, 0.2, 0.4]


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg tools are not installed")
def test_resume_skips_valid_output_without_rewriting_frames(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    source_dir = dataset_root / "videos"
    source_dir.mkdir(parents=True)
    source_video = source_dir / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=32x32:rate=2:duration=1",
            "-pix_fmt",
            "yuv420p",
            str(source_video),
        ],
        check=True,
    )
    config = {
        "datasets": {
            "synthetic": {
                "dataset_id": "synthetic",
                "root": str(dataset_root),
                "sources": [{"glob": "videos/*", "split": "test"}],
            }
        }
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output_base = tmp_path / "output"
    arguments = [
        "--config",
        str(config_path),
        "--repo-root",
        str(tmp_path),
        "--output-base",
        str(output_base),
        "--dataset",
        "synthetic",
        "--workers",
        "1",
    ]
    assert main(arguments) == 0
    frame = output_base / "synthetic" / "frames" / "synthetic__sample" / "000000.png"
    original_mtime = frame.stat().st_mtime_ns

    assert main([*arguments, "--resume"]) == 0
    assert frame.stat().st_mtime_ns == original_mtime
    log = _read_jsonl(output_base / "synthetic" / "logs" / "extraction_log.jsonl")
    assert log[0]["status"] == "skipped_valid"


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_atomic_move_retries_transient_windows_access_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "temporary"
    destination = tmp_path / "final"
    source.mkdir()
    real_replace = Path.replace
    attempts = 0

    def flaky_replace(path: Path, target: Path) -> Path:
        nonlocal attempts
        if path == source and attempts < 2:
            attempts += 1
            error = PermissionError(5, "Access is denied", str(path))
            error.winerror = 5
            raise error
        return real_replace(path, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr("usvqa.data.frame_extraction.time.sleep", lambda _: None)

    _replace_with_retry(
        source,
        destination,
        destination_must_not_exist=True,
    )

    assert attempts == 2
    assert destination.is_dir()
    assert not source.exists()


def test_non_monotonic_pts_falls_back_to_fps_timestamps() -> None:
    probe = ProbeInfo(
        codec="mpeg2video",
        width=640,
        height=480,
        fps=25.0,
        duration_sec=0.16,
        reported_num_frames=4,
        timestamps=[0.0, 0.04, 0.08, 0.02],
        timestamp_source="pts",
        source_pts_monotonic=False,
        timestamp_anomaly_count=1,
    )

    timestamps, source = _timestamps_for_count(probe, 4)

    assert timestamps == [0.0, 0.04, 0.08, 0.12]
    assert source == "derived_from_fps_non_monotonic_pts"
