#!/usr/bin/env python3
"""Materialize full and causal-prefix video variants for P1/P2.

The P2 boundary is defined in frame space, matching the benchmark policy:
``visible_end = floor(ratio * (num_frames - 1))``. Prefixes are decoded and
re-encoded instead of stream-copied so a keyframe cannot leak frames beyond the
boundary. The command is idempotent and writes one auditable manifest per
dataset.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "raw"
DEFAULT_MANIFEST_ROOT = REPO_ROOT / "data" / "manifests" / "p1_videos_v1"
RATIOS: tuple[tuple[str, float], ...] = (("prefix25", 0.25), ("prefix50", 0.50), ("prefix75", 0.75))


@dataclass(frozen=True)
class SourceVideo:
    dataset: str
    video_id: str
    source_path: Path
    source_manifest: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ffmpeg-threads", type=int, default=1)
    parser.add_argument("--crf", type=int, default=17)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--organize-full",
        action="store_true",
        help="Move existing flat canonical videos into videos/full and update P1 manifests.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected an object at {path}:{line_number}")
                rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _run(command: list[str]) -> str:
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode:
        rendered = " ".join(command)
        raise RuntimeError(f"Command failed ({completed.returncode}): {rendered}\n{completed.stderr.strip()}")
    return completed.stdout


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audio_stream_count(path: Path) -> int:
    output = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ]
    ).strip()
    return len(output.splitlines()) if output else 0


def _probe(path: Path) -> dict[str, Any]:
    payload = json.loads(
        _run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,nb_frames,nb_read_frames,duration:format=duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found: {path}")
    stream = streams[0]
    frame_count = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frame_count in (None, "N/A"):
        raise RuntimeError(f"Unable to determine frame count: {path}")
    return {
        "num_frames": int(frame_count),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": str(stream.get("avg_frame_rate") or ""),
        "duration_sec": float(stream.get("duration") or payload.get("format", {}).get("duration") or 0.0),
        "audio_streams": _audio_stream_count(path),
    }


def _visible_end(num_frames: int, ratio: float) -> int:
    if num_frames < 1:
        raise ValueError("A source video must contain at least one frame")
    return int(ratio * (num_frames - 1))


def _move_to_full(source: Path, full_path: Path, *, dry_run: bool) -> Path:
    full_path.parent.mkdir(parents=True, exist_ok=True)
    if source == full_path:
        return full_path
    if full_path.exists():
        if source.exists() and _sha256(source) != _sha256(full_path):
            raise FileExistsError(f"Conflicting full video paths: {source} and {full_path}")
        if source.exists() and not dry_run:
            source.unlink()
        return full_path
    if dry_run:
        return full_path
    shutil.move(str(source), str(full_path))
    return full_path


def _materialize_prefix(
    source: Path,
    destination: Path,
    end_frame: int,
    *,
    crf: int,
    preset: str,
    ffmpeg_threads: int,
    replace: bool,
    dry_run: bool,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not replace:
        probe = _probe(destination)
        if (
            probe["num_frames"] == end_frame + 1
            and probe["audio_streams"] == 0
            and probe["width"] % 2 == 0
            and probe["height"] % 2 == 0
        ):
            return probe
        # A prior interrupted/old-boundary build is replaced below.
    if dry_run:
        return {"num_frames": end_frame + 1}
    temporary = destination.with_name(f".{destination.stem}.{os.getpid()}.tmp.mp4")
    if temporary.exists():
        temporary.unlink()
    try:
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-threads",
                str(ffmpeg_threads),
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-vf",
                f"select='lte(n,{end_frame})',pad=ceil(iw/2)*2:ceil(ih/2)*2,setpts=PTS-STARTPTS",
                "-an",
                "-c:v",
                "libx264",
                "-bf",
                "0",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-vsync",
                "0",
                "-map_metadata",
                "-1",
                "-movflags",
                "+faststart",
                str(temporary),
            ]
        )
        probe = _probe(temporary)
        if probe["num_frames"] != end_frame + 1:
            raise RuntimeError(
                f"Generated prefix has {probe['num_frames']} frames, expected {end_frame + 1}: {destination}"
            )
        os.replace(temporary, destination)
        return probe
    finally:
        temporary.unlink(missing_ok=True)


def _load_sources(manifest_root: Path, data_root: Path, datasets: list[str] | None) -> dict[str, list[SourceVideo]]:
    selected = set(datasets or [])
    result: dict[str, list[SourceVideo]] = {}
    for manifest_path in sorted(manifest_root.glob("*/videos.jsonl")):
        dataset = manifest_path.parent.name
        if selected and dataset not in selected:
            continue
        rows = _read_jsonl(manifest_path)
        sources: list[SourceVideo] = []
        for row in rows:
            value = Path(str(row["output_path"]))
            source = value if value.is_absolute() else REPO_ROOT / value
            if not source.is_file():
                raise FileNotFoundError(f"Canonical video is missing: {source}")
            sources.append(SourceVideo(dataset, str(row["video_id"]), source, row))
        result[dataset] = sources
    if not result:
        raise ValueError("No matching p1_videos_v1 manifests found")
    return result


def _build_dataset(
    dataset: str,
    sources: list[SourceVideo],
    *,
    data_root: Path,
    manifest_root: Path,
    workers: int,
    crf: int,
    preset: str,
    ffmpeg_threads: int,
    replace: bool,
    dry_run: bool,
) -> None:
    dataset_root = data_root / dataset
    variants: list[dict[str, Any]] = []
    jobs: list[tuple[SourceVideo, str, float, int, Path, Path]] = []
    for source_spec in sources:
        source = source_spec.source_path
        full_path = dataset_root / "videos" / "full" / source.name
        if not source.is_file() and full_path.is_file():
            source = full_path
        if source_spec.source_path != full_path and source_spec.source_path.is_file():
            source = source_spec.source_path
        probe = _probe(source)
        source_hash = _sha256(source) if not dry_run else ""
        end_full = probe["num_frames"] - 1
        variants.append(
            {
                "schema_version": "usvqa.causal_video_variant.v1",
                "dataset": dataset,
                "video_id": source_spec.video_id,
                "variant": "full",
                "checkpoint_ratio": None,
                "source_video_id": source_spec.video_id,
                "source_num_frames": probe["num_frames"],
                "visible_frame_start": 0,
                "visible_frame_end": end_full,
                "num_frames": probe["num_frames"],
                "width": probe["width"],
                "height": probe["height"],
                "fps": probe["fps"],
                "duration_sec": probe["duration_sec"],
                "audio_streams": 0,
                "source_sha256": source_hash,
                "output_sha256": source_hash,
                "output_path": full_path.relative_to(REPO_ROOT).as_posix(),
            }
        )
        for variant, ratio in RATIOS:
            end_frame = _visible_end(probe["num_frames"], ratio)
            destination = dataset_root / "videos" / variant / source.name
            jobs.append((source_spec, variant, ratio, end_frame, source, destination))

    def run_job(job: tuple[SourceVideo, str, float, int, Path, Path]) -> dict[str, Any]:
        source_spec, variant, ratio, end_frame, source, destination = job
        probe = _materialize_prefix(
            source,
            destination,
            end_frame,
            crf=crf,
            preset=preset,
            ffmpeg_threads=ffmpeg_threads,
            replace=replace,
            dry_run=dry_run,
        )
        return {
            "schema_version": "usvqa.causal_video_variant.v1",
            "dataset": dataset,
            "video_id": source_spec.video_id,
            "variant": variant,
            "checkpoint_ratio": ratio,
            "source_video_id": source_spec.video_id,
            "source_num_frames": source_spec.source_manifest.get("num_frames"),
            "visible_frame_start": 0,
            "visible_frame_end": end_frame,
            "num_frames": probe["num_frames"],
            "width": probe.get("width"),
            "height": probe.get("height"),
            "fps": probe.get("fps"),
            "duration_sec": probe.get("duration_sec"),
            "audio_streams": probe.get("audio_streams", 0),
            "source_path": (dataset_root / "videos" / "full" / source.name).relative_to(REPO_ROOT).as_posix(),
            "source_sha256": _sha256(dataset_root / "videos" / "full" / source.name) if not dry_run else "",
            "output_sha256": _sha256(destination) if not dry_run else "",
            "output_path": destination.relative_to(REPO_ROOT).as_posix(),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for future in concurrent.futures.as_completed([executor.submit(run_job, job) for job in jobs]):
            variants.append(future.result())
            if not dry_run:
                print(f"{dataset}: {variants[-1]['variant']} {variants[-1]['video_id']}", flush=True)
    variants.sort(key=lambda row: (str(row["video_id"]), {"full": 0, "prefix25": 1, "prefix50": 2, "prefix75": 3}[str(row["variant"])]))
    _write_jsonl(manifest_root / dataset / "video_variants.jsonl", variants)


def _organize_manifests(
    sources_by_dataset: dict[str, list[SourceVideo]],
    *,
    data_root: Path,
    manifest_root: Path,
    dry_run: bool,
) -> None:
    for dataset, sources in sources_by_dataset.items():
        manifest_path = manifest_root / dataset / "videos.jsonl"
        rows = _read_jsonl(manifest_path)
        by_id = {str(row["video_id"]): row for row in rows}
        for source_spec in sources:
            source = source_spec.source_path
            full_path = data_root / dataset / "videos" / "full" / source.name
            _move_to_full(source, full_path, dry_run=dry_run)
            by_id[source_spec.video_id]["output_path"] = str(full_path)
        if not dry_run:
            _write_jsonl(manifest_path, [by_id[str(row["video_id"])] for row in rows])


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.ffmpeg_threads < 1:
        raise ValueError("--workers and --ffmpeg-threads must be positive")
    data_root = DEFAULT_DATA_ROOT
    manifest_root = DEFAULT_MANIFEST_ROOT
    sources_by_dataset = _load_sources(manifest_root, data_root, args.datasets)
    if args.limit is not None:
        sources_by_dataset = {
            dataset: sources[: args.limit] for dataset, sources in sources_by_dataset.items()
        }
    if args.organize_full:
        _organize_manifests(
            sources_by_dataset,
            data_root=data_root,
            manifest_root=manifest_root,
            dry_run=args.dry_run,
        )
        sources_by_dataset = _load_sources(manifest_root, data_root, args.datasets)
        if args.limit is not None:
            sources_by_dataset = {
                dataset: sources[: args.limit] for dataset, sources in sources_by_dataset.items()
            }
    for dataset, sources in sources_by_dataset.items():
        _build_dataset(
            dataset,
            sources,
            data_root=data_root,
            manifest_root=manifest_root,
            workers=args.workers,
            crf=args.crf,
            preset=args.preset,
            ffmpeg_threads=args.ffmpeg_threads,
            replace=args.replace,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
