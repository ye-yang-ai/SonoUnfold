#!/usr/bin/env python3
"""Build the frozen benchmark-v1.4 P1 video assets.

The P1 ID set is derived from the frozen bilingual QA candidates. Existing H.264
sources are remuxed, other video sources are transcoded, and frame-only datasets
are reconstructed at exactly 24 FPS. Every promoted output is decoded and
audited before it is added to the deterministic asset manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import threading
import uuid
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
QA_ROOT = REPO_ROOT / "data/annotations/benchmark_v1.4"
FRAME_MANIFEST_ROOT = REPO_ROOT / "data/manifests/frames_v1"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data/raw"
DEFAULT_MANIFEST_ROOT = REPO_ROOT / "data/manifests/p1_videos_v1"

FRAME_REBUILD_DATASETS = {"busv_breastvid", "thyroid_cine_clip"}
EXPECTED_DATASETS = {
    "brachial_plexus_us",
    "busv_breastvid",
    "covid_blues",
    "covidx_us",
    "maternal_fetal_iugc2024",
    "pocovid_pocus",
    "thyroid_cine_clip",
}

SCHEMA_VERSION = "usvqa.p1_video.v1"
BENCHMARK_VERSION = "1.4"


class FrameCountMismatch(RuntimeError):
    """Raised when an otherwise valid output does not match the canonical range."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ffmpeg-threads", type=int, default=2)
    parser.add_argument("--crf", type=int, default=17)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--dataset", action="append", dest="datasets")
    parser.add_argument("--video-id", action="append", dest="video_ids")
    parser.add_argument("--limit-per-dataset", type=int)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--replace-canonical-trim", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_lines(lines: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def run_checked(command: list[str]) -> str:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        rendered = " ".join(command)
        error = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Command failed ({result.returncode}): {rendered}\n{error}")
    return result.stdout


def tool_version(executable: str) -> str:
    return run_checked([executable, "-version"]).splitlines()[0]


def load_p1_ids() -> tuple[set[str], dict[str, str], dict[str, int]]:
    language_sets: dict[str, set[str]] = {}
    split_by_id: dict[str, str] = {}
    row_counts: dict[str, int] = {}
    for language in ("en", "zh"):
        path = QA_ROOT / f"qa.{language}.jsonl"
        ids: set[str] = set()
        p1_rows = 0
        for row in read_jsonl(path):
            if row.get("protocol") != "P1":
                continue
            video_id = row["video_id"]
            ids.add(video_id)
            p1_rows += 1
            if language == "en":
                split = row.get("split")
                previous = split_by_id.setdefault(video_id, split)
                if previous != split:
                    raise RuntimeError(f"Conflicting splits for {video_id}: {previous}, {split}")
        language_sets[language] = ids
        row_counts[language] = p1_rows
    if language_sets["en"] != language_sets["zh"]:
        only_en = sorted(language_sets["en"] - language_sets["zh"])[:10]
        only_zh = sorted(language_sets["zh"] - language_sets["en"])[:10]
        raise RuntimeError(f"Bilingual P1 ID mismatch: only_en={only_en}, only_zh={only_zh}")
    return language_sets["en"], split_by_id, row_counts


def load_inventory(
    selected_datasets: set[str] | None,
    selected_video_ids: set[str] | None,
    limit_per_dataset: int | None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, str], dict[str, int]]:
    p1_ids, split_by_id, row_counts = load_p1_ids()
    inventory: list[dict[str, Any]] = []
    seen: set[str] = set()
    all_dataset_dirs = sorted(path for path in FRAME_MANIFEST_ROOT.iterdir() if path.is_dir())
    for dataset_dir in all_dataset_dirs:
        dataset = dataset_dir.name
        if dataset not in EXPECTED_DATASETS:
            continue
        for row in read_jsonl(dataset_dir / "videos.jsonl"):
            video_id = row["video_id"]
            if video_id not in p1_ids:
                continue
            if video_id in seen:
                raise RuntimeError(f"Duplicate P1 inventory row: {video_id}")
            seen.add(video_id)
            item = dict(row)
            item["dataset"] = dataset
            item["benchmark_split"] = split_by_id[video_id]
            inventory.append(item)

    missing = p1_ids - seen
    if missing:
        raise RuntimeError(f"P1 IDs missing from frames_v1 inventory: {sorted(missing)[:20]}")
    if seen - p1_ids:
        raise RuntimeError("Internal selection error: inventory contains non-P1 IDs")

    inventory.sort(key=lambda row: (row["dataset"], row["video_id"]))
    if selected_datasets:
        unknown = selected_datasets - EXPECTED_DATASETS
        if unknown:
            raise RuntimeError(f"Unknown datasets: {sorted(unknown)}")
        inventory = [row for row in inventory if row["dataset"] in selected_datasets]
    if selected_video_ids:
        known_ids = {row["video_id"] for row in inventory}
        unknown_ids = selected_video_ids - known_ids
        if unknown_ids:
            raise RuntimeError(f"Requested video IDs are not in the selected P1 inventory: {sorted(unknown_ids)}")
        inventory = [row for row in inventory if row["video_id"] in selected_video_ids]
    if limit_per_dataset is not None:
        if limit_per_dataset < 1:
            raise RuntimeError("--limit-per-dataset must be positive")
        limited: list[dict[str, Any]] = []
        counts: Counter[str] = Counter()
        for row in inventory:
            dataset = row["dataset"]
            if counts[dataset] < limit_per_dataset:
                limited.append(row)
                counts[dataset] += 1
        inventory = limited

    frame_rows: dict[str, list[dict[str, Any]]] = {}
    rebuild_ids = {row["video_id"] for row in inventory if row["dataset"] in FRAME_REBUILD_DATASETS}
    for dataset in FRAME_REBUILD_DATASETS:
        dataset_ids = {row["video_id"] for row in inventory if row["dataset"] == dataset}
        if not dataset_ids:
            continue
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for frame in read_jsonl(FRAME_MANIFEST_ROOT / dataset / "frame_index.jsonl"):
            if frame["video_id"] in dataset_ids:
                grouped[frame["video_id"]].append(frame)
        for video_id in dataset_ids:
            rows = sorted(grouped.get(video_id, []), key=lambda row: row["frame_index"])
            frame_rows[video_id] = rows
    if rebuild_ids != set(frame_rows):
        raise RuntimeError(f"Missing frame indexes for: {sorted(rebuild_ids - set(frame_rows))}")
    return inventory, frame_rows, split_by_id, row_counts


def method_for(row: dict[str, Any]) -> str:
    if row["dataset"] in FRAME_REBUILD_DATASETS:
        return "rebuild_frames_24fps"
    if row.get("codec") == "h264":
        return "remux_h264"
    return "transcode_h264"


def validate_input(row: dict[str, Any], frames: list[dict[str, Any]] | None) -> None:
    expected_count = int(row["num_frames"])
    if row["dataset"] in FRAME_REBUILD_DATASETS:
        if frames is None or len(frames) != expected_count:
            raise RuntimeError(
                f"{row['video_id']}: frame count mismatch, expected {expected_count}, got {len(frames or [])}"
            )
        frame_dir = resolve_repo_path(row["frame_dir"])
        for expected_index, frame in enumerate(frames):
            frame_path = resolve_repo_path(frame["path"])
            expected_path = frame_dir / f"{expected_index:06d}.png"
            if frame["frame_index"] != expected_index or frame_path != expected_path:
                raise RuntimeError(
                    f"{row['video_id']}: non-canonical frame at index {expected_index}: {frame_path}"
                )
            if not frame_path.is_file():
                raise RuntimeError(f"{row['video_id']}: missing frame {frame_path}")
        return

    source = resolve_repo_path(row["source_path"])
    if not source.is_file():
        raise RuntimeError(f"{row['video_id']}: missing source video {source}")
    expected_sha = row.get("source_sha256")
    if expected_sha:
        actual_sha = sha256_file(source)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"{row['video_id']}: source SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )


def build_command(
    row: dict[str, Any],
    output: Path,
    method: str,
    ffmpeg_threads: int,
    preset: str,
    crf: int,
) -> list[str]:
    common = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if method == "remux_h264":
        return common + [
            "-i",
            str(resolve_repo_path(row["source_path"])),
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(output),
        ]
    if method == "rebuild_frames_24fps":
        inputs = [
            "-framerate",
            "24",
            "-start_number",
            "0",
            "-i",
            str(resolve_repo_path(row["frame_dir"]) / "%06d.png"),
            "-frames:v",
            str(row["num_frames"]),
        ]
    else:
        inputs = ["-i", str(resolve_repo_path(row["source_path"])), "-vsync", "0"]
        if method == "transcode_h264_canonical_trim":
            inputs += ["-frames:v", str(row["num_frames"])]
    video_filter = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    if method == "transcode_h264_canonical_trim":
        video_filter = f"setpts=PTS-STARTPTS,{video_filter}"
    encoder_options = [
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
    ]
    if method == "transcode_h264_canonical_trim":
        encoder_options += ["-bf", "0"]
    return common + inputs + [
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        video_filter,
    ] + encoder_options + [
        "-pix_fmt",
        "yuv420p",
        "-threads",
        str(ffmpeg_threads),
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(output),
    ]


def parse_rate(value: str | None) -> Fraction:
    if not value or value == "N/A" or value == "0/0":
        return Fraction(0, 1)
    return Fraction(value)


def muxed_frame_count(path: Path) -> int:
    output = run_checked(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,nb_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(output).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"Expected one source video stream in {path}, found {len(streams)}")
    # Prefer the container-declared packet/frame count. Some MP4/MOV edit lists
    # hide one boundary frame during decode, but a remux exposes that packet.
    value = streams[0].get("nb_frames")
    if not value or value == "N/A":
        value = streams[0].get("nb_read_frames")
    if not value or value == "N/A":
        raise RuntimeError(f"Could not determine source frame count for {path}")
    return int(value)


def decoded_frame_count(path: Path) -> int:
    output = run_checked(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,nb_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(output).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"Expected one video stream in {path}, found {len(streams)}")
    value = streams[0].get("nb_read_frames")
    if not value or value == "N/A":
        value = streams[0].get("nb_frames")
    if not value or value == "N/A":
        raise RuntimeError(f"Could not determine decoded frame count for {path}")
    return int(value)


def probe_and_audit(path: Path, row: dict[str, Any], method: str) -> dict[str, Any]:
    output = run_checked(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            (
                "format=format_name,duration,size:"
                "stream=index,codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,"
                "r_frame_rate,nb_frames,nb_read_frames,duration"
            ),
            "-of",
            "json",
            str(path),
        ]
    )
    probe = json.loads(output)
    streams = probe.get("streams", [])
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(video_streams) != 1:
        raise RuntimeError(f"{row['video_id']}: expected one video stream, found {len(video_streams)}")
    if audio_streams:
        raise RuntimeError(f"{row['video_id']}: output unexpectedly contains audio")
    video = video_streams[0]
    format_name = probe.get("format", {}).get("format_name", "")
    if "mp4" not in format_name:
        raise RuntimeError(f"{row['video_id']}: output is not an MP4 container ({format_name})")
    if video.get("codec_name") != "h264":
        raise RuntimeError(f"{row['video_id']}: output codec is {video.get('codec_name')}, expected h264")

    frame_value = video.get("nb_read_frames")
    if not frame_value or frame_value == "N/A":
        frame_value = video.get("nb_frames")
    if not frame_value or frame_value == "N/A":
        raise RuntimeError(f"{row['video_id']}: ffprobe did not report an output frame count")
    output_frames = int(frame_value)
    expected_frames = int(row["num_frames"])
    if output_frames != expected_frames:
        raise FrameCountMismatch(
            f"{row['video_id']}: output frame count {output_frames}, expected {expected_frames}"
        )

    input_width = int(row["width"])
    input_height = int(row["height"])
    if method == "remux_h264":
        expected_width, expected_height = input_width, input_height
    else:
        expected_width = input_width + input_width % 2
        expected_height = input_height + input_height % 2
    output_width = int(video["width"])
    output_height = int(video["height"])
    if (output_width, output_height) != (expected_width, expected_height):
        raise RuntimeError(
            f"{row['video_id']}: output dimensions {(output_width, output_height)}, "
            f"expected {(expected_width, expected_height)}"
        )

    avg_rate = parse_rate(video.get("avg_frame_rate"))
    if method == "rebuild_frames_24fps" and avg_rate != Fraction(24, 1):
        raise RuntimeError(f"{row['video_id']}: rebuilt FPS is {avg_rate}, expected 24")

    run_checked(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ]
    )
    duration_value = video.get("duration") or probe.get("format", {}).get("duration")
    return {
        "container": "mp4",
        "codec": video["codec_name"],
        "pixel_format": video.get("pix_fmt"),
        "width": output_width,
        "height": output_height,
        "fps": f"{avg_rate.numerator}/{avg_rate.denominator}",
        "fps_float": float(avg_rate),
        "num_frames": output_frames,
        "duration_sec": float(duration_value) if duration_value not in (None, "N/A") else None,
        "audio_streams": 0,
        "full_decode_ok": True,
    }


def make_manifest_row(
    row: dict[str, Any],
    output_path: Path,
    method: str,
    audit: dict[str, Any],
    output_sha: str,
    build_status: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "dataset": row["dataset"],
        "video_id": row["video_id"],
        "benchmark_split": row["benchmark_split"],
        "source_split": row.get("split"),
        "protocol": "P1",
        "output_path": str(output_path),
        "output_sha256": output_sha,
        "output_size_bytes": output_path.stat().st_size,
        "build_method": method,
        "build_status": build_status,
        "canonical_num_frames": int(row["num_frames"]),
        "canonical_width": int(row["width"]),
        "canonical_height": int(row["height"]),
        "source_path": row.get("source_path"),
        "source_sha256": row.get("source_sha256"),
        "source_codec": row.get("codec"),
        "source_container": Path(row["source_path"]).suffix.lower().lstrip("."),
        "source_frame_sequence_sha256": row.get("frame_sequence_sha256"),
    }
    result.update(audit)
    return result


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def summarize_inventory(inventory: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    total_frames = 0
    for row in inventory:
        method = method_for(row)
        by_dataset[row["dataset"]][method] += 1
        total_frames += int(row["num_frames"])
    return {
        "videos": len(inventory),
        "frames": total_frames,
        "datasets": {
            dataset: {"videos": sum(methods.values()), "methods": dict(sorted(methods.items()))}
            for dataset, methods in sorted(by_dataset.items())
        },
    }


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.ffmpeg_threads < 1:
        raise RuntimeError("--workers and --ffmpeg-threads must be positive")
    selected_datasets = set(args.datasets) if args.datasets else None
    selected_video_ids = set(args.video_ids) if args.video_ids else None
    inventory, frame_rows, _, p1_row_counts = load_inventory(
        selected_datasets, selected_video_ids, args.limit_per_dataset
    )
    if not inventory:
        raise RuntimeError("The selected P1 inventory is empty")

    summary = summarize_inventory(inventory)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2), flush=True)
    if args.dry_run:
        return 0

    ffmpeg_version = tool_version("ffmpeg")
    ffprobe_version = tool_version("ffprobe")
    stage_root = args.output_root / ".staging" / "p1_videos_v1"
    stage_root.mkdir(parents=True, exist_ok=True)
    progress_lock = threading.Lock()
    completed = 0
    total = len(inventory)

    def build_one(row: dict[str, Any]) -> dict[str, Any]:
        nonlocal completed
        video_id = row["video_id"]
        dataset = row["dataset"]
        method = method_for(row)
        effective_method = method
        output_dir = args.output_root / dataset / "videos" / "full"
        output_path = output_dir / f"{video_id}.mp4"
        dataset_stage = stage_root / dataset
        dataset_stage.mkdir(parents=True, exist_ok=True)
        frames = frame_rows.get(video_id)
        validate_input(row, frames)
        if method == "remux_h264" and output_path.exists():
            source_frames = muxed_frame_count(resolve_repo_path(row["source_path"]))
            if source_frames != int(row["num_frames"]):
                classify_path = dataset_stage / f"{video_id}.{uuid.uuid4().hex}.classify.mp4"
                try:
                    run_checked(
                        build_command(
                            row,
                            classify_path,
                            "remux_h264",
                            args.ffmpeg_threads,
                            args.preset,
                            args.crf,
                        )
                    )
                    if decoded_frame_count(classify_path) != int(row["num_frames"]):
                        effective_method = "transcode_h264_canonical_trim"
                finally:
                    if classify_path.exists():
                        classify_path.unlink()

        should_replace = args.replace or (
            args.replace_canonical_trim
            and effective_method == "transcode_h264_canonical_trim"
        )
        build_status = "rebuilt" if output_path.exists() and should_replace else "built"
        if output_path.exists() and not should_replace:
            audit = probe_and_audit(output_path, row, effective_method)
            output_sha = sha256_file(output_path)
            build_status = "reused_verified"
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            stage_path = dataset_stage / f"{video_id}.{uuid.uuid4().hex}.mp4"
            try:
                command = build_command(
                    row,
                    stage_path,
                    effective_method,
                    args.ffmpeg_threads,
                    args.preset,
                    args.crf,
                )
                run_checked(command)
                try:
                    audit = probe_and_audit(stage_path, row, effective_method)
                except FrameCountMismatch:
                    if effective_method != "remux_h264":
                        raise
                    stage_path.unlink()
                    effective_method = "transcode_h264_canonical_trim"
                    command = build_command(
                        row,
                        stage_path,
                        effective_method,
                        args.ffmpeg_threads,
                        args.preset,
                        args.crf,
                    )
                    run_checked(command)
                    audit = probe_and_audit(stage_path, row, effective_method)
                output_sha = sha256_file(stage_path)
                os.replace(stage_path, output_path)
            except Exception:
                if stage_path.exists():
                    stage_path.unlink()
                raise

        manifest_row = make_manifest_row(
            row, output_path, effective_method, audit, output_sha, build_status
        )
        with progress_lock:
            completed += 1
            print(
                f"[{completed}/{total}] {dataset}/{video_id}: {effective_method}, {build_status}, "
                f"{manifest_row['num_frames']} frames",
                flush=True,
            )
        return manifest_row

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_row = {executor.submit(build_one, row): row for row in inventory}
        for future in concurrent.futures.as_completed(future_to_row):
            row = future_to_row[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                message = f"{row['dataset']}/{row['video_id']}: {exc}"
                failures.append(message)
                print(f"ERROR: {message}", file=sys.stderr, flush=True)

    if failures:
        print(f"Build failed for {len(failures)} video(s); manifests were not published.", file=sys.stderr)
        return 1

    rows.sort(key=lambda row: (row["dataset"], row["video_id"]))
    rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_dataset[row["dataset"]].append(row)
    for dataset, dataset_rows in sorted(rows_by_dataset.items()):
        atomic_write_jsonl(args.manifest_root / dataset / "videos.jsonl", dataset_rows)

    output_fingerprint = sha256_lines(
        f"{row['dataset']}\t{row['video_id']}\t{row['output_sha256']}" for row in rows
    )
    source_qa = {
        language: {
            "path": str(QA_ROOT / f"qa.{language}.jsonl"),
            "sha256": sha256_file(QA_ROOT / f"qa.{language}.jsonl"),
            "p1_qa_rows": p1_row_counts[language],
        }
        for language in ("en", "zh")
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "status": "complete",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "output_root": str(args.output_root),
        "manifest_root": str(args.manifest_root),
        "ffmpeg_version": ffmpeg_version,
        "ffprobe_version": ffprobe_version,
        "encoding": {
            "codec": "h264",
            "pixel_format": "yuv420p",
            "preset": args.preset,
            "crf": args.crf,
            "audio": "removed",
            "frame_rebuild_fps": 24,
            "canonical_trim_b_frames": 0,
        },
        "selection": summary,
        "source_qa": source_qa,
        "build_methods": dict(sorted(Counter(row["build_method"] for row in rows).items())),
        "build_statuses": dict(sorted(Counter(row["build_status"] for row in rows).items())),
        "output_size_bytes": sum(row["output_size_bytes"] for row in rows),
        "output_fingerprint_sha256": output_fingerprint,
        "audits": {
            "mp4_container": True,
            "h264_codec": True,
            "no_audio": True,
            "canonical_frame_count": True,
            "canonical_dimensions_with_even_padding": True,
            "full_decode": True,
            "frame_rebuild_exactly_24fps": True,
        },
    }
    atomic_write_json(args.manifest_root / "build_report.json", report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
