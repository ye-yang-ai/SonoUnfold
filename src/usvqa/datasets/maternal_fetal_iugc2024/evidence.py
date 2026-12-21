"""Build provenance-rich evidence records for the IUGC dataset."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from usvqa.paths import repository_path


DATASET_ID = "maternal_fetal_iugc2024"
SOURCES_RELATIVE_PATH = Path("data/sources/maternal_fetal_iugc2024")
DEFAULT_MANIFEST_RELATIVE_PATH = Path(
    "data/manifests/frames_v1/maternal_fetal_iugc2024"
)
DEFAULT_OUTPUT_RELATIVE_PATH = Path(
    "data/annotations/benchmark_v1.4/_build_artifacts/maternal_fetal_iugc2024/evidence.jsonl"
)
DEFAULT_REPORT_RELATIVE_PATH = Path(
    "data/manifests/frames_v1/maternal_fetal_iugc2024/runs/evidence_dry_run.json"
)
DEFAULT_ERRORS_RELATIVE_PATH = Path(
    "data/manifests/frames_v1/maternal_fetal_iugc2024/runs/evidence_mapping_errors.jsonl"
)
DATASET_CONTEXT_SOURCE_RELATIVE_PATH = Path(
    "data/sources/maternal_fetal_iugc2024/README_EN.md"
)

SPLIT_SOURCE_ROOTS = {
    "train": Path("train"),
    "val": Path("val"),
    "test": Path("test"),
}


@dataclass
class EvidenceBuildResult:
    evidence: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    source_manifest_sha256: str | None = None
    source_file_hashes: dict[str, str] = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record is not an object at {path}:{line_number}")
            rows.append(value)
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "gb18030"):
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return []


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def _source_path(repo_root: Path, relative_path: str) -> Path:
    return repository_path(repo_root, relative_path).resolve()


def _video_source_path(video: dict[str, Any]) -> str:
    source_path = str(video["source_path"])
    return source_path.replace("\\", "/")


def _source_filename(video: dict[str, Any]) -> str:
    return Path(_video_source_path(video)).name


def _source_stem(video: dict[str, Any]) -> str:
    return Path(_source_filename(video)).stem


def _parse_int(value: Any) -> int | None:
    if value is None or str(value).strip().casefold() in {"", "null", "none", "nan"}:
        return None
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _parse_frame_list(value: Any) -> list[int] | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"none", "null"}:
        return None
    if text.casefold() == "all":
        return None
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = [part.strip() for part in text.strip("[]").split(",") if part.strip()]
    if not isinstance(parsed, (list, tuple)):
        return None
    values: list[int] = []
    for item in parsed:
        try:
            values.append(int(item))
        except (TypeError, ValueError):
            return None
    return sorted(set(values))


def _contiguous_runs(indices: Iterable[int]) -> list[tuple[int, int]]:
    ordered = sorted(set(indices))
    if not ordered:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for current in ordered[1:]:
        if current != previous + 1:
            runs.append((start, previous))
            start = current
        previous = current
    runs.append((start, previous))
    return runs


def _slug_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_") or "unnamed"


def _frame_suffix(start: int, end: int | None = None) -> str:
    return f"f{start}" if end is None or end == start else f"f{start}_f{end}"


def _issue(
    result: EvidenceBuildResult,
    message: str,
    *,
    video_id: str | None = None,
    severity: str = "error",
    **details: Any,
) -> None:
    record: dict[str, Any] = {"message": message, **details}
    if video_id is not None:
        record["video_id"] = video_id
    if severity == "warning":
        result.warnings.append(record)
    else:
        result.errors.append(record)


def _source_record(file: str, selector: str, **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"file": file, "selector": selector}
    record.update(extra)
    return record


def _append_evidence(result: EvidenceBuildResult, record: dict[str, Any]) -> None:
    result.evidence.append(record)
    evidence_type = str(record["evidence_type"])
    result.counts[evidence_type] = result.counts.get(evidence_type, 0) + 1


def _load_split_sources(
    repo_root: Path,
    source_root: Path,
    split: str,
) -> dict[str, Any]:
    split_root = source_root / SPLIT_SOURCE_ROOTS[split]
    info_name = {"train": "train_info.csv", "val": "val_info.csv", "test": "test_info.csv"}[split]
    class_name = "class_label.csv" if split == "train" else "cls_label.csv"
    info_path = split_root / info_name
    class_path = split_root / class_name
    seg_info_path = split_root / "seg_info.csv"
    landmarks_path = split_root / "landmarks.json"
    return {
        "root": split_root,
        "info_path": info_path,
        "info": {row.get("filename", ""): row for row in _read_csv(info_path)}
        if info_path.is_file()
        else {},
        "class_path": class_path,
        "class": {row.get("filename", ""): row for row in _read_csv(class_path)}
        if class_path.is_file()
        else {},
        "seg_info_path": seg_info_path,
        "seg_info": {row.get("filename", ""): row for row in _read_csv(seg_info_path)}
        if seg_info_path.is_file()
        else {},
        "landmarks_path": landmarks_path,
        "landmarks": _read_json(landmarks_path) if landmarks_path.is_file() else {},
        "repo_root": repo_root,
    }


def _verify_source_manifest(repo_root: Path) -> tuple[str, dict[str, str]]:
    manifest_path = repo_root / SOURCES_RELATIVE_PATH / "source_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"IUGC source manifest is missing: {manifest_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("dataset") != DATASET_ID:
        raise ValueError(f"Unexpected dataset in source manifest: {manifest_path}")
    hashes: dict[str, str] = {}
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError(f"Source manifest has no files list: {manifest_path}")
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError(f"Source manifest has an invalid file entry: {manifest_path}")
        relative_path = entry.get("path")
        expected_hash = entry.get("sha256")
        if not isinstance(relative_path, str) or not isinstance(expected_hash, str):
            raise ValueError(f"Source manifest entry is missing path or sha256: {manifest_path}")
        source_path = _source_path(repo_root, relative_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"IUGC source metadata is missing: {source_path}")
        actual_hash = _sha256(source_path)
        if actual_hash != expected_hash:
            raise ValueError(f"IUGC source metadata hash mismatch: {source_path}")
        hashes[relative_path] = actual_hash
    return _sha256(manifest_path), hashes


def _resolve_train_segmentation_video(
    video_rows: list[dict[str, Any]],
    seg_stem: str,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for video in video_rows:
        stem = _source_stem(video)
        if stem == seg_stem or stem.startswith(f"{seg_stem}__"):
            matches.append(video)
    return matches


def _resolve_source_row(
    video: dict[str, Any],
    rows: dict[str, dict[str, str]],
) -> dict[str, str] | None:
    """Resolve source rows when train filenames use a duplicated suffix."""
    filename = _source_filename(video)
    exact = rows.get(filename)
    if exact is not None:
        return exact
    source_stem = _source_stem(video)
    matches = [
        row
        for row_filename, row in rows.items()
        if (
            source_stem == Path(row_filename).stem
            or source_stem.startswith(f"{Path(row_filename).stem}__")
            or _slug_id(source_stem) == _slug_id(Path(row_filename).stem)
            or _slug_id(source_stem).startswith(f"{_slug_id(Path(row_filename).stem)}_")
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _canonical_mask_path(repo_root: Path, video_id: str, frame_index: int) -> str:
    path = repo_root / "data" / "raw" / DATASET_ID / "masks" / video_id / f"{frame_index:06d}.png"
    return _relative_path(path, repo_root)


def _target_frame_exists(repo_root: Path, video_id: str, frame_index: int) -> bool:
    path = repo_root / "data" / "raw" / DATASET_ID / "frames" / video_id / f"{frame_index:06d}.png"
    return path.is_file()


def _validate_frame_range(
    result: EvidenceBuildResult,
    video: dict[str, Any],
    frame_start: int | None,
    frame_end: int | None,
) -> bool:
    if frame_start is None and frame_end is None:
        return True
    if frame_start is None or frame_end is None or frame_start > frame_end:
        _issue(result, "Invalid evidence frame range", video_id=video["video_id"], frame_start=frame_start, frame_end=frame_end)
        return False
    num_frames = _parse_int(video.get("num_frames"))
    if num_frames is None or frame_start < 0 or frame_end >= num_frames:
        _issue(result, "Evidence frame range is outside the video", video_id=video["video_id"], frame_start=frame_start, frame_end=frame_end, num_frames=num_frames)
        return False
    return True


def _build_video_level_evidence(
    result: EvidenceBuildResult,
    video: dict[str, Any],
    sources: dict[str, Any],
) -> None:
    if video["split"] != "train":
        evidence_id = f"{_slug_id(video['video_id'])}__video_level_classification"
        _append_evidence(result, {
            "evidence_id": evidence_id,
            "video_id": video["video_id"],
            "evidence_type": "video_level_classification",
            "frame_start": None,
            "frame_end": None,
            "label": "positive",
            "annotation": {
                "pos": True,
                "scope": "dataset",
                "context": "labor ultrasound standard-plane acquisition and HSD/AOP measurement",
            },
            "source": _source_record(
                DATASET_CONTEXT_SOURCE_RELATIVE_PATH.as_posix(),
                "dataset_scope=all_videos",
            ),
        })
        return
    filename = _source_filename(video)
    row = _resolve_source_row(video, sources["info"])
    if row is None:
        row = _resolve_source_row(video, sources["class"])
    if row is None:
        _issue(result, "Video is missing from train label sources", video_id=video["video_id"], source_file=_relative_path(sources["info_path"], sources["repo_root"]))
        return
    value = str(row.get("pos", "")).strip().casefold()
    source_path = sources["info_path"]
    selector_column = "pos"
    if value not in {"true", "false"}:
        pos_indices = _parse_frame_list(row.get("pos_index"))
        neg_indices = _parse_frame_list(row.get("neg_index"))
        if str(row.get("pos_index", "")).strip().casefold() == "all":
            value = "true"
        elif str(row.get("neg_index", "")).strip().casefold() == "all":
            value = "false"
        elif pos_indices and not neg_indices:
            value = "true"
        elif neg_indices and not pos_indices:
            value = "false"
        source_path = sources["class_path"]
        selector_column = "pos_index/neg_index"
    if value in {"", "null", "none"}:
        return
    if value not in {"true", "false"}:
        _issue(result, "Unexpected train label value", video_id=video["video_id"], value=row.get("pos", row.get("pos_index")))
        return
    label = "positive" if value == "true" else "negative"
    evidence_id = f"{_slug_id(video['video_id'])}__video_level_standard_plane_classification"
    _append_evidence(result, {
        "evidence_id": evidence_id,
        "video_id": video["video_id"],
        "evidence_type": "video_level_standard_plane_classification",
        "frame_start": None,
        "frame_end": None,
        "label": label,
        "annotation": {
            "pos": value == "true",
            "scope": "entire_video",
            "classification_target": "uniform_standard_plane",
            "temporal_resolution": "video_uniform",
        },
        "source": _source_record(
            _relative_path(source_path, sources["repo_root"]),
            f"filename={filename}; column={selector_column}",
        ),
    })
    # Keep protocol context separate from the train plane label.  The former
    # answers S1; the latter is used to derive a uniform plane-status fact.
    _append_evidence(result, {
        "evidence_id": f"{_slug_id(video['video_id'])}__video_level_classification",
        "video_id": video["video_id"],
        "evidence_type": "video_level_classification",
        "frame_start": None,
        "frame_end": None,
        "label": "positive",
        "annotation": {
            "pos": True,
            "scope": "dataset",
            "context": "labor ultrasound standard-plane acquisition and HSD/AOP measurement",
        },
        "source": _source_record(
            DATASET_CONTEXT_SOURCE_RELATIVE_PATH.as_posix(),
            "dataset_scope=all_videos",
        ),
    })

    num_frames = _parse_int(video.get("num_frames"))
    if num_frames and num_frames > 0:
        uniform_type = "standard_plane_interval" if value == "true" else "non_standard_plane_interval"
        uniform_label = "standard_plane" if value == "true" else "non_standard_plane"
        _append_evidence(result, {
            "evidence_id": f"{_slug_id(video['video_id'])}__{uniform_type}__f0_f{num_frames - 1}__uniform",
            "video_id": video["video_id"],
            "evidence_type": uniform_type,
            "frame_start": 0,
            "frame_end": num_frames - 1,
            "label": uniform_label,
            "annotation": {
                "source_frame_indices": [],
                "derived_from": evidence_id,
                "temporal_resolution": "video_uniform",
                "uniform": True,
            },
            "source": _source_record(
                _relative_path(source_path, sources["repo_root"]),
                f"filename={filename}; column={selector_column}; derivation=uniform_video_label",
            ),
        })


def _build_plane_and_labeled_evidence(
    result: EvidenceBuildResult,
    video: dict[str, Any],
    sources: dict[str, Any],
) -> None:
    if video["split"] == "train":
        return
    filename = _source_filename(video)
    row = sources["info"].get(filename)
    if row is None:
        _issue(result, "Video is missing from split info CSV", video_id=video["video_id"], source_file=_relative_path(sources["info_path"], sources["repo_root"]))
        return
    source_file = _relative_path(sources["info_path"], sources["repo_root"])
    for column, label, evidence_type in (
        ("SP_index", "standard_plane", "standard_plane_interval"),
        ("NSP_index", "non_standard_plane", "non_standard_plane_interval"),
    ):
        indices = _parse_frame_list(row.get(column))
        if indices is None:
            continue
        for start, end in _contiguous_runs(indices):
            if not _validate_frame_range(result, video, start, end):
                continue
            _append_evidence(result, {
                "evidence_id": f"{_slug_id(video['video_id'])}__{evidence_type}__{_frame_suffix(start, end)}",
                "video_id": video["video_id"],
                "evidence_type": evidence_type,
                "frame_start": start,
                "frame_end": end,
                "label": label,
                "annotation": {"source_frame_indices": indices},
                "source": _source_record(source_file, f"filename={filename}; column={column}"),
            })
        frame_evidence_type = evidence_type.removesuffix("_interval") + "_frame"
        for frame_index in indices:
            _append_evidence(result, {
                "evidence_id": f"{_slug_id(video['video_id'])}__{frame_evidence_type}__{_frame_suffix(frame_index)}",
                "video_id": video["video_id"],
                "evidence_type": frame_evidence_type,
                "frame_start": frame_index,
                "frame_end": frame_index,
                "label": label,
                "annotation": {
                    "source_frame_index": frame_index,
                    "derived_from_column": column,
                },
                "source": _source_record(
                    source_file,
                    f"filename={filename}; column={column}; frame_index={frame_index}",
                ),
            })
    labeled_frame = _parse_int(row.get("labeled_frame_index"))
    if labeled_frame is not None and _validate_frame_range(result, video, labeled_frame, labeled_frame):
        _append_evidence(result, {
            "evidence_id": f"{_slug_id(video['video_id'])}__labeled_frame__{_frame_suffix(labeled_frame)}",
            "video_id": video["video_id"],
            "evidence_type": "labeled_frame",
            "frame_start": labeled_frame,
            "frame_end": labeled_frame,
            "label": "annotated_frame",
            "annotation": {"source_frame_index": labeled_frame},
            "source": _source_record(source_file, f"filename={filename}; column=labeled_frame_index"),
        })


def _build_train_masks(
    result: EvidenceBuildResult,
    video_rows: list[dict[str, Any]],
    sources: dict[str, Any],
    repo_root: Path,
) -> None:
    for filename, info in sorted(sources["seg_info"].items()):
        seg_stem = Path(filename).stem
        matches = _resolve_train_segmentation_video(video_rows, seg_stem)
        if len(matches) != 1:
            _issue(result, "Could not uniquely resolve train segmentation metadata", seg_stem=seg_stem, match_count=len(matches))
            continue
        video = matches[0]
        indices = _parse_frame_list(info.get("labeled_index"))
        if indices is None:
            _issue(result, "Train segmentation metadata has no labeled frame indices", video_id=video["video_id"], filename=filename)
            continue
        for frame_index in indices:
            source_mask_name = f"{seg_stem}_{frame_index}_6.png"
            _emit_mask_evidence(
                result,
                video,
                repo_root,
                frame_index,
                sources["seg_info_path"],
                f"filename={filename}; column=labeled_index; source_mask_filename={source_mask_name}",
            )
            _emit_landmark_evidence(result, video, sources, repo_root, source_mask_name, frame_index)


def _build_val_test_masks(
    result: EvidenceBuildResult,
    video_rows: list[dict[str, Any]],
    sources: dict[str, Any],
    repo_root: Path,
) -> None:
    for video in video_rows:
        filename = _source_filename(video)
        info = sources["seg_info"].get(filename)
        if info is None:
            continue
        frame_index = _parse_int(info.get("labeled_frame_index"))
        if frame_index is None:
            _issue(result, "Segmentation row has no labeled frame index", video_id=video["video_id"])
            continue
        stem = Path(filename).stem
        mask_name = f"{stem}.png" if video["split"] == "val" else f"{stem}_{frame_index}.png"
        _emit_mask_evidence(
            result,
            video,
            repo_root,
            frame_index,
            sources["seg_info_path"],
            f"filename={filename}; column=labeled_frame_index; source_mask_filename={mask_name}",
        )
        _emit_landmark_evidence(result, video, sources, repo_root, mask_name, frame_index)


def _emit_mask_evidence(
    result: EvidenceBuildResult,
    video: dict[str, Any],
    repo_root: Path,
    frame_index: int,
    source_metadata_path: Path,
    source_selector: str,
) -> None:
    if not _validate_frame_range(result, video, frame_index, frame_index):
        return
    canonical = repo_root / "data" / "raw" / DATASET_ID / "masks" / video["video_id"] / f"{frame_index:06d}.png"
    if not canonical.is_file():
        _issue(result, "Canonical mask is missing", video_id=video["video_id"], path=_relative_path(canonical, repo_root))
        return
    evidence_id = f"{_slug_id(video['video_id'])}__segmentation__{_frame_suffix(frame_index)}"
    if any(row["evidence_id"] == evidence_id for row in result.evidence):
        return
    _append_evidence(result, {
        "evidence_id": evidence_id,
        "video_id": video["video_id"],
        "evidence_type": "segmentation",
        "frame_start": frame_index,
        "frame_end": frame_index,
        "label": "segmentation_available",
        "annotation": {
            "mask_path": _canonical_mask_path(repo_root, video["video_id"], frame_index),
            "mask_encoding": "source_png",
        },
        "source": _source_record(
            _relative_path(source_metadata_path, repo_root),
            source_selector,
        ),
    })


def _emit_landmark_evidence(
    result: EvidenceBuildResult,
    video: dict[str, Any],
    sources: dict[str, Any],
    repo_root: Path,
    landmark_key: str,
    frame_index: int,
) -> None:
    landmark = sources["landmarks"].get(landmark_key)
    if landmark is None:
        _issue(result, "Mask has no matching landmark record", video_id=video["video_id"], landmark_key=landmark_key, severity="warning")
        return
    if not _validate_frame_range(result, video, frame_index, frame_index):
        return
    evidence_id = f"{_slug_id(video['video_id'])}__measurement__{_frame_suffix(frame_index)}"
    if any(row["evidence_id"] == evidence_id for row in result.evidence):
        return
    _append_evidence(result, {
        "evidence_id": evidence_id,
        "video_id": video["video_id"],
        "evidence_type": "fetal_head_measurement",
        "frame_start": frame_index,
        "frame_end": frame_index,
        "label": "hsd_aop_measurement",
        "annotation": {
            "landmark_key": landmark_key,
            **landmark,
            "hsd_unit": "pixel",
            "aop_unit": "degree",
        },
        "source": _source_record(
            _relative_path(sources["landmarks_path"], repo_root),
            f"key={landmark_key}",
        ),
    })


def _validate_result(result: EvidenceBuildResult, videos: dict[str, dict[str, Any]], repo_root: Path) -> None:
    evidence_ids: set[str] = set()
    for record in result.evidence:
        evidence_id = record["evidence_id"]
        if evidence_id in evidence_ids:
            _issue(result, "Duplicate evidence_id", evidence_id=evidence_id)
        evidence_ids.add(evidence_id)
        video_id = record["video_id"]
        video = videos.get(video_id)
        if video is None:
            _issue(result, "Evidence references unknown video_id", evidence_id=evidence_id, video_id=video_id)
            continue
        _validate_frame_range(result, video, record["frame_start"], record["frame_end"])
        source_file = record["source"].get("file")
        if source_file and not _source_path(repo_root, source_file).is_file():
            _issue(result, "Evidence source file is missing", evidence_id=evidence_id, source_file=source_file)
        mask_path = record.get("annotation", {}).get("mask_path")
        if mask_path and not _source_path(repo_root, mask_path).is_file():
            _issue(result, "Evidence mask_path is missing", evidence_id=evidence_id, mask_path=mask_path)


def build_iugc_evidence(repo_root: Path) -> EvidenceBuildResult:
    repo_root = repo_root.resolve()
    manifest_root = repo_root / DEFAULT_MANIFEST_RELATIVE_PATH
    videos_rows = _read_jsonl(manifest_root / "videos.jsonl")
    videos = {str(row["video_id"]): row for row in videos_rows}
    source_manifest_sha256, source_file_hashes = _verify_source_manifest(repo_root)
    result = EvidenceBuildResult(
        source_manifest_sha256=source_manifest_sha256,
        source_file_hashes=source_file_hashes,
    )
    source_root = repo_root / SOURCES_RELATIVE_PATH
    split_sources = {
        split: _load_split_sources(repo_root, source_root, split)
        for split in SPLIT_SOURCE_ROOTS
    }
    for video in videos_rows:
        split = str(video.get("split"))
        sources = split_sources[split]
        _build_video_level_evidence(result, video, sources)
        _build_plane_and_labeled_evidence(result, video, sources)
    _build_train_masks(result, [row for row in videos_rows if row["split"] == "train"], split_sources["train"], repo_root)
    for split in ("val", "test"):
        _build_val_test_masks(result, [row for row in videos_rows if row["split"] == split], split_sources[split], repo_root)
    _validate_result(result, videos, repo_root)
    result.evidence.sort(key=lambda row: row["evidence_id"])
    return result


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_report(path: Path, result: EvidenceBuildResult, *, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": DATASET_ID,
        "mode": mode,
        "evidence_count": len(result.evidence),
        "counts_by_type": dict(sorted(result.counts.items())),
        "error_count": len(result.errors),
        "warning_count": len(result.warnings),
        "source_manifest_sha256": result.source_manifest_sha256,
        "source_file_hashes": dict(sorted(result.source_file_hashes.items())),
        "status": "complete" if not result.errors else "failed",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_errors(path: Path, result: EvidenceBuildResult) -> None:
    write_jsonl(path, [*result.errors, *result.warnings])
