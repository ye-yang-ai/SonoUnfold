"""Build deterministic POCOVID POCUS evidence using only published data inputs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import (
    DATASET_ID,
    DATASET_SOURCE_PREFIX,
    DEFAULT_REPO_ROOT,
    METADATA_SOURCE,
    PULSE_MANIFEST_SOURCE,
    PipelineError,
    atomic_write_json,
    atomic_write_jsonl,
    metadata_by_filename,
    pulselab_rows,
    read_jsonl,
    sha256_file,
    slug,
    source_selector,
    verify_public_sources,
)


DIAGNOSIS_LABELS = {
    "COVID-19": "covid_19",
    "regular": "regular",
    "Bacterial pneumonia": "bacterial_pneumonia",
    "Viral pneumonia": "viral_pneumonia",
}
VIDEO_VALUE_COLUMNS = (
    ("Probe", "probe"),
    ("Lung Severity Score", "lung_severity_score"),
    ("Framerate", "source_framerate"),
    ("Resolution", "source_resolution"),
    ("Length (frames)", "source_length_frames"),
)
BINARY_COLUMNS = (
    "Effusion",
    "Consolidations",
    "B-lines",
    "A-lines",
    "Pleural line irregularities",
    "Air bronchogram",
    "Healthy",
    "Fever",
    "Cough",
    "Respiratory problems",
    "Headache",
    "Loss of smell/taste",
    "Fatigue",
    "Sore throat",
    "Asymptomatic",
)


def _media_relative(video: dict[str, Any]) -> str:
    source_path = str(video["source_path"])
    if not source_path.startswith(DATASET_SOURCE_PREFIX):
        raise PipelineError(f"Unexpected POCOVID source path: {source_path}")
    return source_path[len(DATASET_SOURCE_PREFIX) :]


def _metadata_source(row: dict[str, str], column: str) -> dict[str, str]:
    return {"file": METADATA_SOURCE.as_posix(), "selector": source_selector(row, column)}


def build(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo_root = repo_root.resolve()
    public_hashes = verify_public_sources(repo_root)
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    videos = read_jsonl(manifest_root / "videos.jsonl")
    frames = read_jsonl(manifest_root / "frame_index.jsonl")
    mask_annotations = read_jsonl(annotation_root / "mask_annotations.jsonl")
    metadata = metadata_by_filename(repo_root)
    if not videos or not frames:
        raise PipelineError("Canonical videos/frame manifests are missing or empty")
    videos_by_id = {str(row["video_id"]): row for row in videos}
    if len(videos_by_id) != len(videos):
        raise PipelineError("Duplicate video_id in videos.jsonl")
    frame_by_key = {(str(row["video_id"]), int(row["frame_index"])): row for row in frames}
    if len(frame_by_key) != len(frames):
        raise PipelineError("Duplicate video/frame key in frame_index.jsonl")
    mask_by_key = {
        (str(row["video_id"]), int(row["frame_index"])): row for row in mask_annotations
    }
    if len(mask_by_key) != len(mask_annotations):
        raise PipelineError("Multiple canonical masks map to one video/frame")
    video_by_media = {_media_relative(row): row for row in videos}
    evidence: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add(record: dict[str, Any]) -> None:
        evidence_id = str(record["evidence_id"])
        if evidence_id in seen_ids:
            raise PipelineError(f"Duplicate evidence_id: {evidence_id}")
        seen_ids.add(evidence_id)
        evidence.append(record)

    for video in sorted(videos, key=lambda row: str(row["video_id"])):
        video_id = str(video["video_id"])
        metadata_row = metadata.get(Path(str(video["source_path"])).stem.casefold())
        if metadata_row is None:
            raise PipelineError(f"No public metadata row for {video_id}")
        diagnosis = metadata_row.get("Label", "").strip()
        if diagnosis not in DIAGNOSIS_LABELS:
            raise PipelineError(f"Unknown diagnosis label for {video_id}: {diagnosis}")
        add(
            {
                "evidence_id": f"{video_id}__metadata__diagnosis",
                "video_id": video_id,
                "evidence_type": "diagnosis_label",
                "frame_start": None,
                "frame_end": None,
                "label": DIAGNOSIS_LABELS[diagnosis],
                "annotation": {"source_value": diagnosis, "scope": "sample"},
                "source": _metadata_source(metadata_row, "Label"),
            }
        )
        for column, evidence_name in VIDEO_VALUE_COLUMNS:
            value = metadata_row.get(column, "").strip()
            if not value or value.casefold() in {"n/a", "na", "none", "nd"}:
                continue
            add(
                {
                    "evidence_id": f"{video_id}__metadata__{evidence_name}",
                    "video_id": video_id,
                    "evidence_type": "video_metadata",
                    "frame_start": None,
                    "frame_end": None,
                    "label": evidence_name,
                    "annotation": {"value": value, "scope": "sample"},
                    "source": _metadata_source(metadata_row, column),
                }
            )
        for column in BINARY_COLUMNS:
            value = metadata_row.get(column, "").strip()
            if value not in {"0", "1"}:
                continue
            finding = slug(column)
            add(
                {
                    "evidence_id": f"{video_id}__metadata__{finding}",
                    "video_id": video_id,
                    "evidence_type": "clinical_binary_attribute",
                    "frame_start": None,
                    "frame_end": None,
                    "label": f"{finding}_{'present' if value == '1' else 'absent'}",
                    "annotation": {"attribute": column, "value": int(value), "scope": "sample"},
                    "source": _metadata_source(metadata_row, column),
                }
            )

    pulse_groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    unmatched: set[tuple[str, int, str, str]] = set()
    for row in pulselab_rows(repo_root):
        media_path = str(row["resolved_media_path"])
        frame_index = int(row["resolved_frame_index"])
        feature_type = str(row.get("feature_type", "")).strip()
        status = str(row.get("status", "")).strip()
        video = video_by_media.get(media_path)
        if video is None:
            reference = media_path or f"pulselab_prefix:{row['resolved_pulse_prefix']}"
            unmatched.add((reference, frame_index, feature_type, status))
            continue
        video_id = str(video["video_id"])
        if (video_id, frame_index) not in frame_by_key:
            raise PipelineError(f"PulseLab frame is absent from canonical index: {(video_id, frame_index)}")
        pulse_groups[(video_id, frame_index, feature_type, status)].append(row)

    for (video_id, frame_index, feature_type, status), rows in sorted(pulse_groups.items()):
        normalized_feature = slug(feature_type)
        selectors = [source_selector(row, "feature_type") for row in rows]
        source = {
            "file": PULSE_MANIFEST_SOURCE.as_posix(),
            "selectors": selectors,
            "source_rows": [int(row["_record_index"]) for row in rows],
        }
        if status == "ok":
            mask = mask_by_key.get((video_id, frame_index))
            if mask is None:
                raise PipelineError(f"Missing canonical mask annotation: {(video_id, frame_index)}")
            present = bool(mask["gt_nonempty"])
            add(
                {
                    "evidence_id": f"{video_id}__pulselab__{normalized_feature}__f{frame_index}__mask",
                    "video_id": video_id,
                    "evidence_type": "segmentation",
                    "frame_start": frame_index,
                    "frame_end": frame_index,
                    "label": f"{normalized_feature}_{'present' if present else 'absent'}",
                    "annotation": {
                        "feature_type": feature_type,
                        "feature_present": present,
                        "mask_path": mask["mask_path"],
                        "mask_encoding": mask["mask_encoding"],
                        "canonical_size": mask["canonical_size"],
                        "source_mask_size": mask["source_mask_size"],
                        "transform": mask["transform"],
                        "mask_annotation_id": mask["annotation_id"],
                    },
                    "source": source,
                }
            )
        elif status == "no_gt_positive":
            add(
                {
                    "evidence_id": f"{video_id}__pulselab__{normalized_feature}__f{frame_index}__presence",
                    "video_id": video_id,
                    "evidence_type": "feature_presence",
                    "frame_start": frame_index,
                    "frame_end": frame_index,
                    "label": f"{normalized_feature}_present",
                    "annotation": {
                        "feature_type": feature_type,
                        "feature_present": True,
                        "mask_available": False,
                        "source_status": status,
                    },
                    "source": source,
                }
            )
        else:
            raise PipelineError(f"Unsupported local PulseLab status: {status}")
    evidence.sort(
        key=lambda row: (
            str(row["video_id"]),
            -1 if row["frame_start"] is None else int(row["frame_start"]),
            str(row["evidence_id"]),
        )
    )
    summary = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "complete",
        "records": len(evidence),
        "records_by_type": dict(sorted(Counter(row["evidence_type"] for row in evidence).items())),
        "pulselab_unmatched_unique_records": len(unmatched),
        "source_sha256": public_hashes,
    }
    return evidence, summary


def write_evidence(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    evidence, summary = build(repo_root)
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    output = annotation_root / "evidence.jsonl"
    atomic_write_jsonl(output, evidence)
    summary["output"] = output.relative_to(repo_root).as_posix()
    summary["output_sha256"] = sha256_file(output)
    summary["built_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    run_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID / "runs"
    atomic_write_json(run_root / "evidence_build.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        result = write_evidence(args.repo_root)
    except PipelineError as exc:
        print(f"POCOVID POCUS evidence build failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
