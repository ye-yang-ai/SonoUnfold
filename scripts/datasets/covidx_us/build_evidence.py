"""Build deterministic COVIDx-US evidence from the CovidxUS1.5 workbook."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    MigrationError,
    atomic_write_json,
    atomic_write_jsonl,
    read_jsonl,
    sha256_file,
    slug,
)

EXCEL_SOURCE = "data/sources/covidx_us/labels/CovidxUS1.5_metadata.xlsx"
EXCLUDED_VIDEO_TYPES = {"cardiac"}
MISSING_VALUES = {"", "na", "n/a", "none", "null"}
YES_VALUES = {"yes", "y", "true", "1"}
NO_VALUES = {"no", "n", "false", "0"}
CLASS_MAP = {"covid": "covid_19", "pneumonia": "pneumonia", "normal": "normal", "other": "other"}
VIDEO_FIELDS = ("filetype", "source", "probe", "type", "patient", "case_no", "gender", "age")
SYMPTOM_FIELDS = (
    "fever", "cough", "pain", "headache", "respiratory_problems", "fatigue",
    "weight_loss", "alcoholic", "drug_use", "distress", "asymptomatic",
)
FINDING_FIELDS = ("a_line", "b_line", "consolidation", "irreg_pleural_line", "air_bronchogram", "pleural_effusion")


class EvidenceBuildError(MigrationError):
    """Raised when workbook rows cannot be mapped unambiguously."""


def _source(selector: str) -> dict[str, str]:
    return {"file": EXCEL_SOURCE, "selector": selector}


def _selector(row: dict[str, Any], column: str) -> str:
    return f"sheet=Sheet1; excel_row={row['_excel_row']}; column={column}; key={row.get('id')}"


def _raw_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _typed(value: Any) -> int | float | str:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value
    text = _raw_text(value)
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() else number


def _excel_rows(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        if sheet.title != "Sheet1":
            raise EvidenceBuildError(f"Expected Sheet1, found {sheet.title}: {path}")
        values = list(sheet.iter_rows(values_only=True))
    finally:
        workbook.close()
    if not values:
        raise EvidenceBuildError(f"Empty workbook: {path}")
    headers = [_raw_text(value) for value in values[0]]
    if not headers or headers[0] != "id":
        raise EvidenceBuildError(f"Expected id as first Excel column: {path}")
    rows: list[dict[str, Any]] = []
    for excel_row, cells in enumerate(values[1:], 2):
        row = {headers[index]: cells[index] if index < len(cells) else None for index in range(len(headers))}
        row["_excel_row"] = excel_row
        rows.append(row)
    return rows, headers


def _add(evidence: list[dict[str, Any]], seen: set[str], record: dict[str, Any]) -> None:
    evidence_id = str(record["evidence_id"])
    if evidence_id in seen:
        raise EvidenceBuildError(f"Duplicate evidence_id: {evidence_id}")
    if record["frame_start"] is not None or record["frame_end"] is not None:
        raise EvidenceBuildError(f"COVIDx-US evidence must be video-level: {evidence_id}")
    seen.add(evidence_id)
    evidence.append(record)


def _base(video_id: str, evidence_id: str, evidence_type: str, label: str, annotation: dict[str, Any], row: dict[str, Any], column: str) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "video_id": video_id,
        "evidence_type": evidence_type,
        "frame_start": None,
        "frame_end": None,
        "label": label,
        "annotation": annotation,
        "source": _source(_selector(row, column)),
    }


def _binary_record(video_id: str, row: dict[str, Any], column: str, evidence_type: str) -> dict[str, Any] | None:
    source_value = _raw_text(row.get(column))
    if source_value.casefold() in MISSING_VALUES:
        return None
    normalized = source_value.casefold()
    if normalized in YES_VALUES:
        state = "present"
    elif normalized in NO_VALUES:
        state = "absent"
    else:
        state = "observed"
    attribute = slug(column)
    return _base(
        video_id,
        f"{video_id}__{evidence_type}__{attribute}",
        evidence_type,
        f"{attribute}_{state}",
        {"attribute": column, "source_value": source_value, "normalized": state, "scope": "video"},
        row,
        column,
    )


def build(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    repo_root = repo_root.resolve()
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    videos = read_jsonl(manifest_root / "videos.jsonl")
    if not videos:
        raise EvidenceBuildError("Canonical videos.jsonl is missing or empty")

    videos_by_stem: dict[str, dict[str, Any]] = {}
    for video in videos:
        stem = Path(str(video["source_path"])).stem.casefold()
        if stem in videos_by_stem:
            raise EvidenceBuildError(f"Duplicate canonical source stem: {stem}")
        videos_by_stem[stem] = video

    excel_path = repo_root / EXCEL_SOURCE
    excel_rows, excel_headers = _excel_rows(excel_path)
    excel_by_stem: dict[str, dict[str, Any]] = {}
    excluded_ids: list[str] = []
    errors: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for row in excel_rows:
        key = _raw_text(row.get("id")).casefold()
        if not key:
            errors.append({"code": "missing_excel_id", "excel_row": row["_excel_row"]})
            continue
        if key in excel_by_stem:
            errors.append({"code": "duplicate_excel_id", "key": key, "rows": [excel_by_stem[key]["_excel_row"], row["_excel_row"]]})
        source_type = _raw_text(row.get("type")).casefold()
        if source_type in EXCLUDED_VIDEO_TYPES:
            excluded_ids.append(key)
            details.append({
                "code": "excluded_non_target_type",
                "key": key,
                "excel_row": row["_excel_row"],
                "source_type": source_type,
                "reason": "cardiac echocardiography is outside the lung-ultrasound benchmark scope",
            })
            continue
        excel_by_stem[key] = row

    evidence: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    matched_ids: set[str] = set()
    missing_ids: list[str] = []
    for stem, row in sorted(excel_by_stem.items()):
        video = videos_by_stem.get(stem)
        if video is None:
            missing_ids.append(stem)
            details.append({"code": "source_video_missing_from_canonical_manifest", "key": stem, "excel_row": row["_excel_row"]})
            continue
        video_id = str(video["video_id"])
        matched_ids.add(video_id)

        raw_class = _raw_text(row.get("class"))
        normalized_class = CLASS_MAP.get(raw_class.casefold())
        if normalized_class is None:
            errors.append({"code": "unknown_class", "video_id": video_id, "value": raw_class, "excel_row": row["_excel_row"]})
        else:
            _add(evidence, seen, _base(video_id, f"{video_id}__diagnosis", "diagnosis_label", normalized_class, {"source_value": raw_class, "scope": "video"}, row, "class"))
            counts["diagnosis_label"] += 1

        raw_luss = _raw_text(row.get("LUSS"))
        if raw_luss.casefold() in MISSING_VALUES:
            details.append({"code": "missing_luss_value", "video_id": video_id, "excel_row": row["_excel_row"]})
        else:
            try:
                luss = int(float(raw_luss))
            except ValueError:
                errors.append({"code": "invalid_luss", "video_id": video_id, "value": raw_luss, "excel_row": row["_excel_row"]})
            else:
                if luss not in {0, 1, 2, 3}:
                    errors.append({"code": "luss_out_of_range", "video_id": video_id, "value": luss, "excel_row": row["_excel_row"]})
                else:
                    _add(evidence, seen, _base(video_id, f"{video_id}__luss", "ultrasound_severity", f"luss_{luss}", {"value": luss, "source_value": raw_luss, "scope": "video"}, row, "LUSS"))
                    counts["ultrasound_severity"] += 1

        for column in VIDEO_FIELDS:
            source_value = _raw_text(row.get(column))
            if source_value.casefold() in MISSING_VALUES:
                continue
            attribute = slug(column)
            _add(evidence, seen, _base(video_id, f"{video_id}__video_metadata__{attribute}", "video_metadata", attribute, {"attribute": column, "value": _typed(row.get(column)), "source_value": source_value, "scope": "video"}, row, column))
            counts["video_metadata"] += 1

        for column in SYMPTOM_FIELDS:
            record = _binary_record(video_id, row, column, "clinical_symptom")
            if record is not None:
                _add(evidence, seen, record)
                counts["clinical_symptom"] += 1

        for column in FINDING_FIELDS:
            record = _binary_record(video_id, row, column, "ultrasound_finding")
            if record is not None:
                _add(evidence, seen, record)
                counts["ultrasound_finding"] += 1

        comment = _raw_text(row.get("comment"))
        if comment.casefold() not in MISSING_VALUES:
            _add(evidence, seen, _base(video_id, f"{video_id}__source_observation", "source_observation", "comment", {"attribute": "comment", "text": comment, "scope": "video"}, row, "comment"))
            counts["source_observation"] += 1

    outside_selection = sorted(set(videos_by_stem) - set(excel_by_stem))
    details.extend({"code": "canonical_video_outside_v1_5_selection", "key": stem, "video_id": videos_by_stem[stem]["video_id"]} for stem in outside_selection)
    evidence.sort(key=lambda item: (str(item["video_id"]), str(item["evidence_id"])))
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "metadata_version": "CovidxUS1.5_metadata.xlsx",
        "source_file": EXCEL_SOURCE,
        "source_sha256": sha256_file(excel_path),
        "status": "complete" if not errors else "blocked",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_rows": len(excel_rows),
        "eligible_source_rows": len(excel_rows) - len(excluded_ids),
        "excluded_non_target_source_rows": len(excluded_ids),
        "excluded_non_target_ids": sorted(excluded_ids),
        "canonical_videos": len(videos),
        "matched_v1_5_videos": len(matched_ids),
        "missing_local_videos": len(missing_ids),
        "missing_local_video_ids": missing_ids,
        "canonical_videos_outside_v1_5_selection": len(outside_selection),
        "evidence_videos": len(matched_ids),
        "evidence_records": len(evidence),
        "records_by_type": dict(sorted(counts.items())),
        "frame_level_records": 0,
        "mask_policy": "not_applicable_dataset_has_no_annotation_mask",
        "errors": len(errors),
        "warnings": len(details),
    }
    return evidence, report, details + errors


def write_evidence(repo_root: Path, dry_run: bool = False) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    evidence, report, details = build(repo_root)
    run_root = repo_root / "data/manifests/frames_v1" / DATASET_ID / "runs"
    atomic_write_json(run_root / "evidence_dry_run.json", report)
    atomic_write_jsonl(run_root / "evidence_dry_run_details.jsonl", details)
    if report["status"] != "complete":
        raise EvidenceBuildError(f"Evidence dry-run reported {report['errors']} blocking errors")
    if dry_run:
        return report
    annotation_root = repo_root / "data/annotations/benchmark_v1.4" / DATASET_ID
    output = annotation_root / "evidence.jsonl"
    atomic_write_jsonl(output, evidence)
    report["output"] = output.relative_to(repo_root).as_posix()
    report["output_sha256"] = sha256_file(output)
    atomic_write_json(annotation_root / "evidence_build_report.json", report)
    atomic_write_json(run_root / "evidence_build.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        result = write_evidence(args.repo_root, dry_run=args.dry_run)
    except (EvidenceBuildError, OSError, KeyError, ValueError) as exc:
        print(f"COVIDx-US evidence build failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
