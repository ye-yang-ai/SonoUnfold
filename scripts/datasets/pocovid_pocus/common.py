"""Shared helpers for the POCOVID POCUS migration and evidence adapters."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterable


DATASET_ID = "pocovid_pocus"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_SOURCE_PREFIX = "Ultrasound video dataset/POCOVID POCUS/"
PUBLIC_SOURCE_ROOT = Path("data/sources/pocovid_pocus")
METADATA_SOURCE = PUBLIC_SOURCE_ROOT / "pocovid/dataset_metadata.csv"
PULSE_MANIFEST_SOURCE = PUBLIC_SOURCE_ROOT / "pulselab/pulselab_mask_manifest.csv"
PULSE_PREFIX_SOURCE = PUBLIC_SOURCE_ROOT / "pulselab/pulselab_prefix_mapping.csv"


class PipelineError(RuntimeError):
    """Raised when a source or canonical invariant is violated."""


def slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return normalized or "unnamed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_posix(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise PipelineError(f"Expected a JSON object: {path}")
    return payload


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PipelineError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise PipelineError(f"Expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def read_csv_records(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    with io.StringIO(text, newline="") as handle:
        reader = csv.DictReader(handle)
        for record_index, row in enumerate(reader, 1):
            normalized = {str(key or ""): str(value or "") for key, value in row.items()}
            normalized["_record_index"] = str(record_index)
            normalized["_physical_line_end"] = str(reader.line_num)
            records.append(normalized)
    return records


def verify_public_sources(repo_root: Path) -> dict[str, str]:
    source_root = repo_root / PUBLIC_SOURCE_ROOT
    descriptor = read_json(source_root / "source_manifest.json")
    hashes: dict[str, str] = {}
    for entry in descriptor.get("files", []):
        relative = str(entry["path"])
        path = repo_root / relative
        if not path.is_file():
            raise PipelineError(f"Missing public source file: {relative}")
        actual = sha256_file(path)
        expected = str(entry["sha256"])
        if actual != expected:
            raise PipelineError(f"Public source hash mismatch: {relative}")
        hashes[relative] = actual
    return hashes


def metadata_by_filename(repo_root: Path) -> dict[str, dict[str, str]]:
    rows = read_csv_records(repo_root / METADATA_SOURCE)
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        filename = row.get("Filename", "").strip()
        if not filename:
            continue
        key = filename.casefold()
        if key in result:
            previous_public = result[key].get("InThisRepo", "").strip().casefold() == "yes"
            current_public = row.get("InThisRepo", "").strip().casefold() == "yes"
            if previous_public or current_public:
                raise PipelineError(f"Duplicate publishable Filename in public metadata: {filename}")
            continue
        result[key] = row
    return result


def resolve_pulselab_media_path(
    row: dict[str, str], prefix_rows: dict[str, dict[str, str]]
) -> tuple[str, int, str]:
    """Resolve both video `_frN` records and static `<prefix>.mat` records."""

    original_path = row.get("original_media_path", "").strip().replace("\\", "/")
    frame_text = row.get("frame_index", "").strip()
    pulse_prefix = row.get("pulse_prefix", "").strip()
    if not pulse_prefix:
        pulse_prefix = Path(row.get("mat_path", "")).stem
    prefix = prefix_rows.get(pulse_prefix, {})
    if not original_path:
        original_path = prefix.get("original_media_path", "").strip().replace("\\", "/")
    try:
        frame_index = int(frame_text)
    except ValueError:
        frame_index = -1
    if original_path.startswith("pocus_images/") and frame_index < 0:
        frame_index = 0
    return original_path, frame_index, pulse_prefix


def pulselab_rows(repo_root: Path) -> list[dict[str, Any]]:
    prefix_records = read_csv_records(repo_root / PULSE_PREFIX_SOURCE)
    prefix_rows = {
        row.get("pulse_prefix", "").strip(): row
        for row in prefix_records
        if row.get("pulse_prefix", "").strip()
    }
    rows: list[dict[str, Any]] = []
    for row in read_csv_records(repo_root / PULSE_MANIFEST_SOURCE):
        media_path, frame_index, pulse_prefix = resolve_pulselab_media_path(row, prefix_rows)
        converted: dict[str, Any] = dict(row)
        converted["resolved_media_path"] = media_path
        converted["resolved_frame_index"] = frame_index
        converted["resolved_pulse_prefix"] = pulse_prefix
        rows.append(converted)
    return rows


def source_selector(row: dict[str, Any], column: str) -> str:
    return (
        f"csv_record={row['_record_index']}; "
        f"physical_line_end={row['_physical_line_end']}; column={column}"
    )
