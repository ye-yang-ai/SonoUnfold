"""Shared helpers for the COVID-BLUES frame migration."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterable


DATASET_ID = "covid_blues"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ROOT = Path("Ultrasound video dataset/COVID-BLUES")
PUBLIC_SOURCE_ROOT = Path("data/sources/covid_blues")


class MigrationError(RuntimeError):
    """Raised when a migration invariant is violated."""


def slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return normalized or "unnamed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        raise MigrationError(f"Expected JSON object: {path}")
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
                raise MigrationError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise MigrationError(f"Expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for record_index, row in enumerate(reader, 1):
            normalized = {str(key or ""): str(value or "") for key, value in row.items()}
            normalized["_record_index"] = str(record_index)
            normalized["_physical_line"] = str(reader.line_num)
            rows.append(normalized)
    return rows


def relative_posix(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def verify_public_sources(repo_root: Path) -> dict[str, str]:
    manifest_path = repo_root / PUBLIC_SOURCE_ROOT / "source_manifest.json"
    manifest = read_json(manifest_path)
    hashes: dict[str, str] = {}
    for entry in manifest.get("files", []):
        relative = str(entry["path"])
        path = repo_root / relative
        if not path.is_file():
            raise MigrationError(f"Missing public source: {relative}")
        actual = sha256_file(path)
        if actual != str(entry["sha256"]):
            raise MigrationError(f"Public source hash mismatch: {relative}")
        hashes[relative] = actual
    return hashes
