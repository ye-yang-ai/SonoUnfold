"""Stable digests used by benchmark runtime artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import rfc8785


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_record_digest(raw_line: bytes) -> str:
    return sha256_bytes(raw_line.rstrip(b"\r\n"))


def canonical_digest(value: Any) -> str:
    return sha256_bytes(rfc8785.dumps(value))


def formal_qa_source_digest(
    repo_root: Path,
    benchmark_version: str = "1.5",
    language: str = "zh",
) -> str:
    if language not in {"zh", "en"}:
        raise ValueError(f"Unsupported benchmark language: {language}")
    if benchmark_version != "1.5":
        raise ValueError("Only UTEval 1.5 is supported")
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.5" / "qa"
    paths = sorted(
        annotation_root.glob(f"*/qa.{language}.jsonl"),
        key=lambda path: path.relative_to(repo_root).as_posix(),
    )
    if not paths:
        raise FileNotFoundError(f"No formal QA files found below {annotation_root}")
    manifest = "".join(
        f"{path.relative_to(repo_root).as_posix()}\t{sha256_file(path)}\n"
        for path in paths
    )
    return sha256_bytes(manifest.encode("utf-8"))


def formal_p3_instance_source_digest(
    repo_root: Path,
    benchmark_version: str = "1.5",
    language: str = "zh",
) -> str:
    if language not in {"zh", "en"}:
        raise ValueError(f"Unsupported benchmark language: {language}")
    if benchmark_version != "1.5":
        raise ValueError("Only UTEval 1.5 is supported")
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.5" / "p3"
    paths = sorted(
        annotation_root.glob(f"*/p3_instances.{language}.jsonl"),
        key=lambda path: path.relative_to(repo_root).as_posix(),
    )
    if not paths:
        raise FileNotFoundError(f"No formal P3 instance files found below {annotation_root}")
    manifest = "".join(
        f"{path.relative_to(repo_root).as_posix()}\t{sha256_file(path)}\n"
        for path in paths
    )
    return sha256_bytes(manifest.encode("utf-8"))
