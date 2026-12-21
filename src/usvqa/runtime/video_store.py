"""Resolve immutable full and causal-prefix video media records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .hashing import sha256_file


VARIANT_BY_CHECKPOINT = {
    "25_percent": "prefix25",
    "50_percent": "prefix50",
    "75_percent": "prefix75",
}


class VideoStore:
    """Load the generated P1/P2 video-variant manifests lazily."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.manifest_root = self.repo_root / "data" / "manifests" / "p1_videos_v1"
        self._variants: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        self._digest_cache: dict[str, str] = {}

    def load_dataset(self, dataset: str) -> None:
        if dataset in self._variants:
            return
        path = self.manifest_root / dataset / "video_variants.jsonl"
        if not path.is_file():
            legacy_path = self.repo_root / "data" / "raw" / dataset / "videos" / "video_variants.jsonl"
            path = legacy_path if legacy_path.is_file() else path
        if not path.is_file():
            raise FileNotFoundError(
                f"Causal video variant manifest is missing: {path}. "
                "Run scripts/build_causal_video_variants.py first."
            )
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (str(row["video_id"]), str(row["variant"]))
                if key in by_key:
                    raise ValueError(f"Duplicate video variant at {path}:{line_number}: {key}")
                by_key[key] = row
        self._variants[dataset] = by_key

    def variant(self, dataset: str, video_id: str, variant: str) -> dict[str, Any]:
        self.load_dataset(dataset)
        try:
            return self._variants[dataset][(video_id, variant)]
        except KeyError as error:
            raise KeyError(f"Unknown video variant: {dataset}/{video_id}/{variant}") from error

    def video_media(
        self,
        *,
        dataset: str,
        video_id: str,
        variant: str,
        role: str,
        sequence_index: int,
        frame_index: int | None,
    ) -> dict[str, Any]:
        row = self.variant(dataset, video_id, variant)
        relative_path = str(row["output_path"])
        path = (self.repo_root / relative_path).resolve()
        try:
            path.relative_to(self.repo_root)
        except ValueError as error:
            raise ValueError(f"Video variant path escapes repository: {relative_path}") from error
        if not path.is_file():
            raise FileNotFoundError(f"Video variant is missing: {path}")
        digest = self._digest_cache.get(relative_path)
        if digest is None:
            digest = sha256_file(path)
            self._digest_cache[relative_path] = digest
        return {
            "media_id": f"{video_id}__{variant}",
            "path": relative_path,
            "content_digest": digest,
            "mime_type": "video/mp4",
            "role": role,
            "sequence_index": sequence_index,
            # The upload name intentionally does not expose the checkpoint.
            "upload_name": "video.mp4",
            "frame_index": frame_index,
            "choice_id": None,
            "relative_timestamp_seconds": None,
        }


def variant_for_query(protocol: str, query: dict[str, Any]) -> str:
    if protocol == "P1":
        return "full"
    if protocol != "P2":
        raise ValueError(f"Native video variants are only defined for P1/P2, got {protocol}")
    checkpoint = str(query.get("checkpoint", ""))
    try:
        return VARIANT_BY_CHECKPOINT[checkpoint]
    except KeyError as error:
        raise ValueError(f"P2 query has no supported checkpoint: {checkpoint!r}") from error
