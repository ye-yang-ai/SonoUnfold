"""Resolve manifest frames and runtime assets to immutable media records."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

from .hashing import sha256_file


MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".mp4": "video/mp4",
}


class FrameStore:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.manifest_root = self.repo_root / "data" / "manifests" / "frames_v1"
        self._frames: dict[str, dict[int, dict[str, Any]]] = {}
        self._videos: dict[str, dict[str, Any]] = {}
        self._loaded_datasets: set[str] = set()
        self._digest_cache: dict[str, str] = {}

    def load_dataset(self, dataset: str) -> None:
        if dataset in self._loaded_datasets:
            return
        video_path = self.manifest_root / dataset / "videos.jsonl"
        frame_path = self.manifest_root / dataset / "frame_index.jsonl"
        for row in _iter_jsonl(video_path):
            video_id = str(row["video_id"])
            if video_id in self._videos:
                raise ValueError(f"Duplicate video_id in manifests: {video_id}")
            self._videos[video_id] = row
        for row in _iter_jsonl(frame_path):
            video_id = str(row["video_id"])
            frame_index = int(row["frame_index"])
            by_index = self._frames.setdefault(video_id, {})
            if frame_index in by_index:
                raise ValueError(f"Duplicate frame index for {video_id}: {frame_index}")
            by_index[frame_index] = row
        self._loaded_datasets.add(dataset)

    def video(self, dataset: str, video_id: str) -> dict[str, Any]:
        self.load_dataset(dataset)
        try:
            return self._videos[video_id]
        except KeyError as error:
            raise KeyError(f"Unknown video_id in {dataset}: {video_id}") from error

    def frame(self, dataset: str, video_id: str, frame_index: int) -> dict[str, Any]:
        self.load_dataset(dataset)
        try:
            return self._frames[video_id][frame_index]
        except KeyError as error:
            raise KeyError(f"Unknown frame {video_id}:{frame_index}") from error

    def frame_media(
        self,
        *,
        dataset: str,
        video_id: str,
        frame_index: int,
        role: str,
        sequence_index: int,
        relative_timestamp_seconds: float | None,
    ) -> dict[str, Any]:
        frame = self.frame(dataset, video_id, frame_index)
        return self.asset_media(
            stored_path=str(frame["path"]),
            media_id=f"{video_id}__frame_{frame_index:06d}",
            role=role,
            sequence_index=sequence_index,
            upload_name=f"frame_{sequence_index:03d}{Path(str(frame['path'])).suffix.lower()}",
            frame_index=frame_index,
            choice_id=None,
            relative_timestamp_seconds=relative_timestamp_seconds,
        )

    def asset_media(
        self,
        *,
        stored_path: str,
        media_id: str,
        role: str,
        sequence_index: int,
        upload_name: str,
        frame_index: int | None,
        choice_id: str | None,
        relative_timestamp_seconds: float | None = None,
    ) -> dict[str, Any]:
        relative_path = _validate_relative_posix_path(stored_path)
        absolute_path = self.repo_root / relative_path
        if not absolute_path.is_file():
            raise FileNotFoundError(f"Runtime media is missing: {absolute_path}")
        suffix = absolute_path.suffix.lower()
        try:
            mime_type = MIME_TYPES[suffix]
        except KeyError as error:
            raise ValueError(f"Unsupported runtime media type: {relative_path}") from error
        digest = self._digest_cache.get(relative_path)
        if digest is None:
            digest = sha256_file(absolute_path)
            self._digest_cache[relative_path] = digest
        return {
            "media_id": media_id,
            "path": relative_path,
            "content_digest": digest,
            "mime_type": mime_type,
            "role": role,
            "sequence_index": sequence_index,
            "upload_name": upload_name,
            "frame_index": frame_index,
            "choice_id": choice_id,
            "relative_timestamp_seconds": relative_timestamp_seconds,
        }


def _validate_relative_posix_path(value: str) -> str:
    if "\\" in value:
        raise ValueError(f"Runtime media path must use POSIX separators: {value}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Runtime media path must stay below the repository: {value}")
    return path.as_posix()


def _iter_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL record is not an object: {path}:{line_number}")
            yield row
