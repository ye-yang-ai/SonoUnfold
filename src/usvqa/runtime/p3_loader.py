"""Load internal P3 build plans for audits and release construction.

Formal model execution must use ``usvqa.release.runtime.ReleaseP3Loader``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .benchmark_loader import BenchmarkLoader
from .hashing import formal_p3_instance_source_digest, source_record_digest
from .schemas import validate_contract


@dataclass(frozen=True)
class P3InstanceSource:
    dataset: str
    split: str
    source_path: Path
    line_number: int
    source_digest: str
    data: dict[str, Any]

    @property
    def instance_id(self) -> str:
        return str(self.data["p3_instance_id"])

    @property
    def video_id(self) -> str:
        return str(self.data["video_id"])


class P3BenchmarkLoader:
    def __init__(
        self,
        repo_root: Path,
        benchmark_version: str = "1.5",
        language: str = "zh",
    ) -> None:
        if language not in {"zh", "en"}:
            raise ValueError(f"Unsupported benchmark language: {language}")
        if benchmark_version != "1.5":
            raise ValueError("Only UTEval 1.5 is supported")
        self.repo_root = repo_root.resolve()
        self.benchmark_version = benchmark_version
        self.language = language
        self.annotation_root = (
            self.repo_root / "data" / "annotations" / "benchmark_v1.5" / "p3"
        )
        self.benchmark_loader = BenchmarkLoader(self.repo_root, benchmark_version, language)

    def datasets(self) -> list[str]:
        return sorted(
            path.parent.name
            for path in self.annotation_root.glob(f"*/p3_instances.{self.language}.jsonl")
        )

    def source_digest(self) -> str:
        return formal_p3_instance_source_digest(
            self.repo_root,
            self.benchmark_version,
            self.language,
        )

    def iter_instances(
        self,
        datasets: Iterable[str] | None = None,
    ) -> Iterator[P3InstanceSource]:
        selected = sorted(set(datasets or self.datasets()))
        seen_instance_ids: set[str] = set()
        seen_videos: set[str] = set()
        for dataset in selected:
            path = self.annotation_root / dataset / f"p3_instances.{self.language}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"Internal P3 build file is missing: {path}")
            split_map = self.benchmark_loader.split_map(dataset)
            with path.open("rb") as handle:
                for line_number, raw_line in enumerate(handle, 1):
                    if not raw_line.strip():
                        continue
                    row = json.loads(raw_line.decode("utf-8"))
                    if not isinstance(row, dict):
                        raise ValueError(
                            f"P3 instance is not an object: {path}:{line_number}"
                        )
                    validate_contract(self.repo_root, "p3_instance", row)
                    instance_id = str(row["p3_instance_id"])
                    video_id = str(row["video_id"])
                    if instance_id in seen_instance_ids:
                        raise ValueError(f"Duplicate P3 instance ID: {instance_id}")
                    if video_id in seen_videos:
                        raise ValueError(f"Video has multiple P3 instances: {video_id}")
                    seen_instance_ids.add(instance_id)
                    seen_videos.add(video_id)
                    split = split_map.get(video_id)
                    if split is None:
                        raise ValueError(
                            f"Cannot resolve P3 split for {video_id}: {path}:{line_number}"
                        )
                    yield P3InstanceSource(
                        dataset=dataset,
                        split=split,
                        source_path=path,
                        line_number=line_number,
                        source_digest=source_record_digest(raw_line),
                        data=row,
                    )

    def select_instances(
        self,
        *,
        datasets: Iterable[str],
        splits: Iterable[str],
        evaluation_types: Iterable[str] | None = None,
        event_types: Iterable[str] | None = None,
        video_ids: Iterable[str] | None = None,
        streaming_only: bool = True,
        max_videos: int | None = None,
    ) -> list[P3InstanceSource]:
        split_set = set(splits)
        evaluation_set = set(evaluation_types or [])
        event_set = set(event_types or [])
        video_set = set(video_ids or [])
        result = [
            source
            for source in self.iter_instances(datasets)
            if source.split in split_set
            and (not evaluation_set or source.data["evaluation_type"] in evaluation_set)
            and (not event_set or source.data["event_type"] in event_set)
            and (not video_set or source.video_id in video_set)
            and (
                not streaming_only
                or source.data["trigger_policy_type"] == "streaming_event"
            )
        ]
        result.sort(key=lambda source: (source.dataset, source.video_id, source.instance_id))
        if max_videos is not None:
            result = result[:max_videos]
        return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(row)
    return rows
