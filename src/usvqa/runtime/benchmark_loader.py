"""Read internal QA build records for audits and release construction.

Formal model execution must use ``usvqa.release.runtime.ReleaseLoader``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .hashing import formal_qa_source_digest, source_record_digest
from usvqa.qa.frozen_splits import frozen_splits


PROTOCOL_ORDER = {"P1": 1, "P2": 2, "P3": 3, "P4": 4}


def record_stage(row: dict[str, Any]) -> str:
    stage = (row.get("cot") or {}).get("stage") or row.get("skill") or row.get("forecast_step")
    if not isinstance(stage, str):
        raise ValueError(f"QA record has no stage: {row.get('qa_id')}")
    return stage


def is_chain_anchor_record(row: dict[str, Any]) -> bool:
    """Return whether a QA record is a root of its conditioned chain."""
    if str(row.get("protocol")) == "P4":
        return record_stage(row) == "W1"
    dependency_fields = [
        row[key]
        for key in ("depends_on", "context_from")
        if key in row
    ]
    cot = row.get("cot") or {}
    dependency_fields.extend(
        cot[key]
        for key in ("depends_on", "context_from")
        if key in cot
    )
    if dependency_fields:
        return all(not value for value in dependency_fields)
    return record_stage(row) == "S1"


@dataclass(frozen=True)
class QaSourceRecord:
    dataset: str
    split: str
    source_path: Path
    line_number: int
    source_digest: str
    data: dict[str, Any]

    @property
    def qa_id(self) -> str:
        return str(self.data["qa_id"])


class BenchmarkLoader:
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
            self.repo_root / "data" / "annotations" / "benchmark_v1.5" / "qa"
        )
        self.manifest_root = self.repo_root / "data" / "manifests" / "frames_v1"
        self._videos: dict[str, dict[str, dict[str, Any]]] = {}
        self._splits: dict[str, dict[str, str]] = {}

    def datasets(self) -> list[str]:
        pattern = f"*/qa.{self.language}.jsonl"
        return sorted(path.parent.name for path in self.annotation_root.glob(pattern))

    def qa_source_digest(self) -> str:
        return formal_qa_source_digest(
            self.repo_root,
            self.benchmark_version,
            self.language,
        )

    def videos(self, dataset: str) -> dict[str, dict[str, Any]]:
        if dataset not in self._videos:
            path = self.manifest_root / dataset / "videos.jsonl"
            rows = _read_jsonl(path)
            self._videos[dataset] = {str(row["video_id"]): row for row in rows}
        return self._videos[dataset]

    def split_map(self, dataset: str) -> dict[str, str]:
        if dataset in self._splits:
            return self._splits[dataset]
        assignments = frozen_splits(self.repo_root, dataset, self.videos(dataset).values())
        mapping = {row["video_id"]: row["split"] for row in assignments}
        self._splits[dataset] = mapping
        return mapping

    def iter_records(self, datasets: Iterable[str] | None = None) -> Iterator[QaSourceRecord]:
        selected = sorted(set(datasets or self.datasets()))
        for dataset in selected:
            path = self.annotation_root / dataset / f"qa.{self.language}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"Internal QA build file is missing: {path}")
            splits = self.split_map(dataset)
            with path.open("rb") as handle:
                for line_number, raw_line in enumerate(handle, 1):
                    if not raw_line.strip():
                        continue
                    row = json.loads(raw_line.decode("utf-8"))
                    if not isinstance(row, dict):
                        raise ValueError(f"QA record is not an object: {path}:{line_number}")
                    video_id = str(row.get("video_id", ""))
                    split = splits.get(video_id)
                    if not isinstance(split, str):
                        raise ValueError(
                            f"Cannot resolve split for {video_id}: {path}:{line_number}"
                        )
                    if row.get("split") != split or row.get("dataset_id") != dataset:
                        raise ValueError(
                            "QA dataset or split differs from frozen assignment: "
                            f"{path}:{line_number}"
                        )
                    _validate_source_record(row, path, line_number)
                    yield QaSourceRecord(
                        dataset=dataset,
                        split=split,
                        source_path=path,
                        line_number=line_number,
                        source_digest=source_record_digest(raw_line),
                        data=row,
                    )

    def select_records(
        self,
        *,
        datasets: Iterable[str],
        splits: Iterable[str],
        protocols: Iterable[str],
        stages: Iterable[str],
        video_ids: Iterable[str] | None = None,
        max_videos: int | None = None,
        response_types: Iterable[str] = ("single_choice", "numeric_interval"),
    ) -> list[QaSourceRecord]:
        split_set = set(splits)
        protocol_set = set(protocols)
        stage_set = set(stages)
        video_set = set(video_ids or [])
        response_type_set = set(response_types)
        records = [
            record
            for record in self.iter_records(datasets)
            if record.split in split_set
            and str(record.data["protocol"]) in protocol_set
            and record_stage(record.data) in stage_set
            and str(record.data.get("response_type")) in response_type_set
            and (not video_set or str(record.data["video_id"]) in video_set)
        ]
        if max_videos is not None:
            selected_videos = sorted({str(record.data["video_id"]) for record in records})[:max_videos]
            selected_video_set = set(selected_videos)
            records = [record for record in records if str(record.data["video_id"]) in selected_video_set]
        records.sort(key=_record_sort_key)
        return records

    def records_by_qa_id(self, datasets: Iterable[str] | None = None) -> dict[str, QaSourceRecord]:
        result: dict[str, QaSourceRecord] = {}
        for record in self.iter_records(datasets):
            if record.qa_id in result:
                raise ValueError(f"Duplicate qa_id in formal QA files: {record.qa_id}")
            result[record.qa_id] = record
        return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL record is not an object: {path}:{line_number}")
            rows.append(row)
    return rows


def _validate_source_record(row: dict[str, Any], path: Path, line_number: int) -> None:
    required = ("qa_id", "video_id", "protocol", "chain_id", "query", "question", "response_type")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"QA record is missing {missing}: {path}:{line_number}")
    if row.get("protocol") == "P1" and record_stage(row) == "S5":
        raise ValueError(f"P1 S5 has been removed; P1 must end at S4: {path}:{line_number}")
    response_type = row["response_type"]
    if response_type == "free_text":
        raise ValueError(f"Free-text QA is not enabled in benchmark v1.5: {path}:{line_number}")
    elif response_type in {"single_choice", "numeric_interval"}:
        choices = row.get("choices")
        if not isinstance(choices, dict) or row.get("answer") not in choices:
            raise ValueError(f"QA answer is not present in choices: {path}:{line_number}")
    else:
        raise ValueError(f"Unsupported QA response_type {response_type!r}: {path}:{line_number}")
    record_stage(row)


def _record_sort_key(record: QaSourceRecord) -> tuple[Any, ...]:
    row = record.data
    return (
        record.dataset,
        str(row["video_id"]),
        PROTOCOL_ORDER.get(str(row["protocol"]), 99),
        str(row["chain_id"]),
        int(row.get("step", 0)),
        int((row.get("cot") or {}).get("stage_item_index", 0)),
        str(row["qa_id"]),
    )
