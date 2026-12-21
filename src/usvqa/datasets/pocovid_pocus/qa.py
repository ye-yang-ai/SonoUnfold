"""Rule-derived P1 QA generation for POCOVID POCUS."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path
from typing import Any

from usvqa.datasets.lung_p1.qa import LungP1Spec, build_lung_p1_qa


DATASET_ID = "pocovid_pocus"
DEFAULT_PROFILE_ID = "pocovid_pocus_p1_compact_v1"
SOURCE_METADATA = Path("data/sources/pocovid_pocus/pocovid/dataset_metadata.csv")
RECORD_RE = re.compile(r"csv_record=(\d+)")


def _source_rows(repo_root: Path) -> dict[int, dict[str, str]]:
    raw = (repo_root / SOURCE_METADATA).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    with io.StringIO(text, newline="") as handle:
        return {index: row for index, row in enumerate(csv.DictReader(handle), start=1)}


def _source_record(video: dict[str, Any]) -> int | None:
    source_metadata = video.get("source_metadata") or {}
    selector = source_metadata.get("selector") if isinstance(source_metadata, dict) else None
    match = RECORD_RE.search(str(selector or ""))
    return int(match.group(1)) if match else None


def _resolver(repo_root: Path):
    rows = _source_rows(repo_root)

    def split_group(video: dict[str, Any], _: dict[str, list[dict[str, Any]]]) -> str:
        record = _source_record(video)
        row = rows.get(record or -1, {})
        source_id = str(row.get("Source ID") or "unknown").strip().casefold()
        patient = str(row.get("Patient ID / Name") or "").strip().casefold()
        if patient:
            return f"source:{source_id}|patient:{patient}"
        url = " ".join(str(row.get("URL (Video Name)") or "").split()).casefold()
        if url:
            digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
            return f"source:{source_id}|url:{digest}"
        return f"video:{video['video_id']}"

    return split_group


def build_pocovid_pocus_qa(repo_root: Path, **kwargs: Any) -> dict[str, Any]:
    spec = LungP1Spec(
        dataset_id=DATASET_ID,
        default_profile_id=DEFAULT_PROFILE_ID,
        split_group_resolver=_resolver(repo_root.resolve()),
        excluded_answer_evidence_types=("segmentation", "feature_presence"),
    )
    return build_lung_p1_qa(repo_root, spec, **kwargs)
