"""Rule-derived P1 QA generation for COVIDx-US."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from usvqa.datasets.lung_p1.qa import LungP1Spec, build_lung_p1_qa


DATASET_ID = "covidx_us"
DEFAULT_PROFILE_ID = "covidx_us_p1_compact_v1"


def _metadata_value(by_type: dict[str, list[dict[str, Any]]], label: str) -> str | None:
    rows = [row for row in by_type.get("video_metadata", []) if row.get("label") == label]
    if len(rows) != 1:
        return None
    value = (rows[0].get("annotation") or {}).get("value")
    return str(value).strip() if value is not None else None


def _split_group(video: dict[str, Any], by_type: dict[str, list[dict[str, Any]]]) -> str:
    source = _metadata_value(by_type, "source")
    patient = _metadata_value(by_type, "patient")
    if source and patient:
        return f"source:{source.casefold()}|patient:{patient.casefold()}"
    return f"video:{video['video_id']}"


SPEC = LungP1Spec(
    dataset_id=DATASET_ID,
    default_profile_id=DEFAULT_PROFILE_ID,
    split_group_resolver=_split_group,
)


def build_covidx_us_qa(repo_root: Path, **kwargs: Any) -> dict[str, Any]:
    return build_lung_p1_qa(repo_root, SPEC, **kwargs)
