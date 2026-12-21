"""Rule-derived P1 QA generation for COVID-BLUeS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from usvqa.datasets.lung_p1.qa import LungP1Spec, build_lung_p1_qa


DATASET_ID = "covid_blues"
DEFAULT_PROFILE_ID = "covid_blues_p1_compact_v1"


def _split_group(video: dict[str, Any], _: dict[str, list[dict[str, Any]]]) -> str:
    patient_id = str(video.get("patient_id") or "").strip()
    return f"patient:{patient_id}" if patient_id else f"video:{video['video_id']}"


SPEC = LungP1Spec(
    dataset_id=DATASET_ID,
    default_profile_id=DEFAULT_PROFILE_ID,
    split_group_resolver=_split_group,
)


def build_covid_blues_qa(repo_root: Path, **kwargs: Any) -> dict[str, Any]:
    return build_lung_p1_qa(repo_root, SPEC, **kwargs)
