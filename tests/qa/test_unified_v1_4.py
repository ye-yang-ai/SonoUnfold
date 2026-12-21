from __future__ import annotations

import pytest

from usvqa.qa.chains import STAGE_ORDERS
from usvqa.qa.unified_v1_4 import (
    _merge_derived_metadata,
    audit_asset_directories,
    audit_bilingual,
    release_fingerprint,
)


def _row(language: str) -> dict[str, object]:
    return {
        "qa_id": "dataset__video__p1_s1",
        "video_id": "dataset__video",
        "template_id": "p1_s1",
        "protocol": "P1",
        "chain_id": "dataset__video__p1",
        "step": 1,
        "response_type": "single_choice",
        "choices": {"A": "yes" if language == "en" else "是", "B": "no" if language == "en" else "否"},
        "answer": "A",
    }


def test_protocol_stage_orders_remove_only_p1_s5() -> None:
    assert STAGE_ORDERS["P1"] == ("S1", "S2", "S3", "S4")
    assert STAGE_ORDERS["P2"] == ("S1", "S2", "S3", "S4", "S5")
    assert STAGE_ORDERS["P3"] == ("S1", "S2", "S3", "S4", "S5")


def test_bilingual_audit_accepts_translated_text_with_stable_structure() -> None:
    class Fixture:
        def __init__(self, row: dict[str, object]) -> None:
            self.rows = [row]

    assert audit_bilingual(Fixture(_row("en")), Fixture(_row("zh")))["status"] == "passed"  # type: ignore[arg-type]


def test_bilingual_audit_rejects_objective_answer_drift() -> None:
    en = _row("en")
    zh = _row("zh")
    zh["answer"] = "B"

    class Fixture:
        def __init__(self, row: dict[str, object]) -> None:
            self.rows = [row]

    with pytest.raises(ValueError, match="objective answer"):
        audit_bilingual(Fixture(en), Fixture(zh))  # type: ignore[arg-type]


def test_release_fingerprint_ignores_freeze_time_and_own_digest() -> None:
    first = {"frozen_at": "2026-01-01T00:00:00+00:00", "release_fingerprint": "0" * 64, "x": 1}
    second = {"frozen_at": "2026-02-01T00:00:00+00:00", "release_fingerprint": "f" * 64, "x": 1}
    assert release_fingerprint(first) == release_fingerprint(second)


def test_unified_merge_keeps_canonical_content_and_only_inherits_derived_metadata() -> None:
    canonical = {
        "qa_id": "dataset__video__p1_s1",
        "question": "current canonical question",
        "runtime_input": {"input_mode": "full_video"},
    }
    previous = {
        "qa_id": canonical["qa_id"],
        "question": "stale merged question",
        "data_split": "test",
        "split": "test",
        "runtime_input": {
            "input_mode": "stale",
            "frame_dir": "data/raw/dataset/frames/video",
        },
    }

    result = _merge_derived_metadata([canonical], [previous])[0]

    assert result["question"] == "current canonical question"
    assert result["split"] == result["data_split"] == "test"
    assert result["runtime_input"] == {
        "input_mode": "full_video",
        "frame_dir": "data/raw/dataset/frames/video",
    }


def test_asset_audit_rejects_unreferenced_files_across_release(tmp_path) -> None:
    asset = tmp_path / "data/annotations/benchmark_v1.4/brachial_plexus_us/assets/p3/set/C.png"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"unused")

    class Fixture:
        rows: list[dict[str, object]] = []

    artifacts = {"en": Fixture(), "zh": Fixture()}
    with pytest.raises(ValueError, match="unreferenced"):
        audit_asset_directories(tmp_path, artifacts)  # type: ignore[arg-type]


def test_asset_audit_can_prune_unreferenced_generated_files(tmp_path) -> None:
    asset = tmp_path / "data/annotations/benchmark_v1.4/brachial_plexus_us/assets/p3/set/C.png"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"unused")

    class Fixture:
        rows: list[dict[str, object]] = []

    report = audit_asset_directories(
        tmp_path,
        {"en": Fixture(), "zh": Fixture()},  # type: ignore[arg-type]
        prune_unreferenced=True,
    )
    assert report["status"] == "passed"
    assert report["materialized_file_count"] == 0
    assert not asset.exists()
