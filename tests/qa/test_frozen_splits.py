from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from usvqa.qa.frozen_splits import frozen_splits


def test_frozen_split_join_preserves_assignment_and_rejects_missing_and_digest(tmp_path):
    rows = [{"dataset_id": "d", "video_id": "a", "group_id": "g", "data_split": "test"},
            {"dataset_id": "d", "video_id": "b", "group_id": "g", "data_split": "test"}]
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    path = tmp_path / "assignment.jsonl"; path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    result = frozen_splits(tmp_path, "d", [{"video_id": "b"}, {"video_id": "a"}], assignment_path=path, expected_digest=digest)
    assert [(item["video_id"], item["split"]) for item in result] == [("a", "test"), ("b", "test")]
    with pytest.raises(ValueError, match="missing"):
        frozen_splits(tmp_path, "d", [{"video_id": "unknown"}], assignment_path=path, expected_digest=digest)
    with pytest.raises(ValueError, match="digest mismatch"):
        frozen_splits(tmp_path, "d", [], assignment_path=path, expected_digest="0" * 64)
    with pytest.raises(ValueError, match="Duplicate video"):
        frozen_splits(tmp_path, "d", [{"video_id": "a"}, {"video_id": "a"}], assignment_path=path, expected_digest=digest)


def test_frozen_split_join_rejects_cross_split_group_and_duplicates(tmp_path):
    path = tmp_path / "assignment.jsonl"
    for rows, message in [
        ([{"dataset_id":"d","video_id":"a","group_id":"g","data_split":"train"},
          {"dataset_id":"d","video_id":"b","group_id":"g","data_split":"test"}], "crosses splits"),
        ([{"dataset_id":"d","video_id":"a","group_id":"g","data_split":"train"},
          {"dataset_id":"d","video_id":"a","group_id":"g","data_split":"train"}], "Duplicate frozen")]:
        raw = b"".join((json.dumps(row)+"\n").encode() for row in rows); path.write_bytes(raw)
        with pytest.raises(ValueError, match=message):
            frozen_splits(tmp_path, "d", [], assignment_path=path, expected_digest=hashlib.sha256(raw).hexdigest())


def test_repository_frozen_split_artifact_matches_documented_digest():
    root = Path(__file__).resolve().parents[2]
    result = frozen_splits(root, "brachial_plexus_us", [{"video_id":"brachial_plexus_us__butterfly__b240"}])
    assert result[0]["split"] in {"train", "test"}


def test_iugc_profiles_accept_only_frozen_benchmark_split_names():
    from usvqa.datasets.maternal_fetal_iugc2024.qa import _resolve_profile
    root = Path(__file__).resolve().parents[2]
    test_id, _ = _resolve_profile(root, None, {"test"}, None)
    train_id, _ = _resolve_profile(root, None, {"train"}, None)
    assert "val_test" in test_id
    assert "train" in train_id
    with pytest.raises(ValueError, match="single benchmark split"):
        _resolve_profile(root, None, {"val"}, None)


def test_iugc_source_split_matches_frozen_assignment():
    from usvqa.qa.jsonl import read_jsonl
    root = Path(__file__).resolve().parents[2]
    videos = read_jsonl(root / "data/manifests/frames_v1/maternal_fetal_iugc2024/videos.jsonl")
    assigned = {row["video_id"]: row["split"] for row in frozen_splits(root, "maternal_fetal_iugc2024", videos)}
    assert all(assigned[row["video_id"]] == ("train" if row["split"] == "train" else "test")
               for row in videos)
