import json

import pytest

from usvqa.runtime.benchmark_loader import BenchmarkLoader
from usvqa.runtime.hashing import formal_p3_instance_source_digest, formal_qa_source_digest
from usvqa.runtime.p3_loader import P3BenchmarkLoader


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_loaders_reject_old_version(tmp_path):
    for loader in (BenchmarkLoader, P3BenchmarkLoader):
        with pytest.raises(ValueError, match="1.5"):
            loader(tmp_path, "1.4")
    for digest in (formal_qa_source_digest, formal_p3_instance_source_digest):
        with pytest.raises(ValueError, match="1.5"):
            digest(tmp_path, "1.4")


def test_formal_qa_uses_current_directory_and_frozen_split(tmp_path, monkeypatch):
    qa_path = tmp_path / "data/annotations/benchmark_v1.5/qa/example/qa.en.jsonl"
    video_path = tmp_path / "data/manifests/frames_v1/example/videos.jsonl"
    write_jsonl(video_path, [{"video_id": "v1"}])
    row = {"qa_id": "q1", "video_id": "v1", "dataset_id": "example", "split": "test",
           "protocol": "P1", "chain_id": "c", "query": {}, "question": "Q?",
           "response_type": "single_choice", "choices": {"A": "yes"}, "answer": "A", "skill": "S1"}
    write_jsonl(qa_path, [row])
    monkeypatch.setattr("usvqa.runtime.benchmark_loader.frozen_splits",
                        lambda root, dataset, videos: [{"video_id": "v1", "split": "test"}])
    loader = BenchmarkLoader(tmp_path, language="en")
    assert loader.datasets() == ["example"]
    assert list(loader.iter_records())[0].split == "test"
    assert len(loader.qa_source_digest()) == 64
    row["split"] = "train"
    write_jsonl(qa_path, [row])
    with pytest.raises(ValueError, match="frozen assignment"):
        list(loader.iter_records())


def test_formal_qa_does_not_fall_back_to_record_split(tmp_path, monkeypatch):
    path = tmp_path / "data/annotations/benchmark_v1.5/qa/example/qa.en.jsonl"
    write_jsonl(path, [{"video_id": "unassigned", "split": "test"}])
    loader = BenchmarkLoader(tmp_path, language="en")
    monkeypatch.setattr(loader, "split_map", lambda dataset: {})
    with pytest.raises(ValueError, match="Cannot resolve split"):
        list(loader.iter_records())
