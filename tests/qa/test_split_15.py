from __future__ import annotations

from pathlib import Path

from PIL import Image

from usvqa.qa.split_15 import audit_media, public_id
from usvqa.runtime.schemas import validate_contract


def test_public_ids_are_deterministic_namespaced_and_do_not_leak_group_value():
    first = public_id("split-group", "dataset", "patient:secret")
    assert first == public_id("split-group", "dataset", "patient:secret")
    assert first.startswith("sg_")
    assert "secret" not in first
    assert first != public_id("split-group", "other", "patient:secret")
    assert public_id("release-sample", "dataset", "video").startswith("sample_")


def test_split_schemas_accept_public_contracts(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    row = {
        "schema_version": "uteval_split_assignment.v1",
        "benchmark_version": "1.5",
        "assignment_version": "benchmark_v1.4_train_test_90_10_20261017",
        "dataset_id": "d",
        "video_id": "v",
        "split_group_id": "sg_" + "a" * 24,
        "release_sample_id": "sample_" + "b" * 24,
        "split": "train",
        "assignment_basis": "deterministic_group_hash_90_10",
        "num_frames": 1,
        "canonical_frame_sequence_sha256": "c" * 64,
        "qa_eligible": True,
        "static_qa_pairs_per_language": 1,
        "p3_instances_per_language": 0,
        "p3_registered_qa_pairs_per_language": 0,
    }
    validate_contract(root, "split_assignment", row)
    validate_contract(root, "split_manifest", {
        "schema_version": "uteval_split_manifest.v1",
        "benchmark_version": "1.5",
        "status": "split_final_audited",
        "assignment_version": "benchmark_v1.4_train_test_90_10_20261017",
        "formal_evaluation_split": "test",
        "splits": ["train", "test"],
        "frozen_assignment_sha256": "a" * 64,
        "public_assignment_sha256": "b" * 64,
        "split_statistics_sha256": "c" * 64,
        "split_audit_sha256": "d" * 64,
        "qa_manifest_input_sha256": "e" * 64,
        "qa_git_commit": "f" * 40,
        "split_signer_sha256": "1" * 64,
        "governance_bundle_sha256": "2" * 64,
        "counts": {},
        "release_issued": False,
    })


def test_media_audit_distinguishes_flat_placeholder_from_informative_duplicate(tmp_path: Path):
    paths = {}
    for name, value in (("train-flat", 0), ("test-flat", 0), ("train-content", 20), ("test-content", 20)):
        path = tmp_path / f"{name}.png"
        image = Image.new("L", (16, 16), value)
        if "content" in name:
            image.putpixel((8, 8), 200)
        image.save(path)
        paths[name] = path
    videos = {
        ("d", "train"): {"num_frames": 2},
        ("d", "test"): {"num_frames": 2},
    }
    frames = {
        ("d", "train"): [
            {"frame_index": 0, "path": str(paths["train-flat"])},
            {"frame_index": 1, "path": str(paths["train-content"])},
        ],
        ("d", "test"): [
            {"frame_index": 0, "path": str(paths["test-flat"])},
            {"frame_index": 1, "path": str(paths["test-content"])},
        ],
    }
    report, _ = audit_media(tmp_path, videos, frames, {("d", "train"): "train", ("d", "test"): "test"})
    assert report["flat_frame_digest_cross_split_count"] == 1
    assert report["informative_frame_digest_cross_split_count"] == 1
    assert report["canonical_sequence_digest_cross_split_count"] == 1
