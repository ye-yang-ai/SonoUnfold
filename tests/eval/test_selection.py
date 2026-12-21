from __future__ import annotations

from pathlib import Path

import pytest

from usvqa.eval import selection as selection_module


def _suite(selection: dict[str, object]) -> dict[str, object]:
    return {
        "suite_id": "pilot",
        "purpose": "pilot",
        "split": "test",
        "languages": ["en"],
        "release_policy": {"allowed_statuses": ["final"]},
        "selection": selection,
    }


def test_per_dataset_selection_prioritizes_protocol_coverage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    release = {
        "release_id": "release",
        "release_fingerprint": "a" * 64,
        "data_release_digest": "b" * 64,
        "release_status": "final",
        "split": "test",
    }
    questions = [
        {"qa_id": "qa1", "sample_id": "sample_a", "dataset_id": "d1", "protocol": "P1", "stage": "S1", "response_type": "single_choice"},
        {"qa_id": "qa2", "sample_id": "sample_a", "dataset_id": "d1", "protocol": "P2", "stage": "S1", "response_type": "single_choice"},
        {"qa_id": "qa3", "sample_id": "sample_b", "dataset_id": "d1", "protocol": "P1", "stage": "S1", "response_type": "single_choice"},
        {"qa_id": "qa4", "sample_id": "sample_c", "dataset_id": "d2", "protocol": "P1", "stage": "S1", "response_type": "single_choice"},
        {"qa_id": "qa5", "sample_id": "sample_c", "dataset_id": "d2", "protocol": "P2", "stage": "S1", "response_type": "single_choice"},
        {"qa_id": "qa6", "sample_id": "sample_d", "dataset_id": "d2", "protocol": "P1", "stage": "S1", "response_type": "single_choice"},
        {"qa_id": "qa7", "sample_id": "sample_d", "dataset_id": "d2", "protocol": "P2", "stage": "S1", "response_type": "single_choice"},
    ]
    monkeypatch.setattr(
        selection_module, "load_verified_release_manifest", lambda *args, **kwargs: release
    )
    monkeypatch.setattr(
        selection_module,
        "_read_jsonl",
        lambda path: questions if path.name == "test.en.jsonl" else [],
    )
    monkeypatch.setattr(
        selection_module, "validate_selection_manifest", lambda **kwargs: None
    )

    manifest = selection_module.build_selection_manifest(
        repo_root=tmp_path,
        release_root=tmp_path / "release",
        suite=_suite(
            {
                "policy": selection_module.PER_DATASET_POLICY,
                "datasets": ["d1", "d2"],
                "protocols": ["P1", "P2"],
                "stages": ["S1"],
                "response_types": ["single_choice"],
                "max_samples_per_protocol": None,
                "max_samples_per_dataset": 1,
            }
        ),
    )

    assert manifest["sample_ids"] == ["sample_a", "sample_c"]
    assert manifest["qa_ids"] == ["qa1", "qa2", "qa4", "qa5"]
    assert manifest["counts"] == {
        "samples": 2,
        "static_questions": 4,
        "p3_instances": 0,
    }


@pytest.mark.parametrize(
    ("policy", "maximum", "maximum_per_dataset", "message"),
    [
        (selection_module.PER_PROTOCOL_POLICY, None, 1, "cannot set"),
        (selection_module.PER_DATASET_POLICY, None, None, "requires"),
        (selection_module.PER_DATASET_POLICY, 1, 1, "cannot set"),
    ],
)
def test_selection_policy_rejects_mismatched_limits(
    policy: str,
    maximum: int | None,
    maximum_per_dataset: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        selection_module._selection_limits(
            {
                "policy": policy,
                "max_samples_per_protocol": maximum,
                "max_samples_per_dataset": maximum_per_dataset,
            }
        )
