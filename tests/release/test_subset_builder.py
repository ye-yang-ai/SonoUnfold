from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from usvqa.release.subset_builder import (
    _copy_static_payload,
    _filter_rows,
    subset_counts,
)


def test_filter_rows_preserves_parent_order() -> None:
    rows = [{"qa_id": "q3"}, {"qa_id": "q1"}, {"qa_id": "q2"}]

    assert _filter_rows(rows, key="qa_id", selected_ids={"q1", "q3"}) == [
        {"qa_id": "q3"},
        {"qa_id": "q1"},
    ]


def test_subset_counts_include_dynamic_p3_registration() -> None:
    questions = [
        {"protocol": "P1", "response_type": "single_choice"},
        {"protocol": "P2", "response_type": "single_choice"},
    ]
    samples = [
        {"dataset_id": "dataset_a"},
        {"dataset_id": "dataset_b"},
    ]
    protocols = [
        {"s_chain_template_ids": ["s1", "s2"]},
        {"s_chain_template_ids": ["s1"]},
    ]

    counts = subset_counts(questions, samples, protocols)

    assert counts["questions"] == {"en": 2, "zh": 2}
    assert counts["p3_instances"] == 2
    assert counts["p3_registered_questions_per_language"] == 5
    assert counts["registered_questions_per_language"] == 7
    assert counts["by_dataset"] == {"dataset_a": 1, "dataset_b": 1}


def test_static_copy_does_not_inherit_parent_prompt_snapshot(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    release = tmp_path / "release"
    prompt = parent / "evaluation/prompts/canonical/p4/direct/en/prompt.yaml"
    schema = parent / "schemas/question.schema.json"
    prompt.parent.mkdir(parents=True)
    schema.parent.mkdir(parents=True)
    prompt.write_text("stale parent prompt", encoding="utf-8")
    schema.write_text("{}", encoding="utf-8")

    _copy_static_payload(parent, release)

    assert not (release / "evaluation/prompts").exists()
    copied_schema = release / "schemas/question.schema.json"
    assert copied_schema.read_text(encoding="utf-8") == "{}"


def test_holdout_release_requires_external_selection() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "scripts/releases/build_test_partition_releases.py",
            "--role",
            "holdout",
            "--dry-run",
        ],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "--holdout-selection is required" in result.stderr
