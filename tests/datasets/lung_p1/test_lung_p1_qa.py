from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import pytest

from usvqa.datasets.covid_blues.qa import build_covid_blues_qa
from usvqa.datasets.covidx_us.qa import build_covidx_us_qa
from usvqa.datasets.pocovid_pocus.qa import build_pocovid_pocus_qa
from usvqa.qa.jsonl import read_jsonl


REPO_ROOT = Path(__file__).parents[3]
Builder = Callable[..., dict[str, Any]]


def _assert_dependency_contract(records: list[dict[str, Any]]) -> None:
    by_chain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_chain[str(row["chain_id"])].append(row)

    for chain_rows in by_chain.values():
        stage_bundles: list[list[dict[str, Any]]] = []
        for row in sorted(chain_rows, key=lambda item: int(item["step"])):
            if not stage_bundles or stage_bundles[-1][0]["skill"] != row["skill"]:
                stage_bundles.append([])
            stage_bundles[-1].append(row)

        for index, bundle in enumerate(stage_bundles):
            expected_dependencies = (
                sorted(str(row["qa_id"]) for row in stage_bundles[index - 1]) if index else []
            )
            for row in bundle:
                assert sorted(row["depends_on"]) == expected_dependencies
                assert sorted(row["context_from"]) == expected_dependencies
                assert not set(row["depends_on"]) & {
                    str(peer["qa_id"]) for peer in bundle
                }


@pytest.mark.parametrize(
    ("builder", "expected_count", "expected_templates", "expected_patterns"),
    [
        (
            build_covid_blues_qa,
            724,
            {
                "p1_s1_scan_context": 362,
                "p1_s3_a_b_line_profile": 362,
            },
            {"S1>S3": 362},
        ),
        (
            build_covidx_us_qa,
            340,
            {
                "p1_s1_probe_type": 170,
                "p1_s1_scan_context": 170,
            },
            {"S1": 170},
        ),
        (
            build_pocovid_pocus_qa,
            532,
            {
                "p1_s1_probe_type": 135,
                "p1_s1_scan_context": 135,
                "p1_s3_a_b_line_profile": 132,
                "p1_s3_consolidation_effusion_profile": 130,
            },
            {"S1>S3": 132, "S1": 3},
        ),
    ],
)
def test_full_generation_is_rule_derived_and_bridges_missing_stages(
    builder: Builder,
    expected_count: int,
    expected_templates: dict[str, int],
    expected_patterns: dict[str, int],
) -> None:
    result = builder(REPO_ROOT)

    assert result["errors"] == []
    assert result["report"]["qa_count"] == expected_count
    assert result["report"]["qa_by_template"] == expected_templates
    assert result["report"]["effective_stage_patterns"] == expected_patterns
    assert len(result["records"]) == len(result["audit_rows"])
    assert all(row["protocol"] == "P1" for row in result["records"])
    assert all(row["query"]["end_of_stream"] for row in result["records"])
    _assert_dependency_contract(result["records"])

    audit_by_id = {str(row["qa_id"]): row for row in result["audit_rows"]}
    for row in result["records"]:
        audit = audit_by_id[str(row["qa_id"])]
        assert row["skill"] != "S5"
        assert row["response_type"] != "free_text"
        assert row["answer"] == audit["choice_permutation"][audit["canonical_answer"]]
        assert row["answer_rule"].endswith(
            f"canonical option {audit['canonical_answer']} to displayed option {row['answer']}."
        )
        assert set(row["choices"]) == {"A", "B", "C", "D"}
        assert row["answer_evidence_ids"]


def test_pocovid_never_uses_mask_derived_answer_evidence() -> None:
    result = build_pocovid_pocus_qa(REPO_ROOT)
    evidence = {
        str(row["evidence_id"]): row
        for row in read_jsonl(
            REPO_ROOT
            / "data/annotations/benchmark_v1.4/_build_artifacts/pocovid_pocus/evidence.jsonl"
        )
    }

    forbidden = {"segmentation", "feature_presence"}
    assert result["errors"] == []
    assert set(result["report"]["excluded_answer_evidence_types"]) == forbidden
    assert all(
        evidence[evidence_id]["evidence_type"] not in forbidden
        for row in result["records"]
        for evidence_id in row["answer_evidence_ids"]
    )


def test_generation_is_deterministic() -> None:
    first = build_covidx_us_qa(REPO_ROOT)
    second = build_covidx_us_qa(REPO_ROOT)

    assert first["records"] == second["records"]
    assert first["splits"] == second["splits"]
    assert first["skipped"] == second["skipped"]
