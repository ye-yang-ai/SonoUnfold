from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from usvqa.eval.comparison import (
    cluster_bootstrap_interval,
    exact_mcnemar_p,
    wilson_interval,
)


def test_wilson_interval_contains_observed_accuracy() -> None:
    lower, upper = wilson_interval(58, 108)

    assert lower < 58 / 108 < upper
    assert (lower, upper) == pytest.approx((0.4433455, 0.6281843), abs=1e-6)


def test_cluster_bootstrap_interval_is_deterministic() -> None:
    first = cluster_bootstrap_interval([0.0, 0.5, 1.0], samples=2_000, seed=7)
    second = cluster_bootstrap_interval([0.0, 0.5, 1.0], samples=2_000, seed=7)

    assert first == second
    assert first == pytest.approx((0.0, 1.0))


@pytest.mark.parametrize(
    ("left_only", "right_only", "expected"),
    [(0, 0, 1.0), (5, 0, 0.0625), (3, 3, 1.0)],
)
def test_exact_mcnemar_p(left_only: int, right_only: int, expected: float) -> None:
    assert exact_mcnemar_p(left_only, right_only) == pytest.approx(expected)


def test_reasoning_matrix_report_declares_downstream_scope() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts/eval/summarize_reasoning_matrix.py"
    render_markdown = runpy.run_path(str(script))["_render_markdown"]
    report = render_markdown({"design": {}, "models": []})

    assert "P1 S2-S4" in report
    assert "P2/P3 S2-S5" in report
    assert "P1/P2/P4" not in report


def test_reasoning_matrix_uses_downstream_metrics_not_run_overall() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts/eval/summarize_reasoning_matrix.py"
    combine = runpy.run_path(str(script))["_combine"]

    reports = {}
    for mode, downstream_correct in (
        ("direct", 2),
        ("model_conditioned", 3),
        ("gold_conditioned", 4),
    ):
        reports[mode] = {
            "benchmark_version": "1.5",
            "design": {"reasoning_mode": mode, "paired_items": 999},
            "models": [
                {
                    "model": "m",
                    "correct": 999,
                    "total": 999,
                    "accuracy": 1.0,
                    "macro_f1": 1.0,
                    "format_compliance_rate": 1.0,
                    "parse_failures": 0,
                    "api_failures": 0,
                    "missing_predictions": 0,
                    "reasoning_downstream": {
                        "correct": downstream_correct,
                        "total": 4,
                        "accuracy": downstream_correct / 4,
                        "macro_f1": downstream_correct / 4,
                        "by_protocol": {},
                        "by_protocol_stage": {
                            "P1": {"S2": {"total": 4}},
                        },
                    },
                }
            ],
        }

    row = combine(reports)[0]
    assert row["modes"]["direct"]["correct"] == 2
    assert row["modes"]["model_conditioned"]["correct"] == 3
    assert row["accuracy_delta_vs_direct"]["model_conditioned"] == pytest.approx(0.25)


def test_model_conditioned_comparison_allows_dynamic_execution_subsequences() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts/eval/summarize_stateless_runs.py"
    namespace = runpy.run_path(str(script))
    validate_paired_inputs = namespace["_validate_paired_inputs"]
    pairwise_comparisons = namespace["_pairwise_comparisons"]

    def item(item_id: str) -> dict[str, object]:
        return {"item_id": item_id, "audit": {"input_digest": f"digest-{item_id}"}}

    base_items = [item("w1"), item("w2"), item("w3")]
    common_config = {"prompt": {"reasoning_mode": "model_conditioned", "language": "zh"}}
    runs = [
        {
            "run_dir": Path("model-a"),
            "config": {**common_config, "model": {"name": "model-a"}},
            "base_items": base_items,
            "items": base_items[:1],
            "entries": [{"item_id": "w1", "correct": False}],
        },
        {
            "run_dir": Path("model-b"),
            "config": {**common_config, "model": {"name": "model-b"}},
            "base_items": base_items,
            "items": base_items,
            "entries": [
                {"item_id": "w1", "correct": True},
                {"item_id": "w2", "correct": True},
                {"item_id": "w3", "correct": False},
            ],
        },
    ]

    assert validate_paired_inputs(runs) == "model_conditioned"
    assert pairwise_comparisons(runs) == [
        {
            "model_a": "model-a",
            "model_b": "model-b",
            "paired_items": 1,
            "accuracy_delta_a_minus_b": -1.0,
            "a_correct_b_wrong": 0,
            "a_wrong_b_correct": 1,
            "exact_mcnemar_p_two_sided": 1.0,
        }
    ]
