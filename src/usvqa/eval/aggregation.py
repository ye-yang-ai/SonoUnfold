"""Metric aggregation over scored runtime entries."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable


def aggregate_entries(entries: Iterable[dict[str, Any]]) -> tuple[dict[str, int], dict[str, float | None]]:
    rows = list(entries)
    selected = len(rows)
    counts = {
        "selected_items": selected,
        "prediction_records": sum(row["prediction"] is not None for row in rows),
        "scored_items": selected,
        "correct_items": sum(bool(row["correct"]) for row in rows),
        "api_failures": sum(row["failure_kind"] == "api" for row in rows),
        "parse_failures": sum(row["failure_kind"] == "parse" for row in rows),
        "missing_predictions": sum(row["failure_kind"] == "missing" for row in rows),
        "n_default_incorrect": sum(row["failure_kind"] == "default_incorrect" for row in rows),
    }
    if selected == 0:
        return counts, {
            "accuracy": None,
            "macro_f1": None,
            "format_compliance_rate": None,
            "parse_failure_rate": None,
            "api_failure_rate": None,
            "missing_prediction_rate": None,
        }
    metrics = {
        "accuracy": counts["correct_items"] / selected,
        "macro_f1": _macro_f1(rows),
        "format_compliance_rate": sum(row["failure_kind"] is None for row in rows) / selected,
        "parse_failure_rate": counts["parse_failures"] / selected,
        "api_failure_rate": counts["api_failures"] / selected,
        "missing_prediction_rate": counts["missing_predictions"] / selected,
    }
    return counts, metrics


def build_breakdowns(
    entries: list[dict[str, Any]],
    dimensions: tuple[str, ...] = ("dataset", "protocol", "stage", "template_id"),
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for dimension in dimensions:
        values = sorted({str(entry[dimension]) for entry in entries})
        for value in values:
            subset = [entry for entry in entries if str(entry[dimension]) == value]
            counts, metrics = aggregate_entries(subset)
            result.append(
                {
                    "dimensions": {dimension: value},
                    "counts": counts,
                    "metrics": metrics,
                }
            )
    p3_rows = [entry for entry in entries if entry.get("p3_gate_outcome") is not None]
    for outcome, stage in sorted(
        {(str(entry["p3_gate_outcome"]), str(entry["stage"])) for entry in p3_rows}
    ):
        subset = [
            entry
            for entry in p3_rows
            if str(entry["p3_gate_outcome"]) == outcome and str(entry["stage"]) == stage
        ]
        counts, metrics = aggregate_entries(subset)
        result.append(
            {
                "dimensions": {"p3_gate_outcome": outcome, "stage": stage},
                "counts": counts,
                "metrics": metrics,
            }
        )
    return result


def _macro_f1(rows: list[dict[str, Any]]) -> float:
    labels = sorted({str(row["gold"]) for row in rows})
    scores: list[float] = []
    for label in labels:
        true_positive = sum(row["gold"] == label and row["predicted"] == label for row in rows)
        false_positive = sum(row["gold"] != label and row["predicted"] == label for row in rows)
        false_negative = sum(row["gold"] == label and row["predicted"] != label for row in rows)
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else (2 * true_positive) / denominator)
    return sum(scores) / len(scores) if scores else 0.0


def answer_distribution(entries: Iterable[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[field]) for row in entries if row[field] is not None).items()))
