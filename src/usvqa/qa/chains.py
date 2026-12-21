"""Shared stage-bundle construction for protocol-specific reasoning chains."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


STAGE_ORDERS = {
    "P1": ("S1", "S2", "S3", "S4"),
    "P2": ("S1", "S2", "S3", "S4", "S5"),
    "P3": ("S1", "S2", "S3", "S4", "S5"),
    "P4": ("W1", "W2", "W3"),
}


def stage_name(row: dict[str, Any]) -> str | None:
    """Return the S/W stage encoded by a generated QA record."""
    return row.get("skill") or row.get("forecast_step")


def assign_stage_bundle_dependencies(records: list[dict[str, Any]]) -> None:
    """Attach barrier dependencies and nearest-stage context to generated QA rows.

    Questions in one stage stay independent. Each later stage directly depends
    on every item in the nearest preceding generated stage. The same complete
    stage is the only stage exposed as conditioned context.
    """
    by_chain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_chain[str(row["chain_id"])].append(row)

    for chain_rows in by_chain.values():
        protocol = str(chain_rows[0]["protocol"])
        stage_order = STAGE_ORDERS[protocol]
        stage_rank = {stage: index + 1 for index, stage in enumerate(stage_order)}
        by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in chain_rows:
            stage = stage_name(row)
            if stage not in stage_rank:
                raise ValueError(f"Unsupported stage {stage!r} for protocol {protocol}")
            by_stage[str(stage)].append(row)

        previous_stage_ids: list[str] = []
        for stage in stage_order:
            stage_rows = by_stage.get(stage, [])
            if not stage_rows:
                continue
            stage_rows.sort(
                key=lambda row: (
                    int((row.get("cot") or {}).get("stage_item_order", row.get("step", 0))),
                    int(row.get("step", 0)),
                    str(row.get("qa_id", "")),
                )
            )
            item_count = len(stage_rows)
            for item_index, row in enumerate(stage_rows, start=1):
                cot = dict(row.get("cot") or {})
                cot.update(
                    {
                        "stage": stage,
                        "stage_index": stage_rank[stage],
                        "stage_item_index": item_index,
                        "stage_item_count": item_count,
                        "output_key": str(cot.get("output_key") or row.get("template_id") or row["qa_id"]),
                        "branch_id": str(cot.get("branch_id") or "default"),
                        "propagate_answer": bool(cot.get("propagate_answer", True)),
                        "within_stage_execution": "independent",
                        "stage_transition": "barrier",
                        "context_policy": "previous_valid_stage_only",
                    }
                )
                cot.pop("stage_item_order", None)
                row["cot"] = cot
                row["depends_on"] = list(previous_stage_ids)
                row["context_from"] = list(previous_stage_ids)

            current_stage_ids = [
                str(row["qa_id"])
                for row in stage_rows
            ]
            previous_stage_ids = current_stage_ids


def build_stage_answer_bundle(
    stage_rows: list[dict[str, Any]],
    answer_ids: dict[str, str | None],
    *,
    answer_source: str,
) -> dict[str, Any]:
    """Serialize one completed stage into the runtime CoT context format."""
    if answer_source not in {"model_prediction", "gold_answer"}:
        raise ValueError(f"Unsupported stage-bundle answer source: {answer_source}")
    if not stage_rows:
        raise ValueError("A stage answer bundle requires at least one QA row")
    chain_ids = {row.get("chain_id") for row in stage_rows}
    stages = {stage_name(row) for row in stage_rows}
    if len(chain_ids) != 1 or len(stages) != 1:
        raise ValueError("A stage answer bundle cannot mix chains or stages")

    ordered = sorted(
        stage_rows,
        key=lambda row: int((row.get("cot") or {}).get("stage_item_index", 0)),
    )
    answers: list[dict[str, Any]] = []
    for row in ordered:
        qa_id = str(row["qa_id"])
        answer_id = answer_ids.get(qa_id)
        choices = row.get("choices") or {}
        status = "answered" if answer_id in choices else "missing_or_invalid"
        answers.append(
            {
                "source_qa_id": qa_id,
                "output_key": str((row.get("cot") or {}).get("output_key") or row.get("template_id") or qa_id),
                "answer_id": answer_id,
                "answer_text": choices.get(answer_id),
                "status": status,
            }
        )
    return {
        "chain_id": next(iter(chain_ids)),
        "stage": next(iter(stages)),
        "answer_source": answer_source,
        "answers": answers,
    }
