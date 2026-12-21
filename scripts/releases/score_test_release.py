#!/usr/bin/env python3
"""Score predictions against a self-contained UTEval 1.5 release."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


OBJECTIVE_RESPONSE_TYPES = {"single_choice", "numeric_interval"}
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_RELEASE_ROOT = (
    SCRIPT_PATH.parents[1]
    if SCRIPT_PATH.parent.name == "evaluation"
    else REPO_ROOT / "data/releases/uteval_v1.5_test_public"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-root",
        type=Path,
        default=DEFAULT_RELEASE_ROOT,
        help="Release directory (default: the containing release package).",
    )
    parser.add_argument("--language", choices=("en", "zh"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--compiled-inputs",
        type=Path,
        default=None,
        help="Optional compiled_inputs.jsonl used to resolve permuted choice IDs.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(row)
    return rows


def displayed_choices_index(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        qa_id = str(row.get("qa_id", ""))
        choices = (row.get("model_input") or {}).get("choices")
        if not qa_id or not isinstance(choices, dict):
            raise ValueError(f"Invalid compiled input row for QA: {qa_id!r}")
        if qa_id in result:
            raise ValueError(f"Duplicate compiled input QA: {qa_id}")
        result[qa_id] = choices
    return result


def release_split(release_root: Path) -> str:
    manifest = release_root / "release.json"
    if manifest.is_file():
        value = json.loads(manifest.read_text(encoding="utf-8")).get("split", "test")
        if value in {"train", "test"}:
            return value
    return "test"


def _normalized_choice(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text.upper() if text else None


def _displayed_gold_answer(
    question: dict[str, Any],
    gold: dict[str, Any],
    displayed_choices: dict[str, Any] | None,
) -> str | None:
    source_answer = _normalized_choice(gold.get("answer"))
    if source_answer is None or displayed_choices is None:
        return source_answer
    source_choices = question.get("choices", {})
    if source_answer not in source_choices:
        raise ValueError(
            f"Gold answer is not a source choice for {question['qa_id']}: {source_answer}"
        )
    answer_text = source_choices[source_answer]
    matches = [
        _normalized_choice(choice_id)
        for choice_id, choice_text in displayed_choices.items()
        if choice_text == answer_text
    ]
    if len(matches) != 1 or matches[0] is None:
        raise ValueError(
            f"Cannot map gold answer into displayed choices for {question['qa_id']}"
        )
    return matches[0]


def _prediction_index(
    rows: Iterable[dict[str, Any]],
    known_qa_ids: set[str],
    known_p3_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    qa_predictions: dict[str, dict[str, Any]] = {}
    gate_predictions: dict[str, dict[str, Any]] = {}
    for row in rows:
        record_type = row.get("record_type", "qa_prediction")
        if record_type == "p3_gate_result":
            p3_id = str(row.get("p3_id", ""))
            if p3_id not in known_p3_ids:
                raise ValueError(f"Unknown p3_id in predictions: {p3_id!r}")
            if p3_id in gate_predictions:
                raise ValueError(f"Duplicate P3 gate result: {p3_id}")
            gate_predictions[p3_id] = row
            continue
        if record_type != "qa_prediction":
            raise ValueError(f"Unsupported prediction record_type: {record_type!r}")
        qa_id = str(row.get("qa_id", ""))
        if qa_id not in known_qa_ids:
            raise ValueError(f"Unknown qa_id in predictions: {qa_id!r}")
        if qa_id in qa_predictions:
            raise ValueError(f"Duplicate QA prediction: {qa_id}")
        qa_predictions[qa_id] = row
    return qa_predictions, gate_predictions


def _objective_result(
    question: dict[str, Any],
    gold: dict[str, Any],
    prediction: dict[str, Any] | None,
    displayed_choices: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gold_answer = _displayed_gold_answer(question, gold, displayed_choices)
    valid_choices = displayed_choices if displayed_choices is not None else question.get("choices", {})
    status = "missing"
    predicted = None
    if prediction is not None:
        status = str(prediction.get("status", "answered"))
        predicted = _normalized_choice(prediction.get("prediction"))
        if status == "completed":
            status = "answered" if prediction.get("parse_status", "ok") == "ok" else "invalid"
        if status == "answered":
            if predicted is None or predicted not in valid_choices:
                status = "invalid"
        elif status != "failed":
            status = "invalid"
    correct = status == "answered" and predicted == gold_answer
    return {
        "schema_version": "usvqa.release_item_result.v1",
        "qa_id": question["qa_id"],
        "dataset_id": question["dataset_id"],
        "protocol": question["protocol"],
        "stage": question["stage"],
        "response_type": question["response_type"],
        "status": status,
        "prediction": predicted,
        "gold_answer": gold_answer,
        "correct": correct,
        "scored": True,
    }


def _free_text_result(
    question: dict[str, Any],
    prediction: dict[str, Any] | None,
) -> dict[str, Any]:
    status = "missing" if prediction is None else str(prediction.get("status", "answered"))
    if status not in {"answered", "failed", "missing"}:
        status = "invalid"
    return {
        "schema_version": "usvqa.release_item_result.v1",
        "qa_id": question["qa_id"],
        "dataset_id": question["dataset_id"],
        "protocol": question["protocol"],
        "stage": question["stage"],
        "response_type": question["response_type"],
        "status": status,
        "prediction": None if prediction is None else prediction.get("prediction"),
        "correct": None,
        "scored": False,
        "unscored_reason": "requires_rubric_judge",
    }


def _metrics_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
    objective = [row for row in rows if row["scored"]]
    free_text = [row for row in rows if not row["scored"]]
    statuses = Counter(str(row["status"]) for row in rows)
    correct = sum(bool(row["correct"]) for row in objective)
    result: dict[str, Any] = {
        "item_count": len(rows),
        "objective_count": len(objective),
        "free_text_requires_judge_count": len(free_text),
        "correct_count": correct,
        "accuracy": correct / len(objective) if objective else None,
        "status_counts": dict(sorted(statuses.items())),
    }
    result["macro_f1"] = _macro_f1(objective)
    return result


def _macro_f1(rows: list[dict[str, Any]]) -> float | None:
    labels = sorted({str(row["gold_answer"]) for row in rows})
    if not labels:
        return None
    scores = []
    for label in labels:
        tp = sum(row["gold_answer"] == label and row["prediction"] == label for row in rows)
        fp = sum(row["gold_answer"] != label and row["prediction"] == label for row in rows)
        fn = sum(row["gold_answer"] == label and row["prediction"] != label for row in rows)
        denominator = 2 * tp + fp + fn
        scores.append((2 * tp / denominator) if denominator else 0.0)
    return sum(scores) / len(scores)


def _breakdowns(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[field])].append(row)
    return {key: _metrics_for(grouped[key]) for key in sorted(grouped)}


def _score_gates(
    events: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    per_event = []
    for event in events:
        p3_id = str(event["p3_id"])
        prediction = predictions.get(p3_id)
        frame = None if prediction is None else prediction.get("predicted_trigger_frame")
        frame = int(frame) if isinstance(frame, int) or (isinstance(frame, str) and frame.isdigit()) else None
        window = event.get("valid_detection_window")
        status = str(event.get("status"))
        if status == "present":
            start = int(window["start_frame"]) if isinstance(window, dict) else None
            end = int(window["end_frame"]) if isinstance(window, dict) else None
            outcome = "miss" if frame is None else "true_positive" if start <= frame <= end else "false_alarm"
            delay = None if frame is None or event.get("confirmation_frame") is None else frame - int(event["confirmation_frame"])
        else:
            outcome = "true_negative" if frame is None else "false_positive"
            delay = None
        per_event.append({"p3_id": p3_id, "predicted_trigger_frame": frame, "outcome": outcome, "delay_frames": delay})
    counts = Counter(row["outcome"] for row in per_event)
    tp = counts["true_positive"]
    fp = counts["false_positive"] + counts["false_alarm"]
    fn = counts["miss"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = None if precision is None or recall is None or precision + recall == 0 else 2 * precision * recall / (precision + recall)
    delays = [row["delay_frames"] for row in per_event if row["outcome"] == "true_positive" and row["delay_frames"] is not None]
    return {
        "submitted_count": len(predictions),
        "event_count": len(events),
        "outcome_counts": dict(sorted(counts.items())),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_detection_delay_frames": sum(delays) / len(delays) if delays else None,
        "per_event": per_event,
    }


def score_release(
    release_root: Path,
    language: str,
    predictions_path: Path,
    qa_ids: set[str] | None = None,
    displayed_choices_by_qa: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    split = release_split(release_root)
    questions = read_jsonl(release_root / f"questions/{split}.{language}.jsonl")
    gold_rows = read_jsonl(release_root / f"gold/answers.{language}.jsonl")
    events = read_jsonl(release_root / "gold/p3_events.jsonl")
    if qa_ids is not None:
        questions = [row for row in questions if str(row["qa_id"]) in qa_ids]
        gold_rows = [row for row in gold_rows if str(row["qa_id"]) in qa_ids]
        p3_ids = {str(row["p3_id"]) for row in questions if row.get("p3_id")}
        events = [row for row in events if str(row["p3_id"]) in p3_ids]
    gold = {str(row["qa_id"]): row for row in gold_rows}
    if [row["qa_id"] for row in questions] != [row["qa_id"] for row in gold_rows]:
        raise ValueError("Question and gold QA IDs/order differ")
    qa_predictions, gate_predictions = _prediction_index(
        read_jsonl(predictions_path),
        {str(row["qa_id"]) for row in questions},
        {str(row["p3_id"]) for row in events},
    )
    results = []
    for question in questions:
        qa_id = str(question["qa_id"])
        answer = gold[qa_id]
        prediction = qa_predictions.get(qa_id)
        if question["response_type"] in OBJECTIVE_RESPONSE_TYPES:
            displayed_choices = (
                None
                if displayed_choices_by_qa is None
                else displayed_choices_by_qa.get(qa_id)
            )
            if displayed_choices_by_qa is not None and displayed_choices is None:
                raise ValueError(f"Compiled input choices are missing QA: {qa_id}")
            results.append(
                _objective_result(question, answer, prediction, displayed_choices)
            )
        else:
            results.append(_free_text_result(question, prediction))
    gate_metrics = _score_gates(events, gate_predictions) if gate_predictions else {
        "status": "not_submitted",
        "submitted_count": 0,
        "event_count": len(events),
    }
    metrics = {
        "schema_version": "usvqa.release_metric_result.v1",
        "language": language,
        "split": split,
        "prediction_file": predictions_path.name,
        "overall": _metrics_for(results),
        "by_protocol": _breakdowns(results, "protocol"),
        "by_stage": _breakdowns(results, "stage"),
        "by_dataset": _breakdowns(results, "dataset_id"),
        "by_response_type": _breakdowns(results, "response_type"),
        "p3_gate": gate_metrics,
    }
    return metrics, results


def _json_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.6f}"
    return str(value)


def _report(metrics: dict[str, Any]) -> str:
    overall = metrics["overall"]
    lines = [
        "# USVQA Score Report",
        "",
        f"- Language: `{metrics['language']}`",
        f"- Objective accuracy: {_json_value(overall['accuracy'])}",
        f"- Objective macro-F1: {_json_value(overall['macro_f1'])}",
        f"- Correct/objective: {overall['correct_count']}/{overall['objective_count']}",
        f"- Free-text requiring rubric judge: {overall['free_text_requires_judge_count']}",
        "",
        "## Protocol Breakdown",
        "",
        "| Protocol | Objective | Correct | Accuracy | Free text |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, value in metrics["by_protocol"].items():
        lines.append(
            f"| {key} | {value['objective_count']} | {value['correct_count']} | "
            f"{_json_value(value['accuracy'])} | {value['free_text_requires_judge_count']} |"
        )
    lines.extend(["", "Missing, failed, and invalid objective predictions remain in the denominator.", ""])
    return "\n".join(lines)


def write_outputs(
    output_dir: Path,
    metrics: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    allow_existing: bool = False,
) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not allow_existing:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "per_item_results.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    (output_dir / "score_report.md").write_text(_report(metrics), encoding="utf-8")


def main() -> int:
    args = parse_args()
    displayed_choices_by_qa = (
        None
        if args.compiled_inputs is None
        else displayed_choices_index(args.compiled_inputs.resolve())
    )
    metrics, results = score_release(
        args.release_root.resolve(),
        args.language,
        args.predictions.resolve(),
        qa_ids=None if displayed_choices_by_qa is None else set(displayed_choices_by_qa),
        displayed_choices_by_qa=displayed_choices_by_qa,
    )
    write_outputs(args.output_dir.resolve(), metrics, results)
    print(json.dumps(metrics["overall"], ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
