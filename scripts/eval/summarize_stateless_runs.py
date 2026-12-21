"""Create a rich, paired comparison of completed stateless benchmark runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.aggregation import aggregate_entries  # noqa: E402
from usvqa.eval.comparison import (  # noqa: E402
    cluster_bootstrap_interval,
    exact_mcnemar_p,
    wilson_interval,
)
from usvqa.eval.config import load_jsonl, load_run_config  # noqa: E402
from usvqa.runtime.benchmark_loader import BenchmarkLoader, record_stage  # noqa: E402
from usvqa.runtime.permutation import build_choice_permutation  # noqa: E402


PAIRWISE_FIELDS = [
    "model_a",
    "model_b",
    "paired_items",
    "accuracy_delta_a_minus_b",
    "a_correct_b_wrong",
    "a_wrong_b_correct",
    "exact_mcnemar_p_two_sided",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dirs = [_repo_path(path) for path in args.run_dir]
    output_dir = _repo_path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Comparison output directory already exists: {output_dir}")

    runs = [_load_run(run_dir) for run_dir in run_dirs]
    reasoning_mode = _validate_paired_inputs(runs)
    summaries = [_summarize_run(run) for run in runs]
    summaries.sort(key=lambda row: (-row["accuracy"], row["model"]))
    comparisons = _pairwise_comparisons(runs)
    paired_entries = runs[0]["design_entries"]
    video_clusters = len({entry["video_id"] for entry in paired_entries})
    protocol_counts = dict(sorted(Counter(entry["protocol"] for entry in paired_entries).items()))
    p4_track_counts = dict(
        sorted(Counter(entry["p4_track"] for entry in paired_entries if entry["p4_track"]).items())
    )
    payload = {
        "schema_version": "1.0",
        "benchmark_version": "1.2",
        "design": {
            "paired_items": len(paired_entries),
            "video_clusters": video_clusters,
            "models": len(runs),
            "reasoning_mode": reasoning_mode,
            "language": str(runs[0]["config"]["prompt"]["language"]),
            "protocol_counts": protocol_counts,
            "p4_track_counts": p4_track_counts,
            "confidence_intervals": {
                "item_accuracy": "Wilson 95%; diagnostic because QA from one video are correlated",
                "video_macro_accuracy": (
                    "20,000-replicate percentile bootstrap over "
                    f"{video_clusters} video clusters"
                ),
            },
        },
        "models": summaries,
        "pairwise_mcnemar": comparisons,
    }
    output_dir.mkdir(parents=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_model_csv(output_dir / "comparison.csv", summaries)
    _write_pairwise_csv(output_dir / "pairwise_mcnemar.csv", comparisons)
    (output_dir / "report.md").write_text(
        _render_markdown(
            summaries,
            comparisons,
            reasoning_mode,
            paired_items=len(paired_entries),
            video_clusters=video_clusters,
            protocol_counts=protocol_counts,
            p4_track_counts=p4_track_counts,
        ),
        encoding="utf-8",
    )
    print(f"models={len(summaries)}")
    print(f"paired_items={len(paired_entries)}")
    print(f"output_dir={output_dir}")
    return 0


def _load_run(run_dir: Path) -> dict[str, Any]:
    config = load_run_config(REPO_ROOT, run_dir)
    loader = BenchmarkLoader(
        REPO_ROOT,
        str(config["benchmark"]["version"]),
        str(config["prompt"]["language"]),
    )
    items = load_jsonl(run_dir / "compiled_inputs.jsonl")
    base_path = run_dir / "compiled_inputs.base.jsonl"
    base_items = load_jsonl(base_path) if base_path.exists() else None
    predictions = load_jsonl(run_dir / "predictions.jsonl")
    prediction_by_item = {str(row["item_id"]): row for row in predictions}
    if len(prediction_by_item) != len(predictions):
        raise ValueError(f"Duplicate predictions in {run_dir}")
    source_by_qa = loader.records_by_qa_id(config["selection"]["datasets"])
    design_items = base_items if base_items is not None else items
    design_entries = []
    for item in design_items:
        source = source_by_qa[str(item["qa_id"])]
        row = source.data
        design_entries.append(
            {
                "item_id": str(item["item_id"]),
                "video_id": str(row["video_id"]),
                "protocol": str(row["protocol"]),
                "p4_track": row.get("query", {}).get("p4_track"),
                "p3_gate_outcome": row.get("p3_gate_outcome"),
            }
        )
    entries = []
    for item in items:
        source = source_by_qa[str(item["qa_id"])]
        row = source.data
        policy = config["input_policy"]["choice_permutation"]
        permutation = build_choice_permutation(
            row,
            benchmark_version=str(config["benchmark"]["version"]),
            enabled=bool(policy["enabled"]),
            algorithm=str(policy["algorithm"]),
            version=str(policy["version"]),
            global_seed=str(policy["global_seed"]),
        )
        prediction = prediction_by_item.get(str(item["item_id"]))
        predicted = None
        failure_kind = "missing"
        if prediction is not None:
            if prediction["status"] == "failed":
                failure_kind = "api"
            elif prediction["parse_status"] != "ok":
                failure_kind = "parse"
            else:
                predicted = str(prediction["prediction"])
                failure_kind = None
        gold = permutation.displayed_answer(str(row["answer"]))
        source_prediction = (
            permutation.display_to_source[predicted] if predicted is not None else None
        )
        entries.append(
            {
                "item_id": str(item["item_id"]),
                "qa_id": str(item["qa_id"]),
                "dataset": source.dataset,
                "video_id": str(row["video_id"]),
                "protocol": str(row["protocol"]),
                "stage": record_stage(row),
                "template_id": str(row["template_id"]),
                "chain_id": str(row["chain_id"]),
                "p4_track": row.get("query", {}).get("p4_track"),
                "gold": gold,
                "predicted": predicted,
                "source_gold": str(row["answer"]),
                "source_predicted": source_prediction,
                "source_gold_text": str(row["choices"][str(row["answer"])]),
                "source_predicted_text": (
                    str(row["choices"][source_prediction])
                    if source_prediction is not None
                    else None
                ),
                "choice_count": len(row["choices"]),
                "correct": predicted == gold,
                "failure_kind": failure_kind,
                "prediction": prediction,
                "media_count": len(item["model_input"]["media"]),
            }
        )
    return {
        "run_dir": run_dir,
        "config": config,
        "items": items,
        "base_items": base_items,
        "predictions": predictions,
        "entries": entries,
        "design_entries": design_entries,
    }


def _validate_paired_inputs(runs: list[dict[str, Any]]) -> str:
    if not runs:
        raise ValueError("At least one run is required")
    modes = {str(run["config"]["prompt"]["reasoning_mode"]) for run in runs}
    if len(modes) != 1:
        raise ValueError(f"Runs mix reasoning modes: {sorted(modes)}")
    mode = modes.pop()
    languages = {str(run["config"]["prompt"]["language"]) for run in runs}
    if len(languages) != 1:
        raise ValueError(f"Runs mix prompt languages: {sorted(languages)}")
    pairing_key = "base_items" if mode == "model_conditioned" else "items"
    if pairing_key == "base_items" and any(run[pairing_key] is None for run in runs):
        raise ValueError("Model-conditioned comparison requires compiled_inputs.base.jsonl")
    expected = [
        (row["item_id"], row["audit"]["input_digest"])
        for row in runs[0][pairing_key]
    ]
    for run in runs:
        actual = [
            (row["item_id"], row["audit"]["input_digest"])
            for row in run[pairing_key]
        ]
        if actual != expected:
            raise ValueError(f"Runs do not contain identical paired inputs: {run['run_dir']}")
        actual_item_ids = [str(row["item_id"]) for row in run["items"]]
        if mode == "model_conditioned":
            _validate_execution_subsequence(
                actual_item_ids,
                [str(row["item_id"]) for row in run["base_items"]],
                run_dir=run["run_dir"],
            )
        elif actual_item_ids != [str(row["item_id"]) for row in runs[0]["items"]]:
            raise ValueError(f"Runs do not contain identical item IDs: {run['run_dir']}")
    return mode


def _validate_execution_subsequence(
    actual_item_ids: list[str],
    base_item_ids: list[str],
    *,
    run_dir: Path,
) -> None:
    if len(set(base_item_ids)) != len(base_item_ids):
        raise ValueError(f"Duplicate base item IDs: {run_dir}")
    if len(set(actual_item_ids)) != len(actual_item_ids):
        raise ValueError(f"Duplicate executed item IDs: {run_dir}")
    base_position = {item_id: index for index, item_id in enumerate(base_item_ids)}
    try:
        positions = [base_position[item_id] for item_id in actual_item_ids]
    except KeyError as error:
        raise ValueError(f"Executed item is absent from base inputs: {run_dir}") from error
    if positions != sorted(positions):
        raise ValueError(f"Executed items are not an ordered base-input subsequence: {run_dir}")


def _summarize_run(run: dict[str, Any]) -> dict[str, Any]:
    entries = run["entries"]
    counts, metrics = aggregate_entries(entries)
    correct = int(counts["correct_items"])
    total = int(counts["selected_items"])
    valid = [entry for entry in entries if entry["failure_kind"] is None]
    dataset_accuracy = _accuracy_by(entries, "dataset")
    protocol_accuracy = _accuracy_by(entries, "protocol")
    stage_accuracy = _accuracy_by(entries, "stage")
    video_accuracy = _accuracy_by(entries, "video_id")
    p4_track_accuracy = _accuracy_by(
        [entry for entry in entries if entry["p4_track"]], "p4_track"
    )
    predictions = run["predictions"]
    latencies = [float(row["latency_ms"]) for row in predictions]
    input_tokens = _optional_sum(predictions, "input_tokens")
    output_tokens = _optional_sum(predictions, "output_tokens")
    p4_entries = [entry for entry in entries if entry["protocol"] == "P4"]
    w1_entries = [entry for entry in p4_entries if entry["stage"] == "W1"]
    w2_entries = [entry for entry in p4_entries if entry["stage"] == "W2"]
    w2_valid = [
        entry
        for entry in w2_entries
        if entry["source_predicted"] is not None
    ]
    gold_w1 = Counter(entry["source_gold"] for entry in w1_entries)
    gold_w1_semantic = Counter(entry["source_gold_text"] for entry in w1_entries)
    w1_binary = [
        (
            _binary_label(entry["source_gold_text"]),
            _binary_label(entry["source_predicted_text"]),
        )
        for entry in w1_entries
    ]
    w1_binary = [(gold, predicted) for gold, predicted in w1_binary if gold is not None]
    w1_positive = sum(gold is True for gold, _ in w1_binary)
    w1_negative = sum(gold is False for gold, _ in w1_binary)
    w1_true_positive = sum(gold is True and predicted is True for gold, predicted in w1_binary)
    w1_true_negative = sum(gold is False and predicted is False for gold, predicted in w1_binary)
    w1_false_positive = sum(gold is False and predicted is True for gold, predicted in w1_binary)
    w1_false_negative = sum(gold is True and predicted is not True for gold, predicted in w1_binary)
    w1_sensitivity = w1_true_positive / w1_positive if w1_positive else None
    w1_specificity = w1_true_negative / w1_negative if w1_negative else None
    w1_f1_denominator = 2 * w1_true_positive + w1_false_positive + w1_false_negative
    downstream = _reasoning_downstream_summary(entries)
    return {
        "run_id": str(run["config"]["run_id"]),
        "run_dir": run["run_dir"].relative_to(REPO_ROOT).as_posix(),
        "model": str(run["config"]["model"]["name"]),
        "model_version": run["config"]["model"]["requested_version"],
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "accuracy_wilson_95": wilson_interval(correct, total),
        "macro_f1": metrics["macro_f1"],
        "random_choice_baseline": statistics.mean(1 / entry["choice_count"] for entry in entries),
        "chance_normalized_accuracy": _chance_normalized(
            correct / total,
            statistics.mean(1 / entry["choice_count"] for entry in entries),
        ),
        "format_compliance_rate": metrics["format_compliance_rate"],
        "parse_failures": counts["parse_failures"],
        "api_failures": counts["api_failures"],
        "missing_predictions": counts["missing_predictions"],
        "valid_output_accuracy": (
            sum(entry["correct"] for entry in valid) / len(valid) if valid else None
        ),
        "confidence_available": sum(
            row.get("confidence") is not None for row in predictions
        ),
        "video_macro_accuracy": statistics.mean(video_accuracy.values()),
        "video_macro_bootstrap_95": cluster_bootstrap_interval(video_accuracy.values()),
        "dataset_macro_accuracy": statistics.mean(dataset_accuracy.values()),
        "protocol_macro_accuracy": statistics.mean(protocol_accuracy.values()),
        "by_dataset": dataset_accuracy,
        "by_protocol": protocol_accuracy,
        "by_stage": stage_accuracy,
        "reasoning_downstream": downstream,
        "by_p4_track": p4_track_accuracy,
        "chain_exact_accuracy": {
            protocol: _chain_exact(entries, protocol)
            for protocol in ("P1", "P2", "P4")
        },
        "p4_diagnostics": {
            "w1_gold_distribution": dict(sorted(gold_w1.items())),
            "w1_gold_semantic_distribution": dict(sorted(gold_w1_semantic.items())),
            "w1_binary_coverage": (
                len(w1_binary) / len(w1_entries) if w1_entries else None
            ),
            "w1_sensitivity": w1_sensitivity,
            "w1_specificity": w1_specificity,
            "w1_balanced_accuracy": (
                (w1_sensitivity + w1_specificity) / 2
                if w1_sensitivity is not None and w1_specificity is not None
                else None
            ),
            "w1_binary_f1": (
                2 * w1_true_positive / w1_f1_denominator
                if w1_f1_denominator
                else None
            ),
            "w1_confusion": {
                "true_positive": w1_true_positive,
                "true_negative": w1_true_negative,
                "false_positive": w1_false_positive,
                "false_negative": w1_false_negative,
            },
            "w2_ordinal_mae_valid_outputs": (
                statistics.mean(
                    abs(ord(entry["source_predicted"]) - ord(entry["source_gold"]))
                    for entry in w2_valid
                )
                if w2_valid
                else None
            ),
            "w2_valid_output_coverage": (
                len(w2_valid) / len(w2_entries) if w2_entries else None
            ),
        },
        "answer_distribution": dict(
            sorted(Counter(entry["predicted"] for entry in entries if entry["predicted"]).items())
        ),
        "latency_ms": {
            "total": sum(latencies),
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "p95": _percentile(latencies, 0.95),
        },
        "tokens": {"input": input_tokens, "output": output_tokens},
        "media": {
            "total_images": sum(entry["media_count"] for entry in entries),
            "mean_images_per_item": statistics.mean(entry["media_count"] for entry in entries),
            "max_images_per_item": max(entry["media_count"] for entry in entries),
        },
    }


def _reasoning_downstream_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    stages = {
        "P1": {"S2", "S3", "S4"},
        "P2": {"S2", "S3", "S4", "S5"},
        "P3": {"S2", "S3", "S4", "S5"},
    }
    selected = [
        entry
        for entry in entries
        if entry["protocol"] in stages and entry["stage"] in stages[entry["protocol"]]
        and (
            entry["protocol"] != "P3"
            or entry.get("p3_gate_outcome") is None
            or entry["p3_gate_outcome"] in {"exact_onset", "detected_with_delay"}
        )
    ]
    counts, metrics = aggregate_entries(selected)
    by_protocol: dict[str, dict[str, Any]] = {}
    by_protocol_stage: dict[str, dict[str, Any]] = {}
    for protocol in sorted({entry["protocol"] for entry in selected}):
        protocol_entries = [entry for entry in selected if entry["protocol"] == protocol]
        protocol_counts, protocol_metrics = aggregate_entries(protocol_entries)
        by_protocol[protocol] = {
            "correct": int(protocol_counts["correct_items"]),
            "total": int(protocol_counts["selected_items"]),
            "accuracy": protocol_metrics["accuracy"],
            "macro_f1": protocol_metrics["macro_f1"],
        }
        by_protocol_stage[protocol] = {}
        for stage in sorted(stages[protocol]):
            stage_entries = [entry for entry in protocol_entries if entry["stage"] == stage]
            if not stage_entries:
                continue
            stage_counts, stage_metrics = aggregate_entries(stage_entries)
            by_protocol_stage[protocol][stage] = {
                "correct": int(stage_counts["correct_items"]),
                "total": int(stage_counts["selected_items"]),
                "accuracy": stage_metrics["accuracy"],
                "macro_f1": stage_metrics["macro_f1"],
            }
    return {
        "correct": int(counts["correct_items"]),
        "total": int(counts["selected_items"]),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "by_protocol": by_protocol,
        "by_protocol_stage": by_protocol_stage,
    }


def _pairwise_comparisons(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for left_index, left in enumerate(runs):
        for right in runs[left_index + 1 :]:
            left_correct = {entry["item_id"]: bool(entry["correct"]) for entry in left["entries"]}
            right_correct = {entry["item_id"]: bool(entry["correct"]) for entry in right["entries"]}
            paired_ids = [item_id for item_id in left_correct if item_id in right_correct]
            if not paired_ids:
                raise ValueError(
                    "Pairwise comparison requires at least one commonly executed item: "
                    f"{left['run_dir']} vs {right['run_dir']}"
                )
            left_only = sum(
                left_correct[key] and not right_correct[key] for key in paired_ids
            )
            right_only = sum(
                right_correct[key] and not left_correct[key] for key in paired_ids
            )
            result.append(
                {
                    "model_a": str(left["config"]["model"]["name"]),
                    "model_b": str(right["config"]["model"]["name"]),
                    "paired_items": len(paired_ids),
                    "accuracy_delta_a_minus_b": (
                        sum(left_correct[key] for key in paired_ids)
                        - sum(right_correct[key] for key in paired_ids)
                    ) / len(paired_ids),
                    "a_correct_b_wrong": left_only,
                    "a_wrong_b_correct": right_only,
                    "exact_mcnemar_p_two_sided": exact_mcnemar_p(left_only, right_only),
                }
            )
    return result


def _accuracy_by(entries: list[dict[str, Any]], field: str) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        grouped[str(entry[field])].append(entry)
    return {
        key: sum(entry["correct"] for entry in rows) / len(rows)
        for key, rows in sorted(grouped.items())
    }


def _chain_exact(entries: list[dict[str, Any]], protocol: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        if entry["protocol"] == protocol:
            grouped[entry["chain_id"]].append(entry)
    correct = sum(all(entry["correct"] for entry in rows) for rows in grouped.values())
    return {
        "correct_chains": correct,
        "total_chains": len(grouped),
        "accuracy": correct / len(grouped) if grouped else None,
    }


def _optional_sum(predictions: list[dict[str, Any]], field: str) -> int | None:
    values = [row["usage"][field] for row in predictions]
    if not values or any(value is None for value in values):
        return None
    return sum(int(value) for value in values)


def _chance_normalized(accuracy: float, chance: float) -> float:
    return (accuracy - chance) / (1 - chance)


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _binary_label(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().casefold()
    if normalized in {"yes", "是"}:
        return True
    if normalized in {"no", "否"}:
        return False
    return None


def _write_model_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model", "correct", "total", "accuracy", "wilson_low", "wilson_high",
        "macro_f1", "video_macro_accuracy", "video_bootstrap_low", "video_bootstrap_high",
        "dataset_macro_accuracy", "protocol_macro_accuracy", "format_compliance_rate",
        "valid_output_accuracy", "parse_failures", "api_failures", "latency_ms_mean",
        "input_tokens", "output_tokens",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    "model": row["model"],
                    "correct": row["correct"],
                    "total": row["total"],
                    "accuracy": row["accuracy"],
                    "wilson_low": row["accuracy_wilson_95"][0],
                    "wilson_high": row["accuracy_wilson_95"][1],
                    "macro_f1": row["macro_f1"],
                    "video_macro_accuracy": row["video_macro_accuracy"],
                    "video_bootstrap_low": row["video_macro_bootstrap_95"][0],
                    "video_bootstrap_high": row["video_macro_bootstrap_95"][1],
                    "dataset_macro_accuracy": row["dataset_macro_accuracy"],
                    "protocol_macro_accuracy": row["protocol_macro_accuracy"],
                    "format_compliance_rate": row["format_compliance_rate"],
                    "valid_output_accuracy": row["valid_output_accuracy"],
                    "parse_failures": row["parse_failures"],
                    "api_failures": row["api_failures"],
                    "latency_ms_mean": row["latency_ms"]["mean"],
                    "input_tokens": row["tokens"]["input"],
                    "output_tokens": row["tokens"]["output"],
                }
            )


def _write_pairwise_csv(path: Path, comparisons: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIRWISE_FIELDS)
        writer.writeheader()
        writer.writerows(comparisons)


def _render_markdown(
    summaries: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    reasoning_mode: str,
    *,
    paired_items: int,
    video_clusters: int,
    protocol_counts: dict[str, int],
    p4_track_counts: dict[str, int],
) -> str:
    best = summaries[0]
    mode_title = reasoning_mode.replace("_", " ").title()
    lines = [
        f"# Seven-dataset P1/P2/P4 {mode_title} comparison",
        "",
        (
            f"All models use the same {paired_items:,} base-selected items from "
            f"{video_clusters:,} validation videos; model-conditioned P4 execution "
            "counts may differ after W1=No exits."
            if reasoning_mode == "model_conditioned"
            else f"All models use the same {paired_items:,} paired items from "
            f"{video_clusters:,} validation videos."
        ),
        "",
        "| Model | Accuracy (Wilson 95% CI) | Macro F1 | Video macro (cluster bootstrap 95% CI) | Format | Valid-output acc. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['model']} | {row['correct']}/{row['total']} "
            f"({_pct(row['accuracy'])}; {_ci(row['accuracy_wilson_95'])}) | "
            f"{_pct(row['macro_f1'])} | {_pct(row['video_macro_accuracy'])} "
            f"({_ci(row['video_macro_bootstrap_95'])}) | "
            f"{_pct(row['format_compliance_rate'])} | {_pct(row['valid_output_accuracy'])} |"
        )
    lines.extend(
        [
            "",
            "## Protocol accuracy",
            "",
            f"| Model | P1 ({protocol_counts.get('P1', 0):,}) | "
            f"P2 ({protocol_counts.get('P2', 0):,}) | "
            f"P4 ({protocol_counts.get('P4', 0):,}) | "
            f"P4-Core ({p4_track_counts.get('P4-Core', 0):,}) | "
            f"P4-short ({p4_track_counts.get('P4-short', 0):,}) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summaries:
        lines.append(
            f"| {row['model']} | {_pct(row['by_protocol'].get('P1'))} | "
            f"{_pct(row['by_protocol'].get('P2'))} | {_pct(row['by_protocol'].get('P4'))} | "
            f"{_pct(row['by_p4_track'].get('P4-Core'))} | "
            f"{_pct(row['by_p4_track'].get('P4-short'))} |"
        )
    lines.extend(
        [
            "",
            "## Dataset accuracy",
            "",
            "| Model | IUGC | Brachial | BUSV | COVID-BLUeS | COVIDx-US | POCOVID | Thyroid |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    keys = [
        "maternal_fetal_iugc2024", "brachial_plexus_us", "busv_breastvid",
        "covid_blues", "covidx_us", "pocovid_pocus", "thyroid_cine_clip",
    ]
    for row in summaries:
        lines.append(
            f"| {row['model']} | " + " | ".join(_pct(row["by_dataset"].get(key)) for key in keys) + " |"
        )
    best_comparisons = [
        row for row in comparisons if best["model"] in {row["model_a"], row["model_b"]}
    ]
    lines.extend(
        [
            "",
            "## Paired comparison against the top observed model",
            "",
            f"Top observed model: `{best['model']}`. Exact two-sided McNemar p-values are exploratory and uncorrected.",
            "",
            "| Other model | Common items | Accuracy delta (top - other) | Top-only correct | Other-only correct | p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparison in best_comparisons:
        if comparison["model_a"] == best["model"]:
            other = comparison["model_b"]
            delta = comparison["accuracy_delta_a_minus_b"]
            top_only = comparison["a_correct_b_wrong"]
            other_only = comparison["a_wrong_b_correct"]
        else:
            other = comparison["model_a"]
            delta = -comparison["accuracy_delta_a_minus_b"]
            top_only = comparison["a_wrong_b_correct"]
            other_only = comparison["a_correct_b_wrong"]
        lines.append(
            f"| {other} | {comparison['paired_items']} | {delta * 100:+.2f} pp | "
            f"{top_only} | {other_only} | "
            f"{comparison['exact_mcnemar_p_two_sided']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Wilson intervals treat QA items as independent and are diagnostic only. "
            f"The video-level bootstrap resamples the {video_clusters:,} video clusters "
            "and is the preferred uncertainty summary for within-video correlation. "
            "Valid-output accuracy excludes format/API/missing failures and is diagnostic, "
            "not the primary score.",
            "",
        ]
    )
    return "\n".join(lines)


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.2f}%"


def _ci(value: tuple[float, float] | list[float] | None) -> str:
    return "N/A" if value is None else f"{value[0] * 100:.2f}-{value[1] * 100:.2f}%"


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
