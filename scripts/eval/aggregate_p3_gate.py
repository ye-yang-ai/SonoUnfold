"""Aggregate compatible P3 gate run metrics without mixing experiment identities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.p3_metrics import summarize_p3_gate_metrics  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


IDENTITY_FIELDS = (
    "benchmark_version",
    "language",
    "p3_instance_source_digest",
    "trigger_policy_id",
    "event_type",
    "provider",
    "model",
    "model_config_digest",
    "prompt_template_id",
    "prompt_template_digest",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-group-id", required=True)
    parser.add_argument("--run-dir", action="append", required=True, dest="run_dirs", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    if output.exists() and not args.force:
        raise FileExistsError(f"P3 metric summary already exists: {output}")

    manifests: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for value in args.run_dirs:
        run_dir = value if value.is_absolute() else REPO_ROOT / value
        manifest = _read_object(run_dir / "run_manifest.json")
        metric = _read_object(run_dir / "gate_metrics.json")
        validate_contract(REPO_ROOT, "p3_gate_metric", metric)
        _validate_terminal_run(manifest=manifest, metric=metric, run_dir=run_dir)
        if metric["run_id"] != manifest.get("run_id"):
            raise ValueError(f"P3 metric run_id does not match its manifest: {run_dir}")
        manifests.append(manifest)
        metrics.append(metric)
        run_traces = read_jsonl(run_dir / "gate_trace.jsonl")
        run_inputs = read_jsonl(run_dir / "gate_inputs.jsonl")
        if len(run_traces) != len(run_inputs):
            raise ValueError(f"P3 gate trace/input counts differ: {run_dir}")
        traces.extend(run_traces)
        inputs.extend(run_inputs)

    identity = {
        field: _identity_value(manifests[0], field)
        for field in IDENTITY_FIELDS
    }
    missing = [field for field, value in identity.items() if value is None]
    if missing:
        raise ValueError(f"First P3 run manifest is missing identity fields: {missing}")
    for manifest in manifests[1:]:
        mismatches = [
            field
            for field in IDENTITY_FIELDS
            if _identity_value(manifest, field) != identity[field]
        ]
        if mismatches:
            raise ValueError(f"Cannot aggregate incompatible P3 runs; mismatched fields: {mismatches}")

    summary = summarize_p3_gate_metrics(
        repo_root=REPO_ROOT,
        run_group_id=args.run_group_id,
        identity=identity,
        metrics=metrics,
        resources=_resource_summary(traces, inputs),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"instances={summary['instance_count']}")
    print(f"exact_onset_accuracy={summary['rates']['exact_onset_accuracy']}")
    print(f"event_window_recall={summary['rates']['event_window_recall']}")
    print(f"missed_event_rate={summary['rates']['missed_event_rate']}")
    print(f"output={output}")
    return 0


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _identity_value(manifest: dict[str, Any], field: str) -> Any:
    # Runtime manifests created before bilingual P3 predate the explicit field.
    if field == "language":
        return manifest.get(field, "zh")
    return manifest.get(field)


def _validate_terminal_run(
    *,
    manifest: dict[str, Any],
    metric: dict[str, Any],
    run_dir: Path,
) -> None:
    status = manifest.get("status")
    metric_is_failure = (
        metric.get("system_failure") is True and metric.get("outcome") == "system_failure"
    )
    if status == "completed" and not metric_is_failure:
        return
    if status == "failed" and metric_is_failure:
        return
    raise ValueError(
        f"P3 run is not in a consistent terminal state: {run_dir} "
        f"(manifest_status={status!r}, metric_outcome={metric.get('outcome')!r})"
    )


def _resource_summary(
    traces: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
) -> dict[str, Any]:
    latencies = [float(trace["latency_ms"]) for trace in traces]
    input_tokens = [trace["usage"]["input_tokens"] for trace in traces]
    output_tokens = [trace["usage"]["output_tokens"] for trace in traces]
    total_tokens = [trace["usage"]["total_tokens"] for trace in traces]
    media_counts = [len(item["model_input"]["media"]) for item in inputs]
    return {
        "gate_request_count": len(traces),
        "completed_request_count": sum(trace["status"] == "completed" for trace in traces),
        "failed_request_count": sum(trace["status"] != "completed" for trace in traces),
        "total_visible_images": sum(media_counts),
        "maximum_visible_images_per_request": max(media_counts, default=0),
        "total_input_tokens": _optional_sum(input_tokens),
        "total_output_tokens": _optional_sum(output_tokens),
        "total_tokens": _optional_sum(total_tokens),
        "summed_request_latency_ms": sum(latencies),
        "mean_request_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "maximum_request_latency_ms": max(latencies, default=None),
    }


def _optional_sum(values: list[int | None]) -> int | None:
    return sum(int(value) for value in values) if all(value is not None for value in values) else None


if __name__ == "__main__":
    raise SystemExit(main())
