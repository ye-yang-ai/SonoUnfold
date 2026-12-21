"""Run the complete 928-video P3 gate registry with one loaded local model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_p3_gate_prompt, load_yaml_object  # noqa: E402
from usvqa.eval.p3_metrics import score_p3_gate_result  # noqa: E402
from usvqa.eval.p3_streaming import run_p3_gate  # noqa: E402
from usvqa.models.providers.local_transformers import LocalTransformersAdapter  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.runtime.hashing import sha256_file  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader, P3InstanceSource  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-path", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--run-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-instances", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selection_path = _repo_path(args.selection_path)
    selection = _read_object(selection_path)
    rows = selection.get("instances")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"P3 selection contains no instances: {selection_path}")
    if args.max_instances is not None:
        if args.max_instances <= 0:
            raise ValueError("--max-instances must be positive")
        rows = rows[: args.max_instances]

    loader = P3BenchmarkLoader(
        REPO_ROOT,
        benchmark_version=str(selection["benchmark_version"]),
        language=str(selection["language"]),
    )
    sources = _resolve_sources(loader, rows)
    plans = _plans(args.run_prefix, _repo_path(args.run_root), rows, sources)
    model_path = _repo_path(args.model_config)
    model_config = load_yaml_object(model_path)
    if model_config.get("provider") != "local_transformers":
        raise ValueError("Full P3 gate batch requires a local_transformers model config")

    completed: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for plan in plans:
        if not plan["run_dir"].exists():
            pending.append(plan)
            continue
        if not args.resume:
            raise FileExistsError(f"P3 gate run already exists: {plan['run_dir']}")
        manifest = _read_object(plan["run_dir"] / "run_manifest.json")
        if manifest.get("status") == "completed":
            completed.append(_validate_completed(plan, model_config=model_config))
        else:
            _validate_resumable(plan, manifest=manifest, model_config=model_config)
            plan["resume_incomplete"] = True
            plan["existing_manifest"] = manifest
            pending.append(plan)

    maximum_steps = sum(_gate_step_count(plan["source"]) for plan in plans)
    print(
        f"selected_instances={len(plans)} completed_instances={len(completed)} "
        f"pending_instances={len(pending)} maximum_gate_steps={maximum_steps}",
        flush=True,
    )
    if args.dry_run:
        print(f"dataset_counts={dict(sorted(Counter(plan['source'].dataset for plan in plans).items()))}")
        print(f"policy_counts={dict(sorted(Counter(plan['source'].data['trigger_policy_id'] for plan in plans).items()))}")
        return 0

    prompts = {
        str(row["prompt_config"]): load_p3_gate_prompt(
            REPO_ROOT, _repo_path(Path(str(row["prompt_config"])))
        )
        for row in rows
    }
    adapter = None
    if pending:
        print("Loading the local model once for the complete P3 gate batch.", flush=True)
        adapter = LocalTransformersAdapter(repo_root=REPO_ROOT, model_config=model_config)
    for index, plan in enumerate(pending, 1):
        source = plan["source"]
        run_dir = plan["run_dir"]
        run_id = plan["run_id"]
        prompt_path = str(plan["selection_row"]["prompt_config"])
        prompt = prompts[prompt_path]
        print(
            f"[{index}/{len(pending)}] dataset={source.dataset} video_id={source.video_id}",
            flush=True,
        )
        resume_incomplete = bool(plan.get("resume_incomplete"))
        run_dir.mkdir(parents=True, exist_ok=resume_incomplete)
        existing_manifest = plan.get("existing_manifest", {})
        manifest = {
            "format_version": "p3_full_gate_runtime.v1",
            "run_id": run_id,
            "created_at": existing_manifest.get("created_at", _now()),
            "status": "running",
            "benchmark_version": loader.benchmark_version,
            "language": selection["language"],
            "p3_instance_source_digest": loader.source_digest(),
            "full_selection_digest": sha256_file(selection_path),
            "dataset": source.dataset,
            "split": source.split,
            "video_id": source.video_id,
            "p3_instance_id": source.instance_id,
            "trigger_policy_id": source.data["trigger_policy_id"],
            "event_type": source.data["event_type"],
            "gate_step_count": _gate_step_count(source),
            "model_config_path": model_path.relative_to(REPO_ROOT).as_posix(),
            "model_config_digest": sha256_file(model_path),
            "prompt_config_path": prompt_path,
            "prompt_config_digest": sha256_file(_repo_path(Path(prompt_path))),
            "provider": adapter.provider,
            "model": adapter.model,
            "prompt_template_id": prompt.template_id,
            "prompt_template_digest": prompt.digest,
            "answer_format": prompt.answer_format,
            "media_policy": "full_prefix",
            "stream_cache_used": False,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        if resume_incomplete:
            manifest["resumed_at"] = _now()
        _write_json(run_dir / "run_manifest.json", manifest)
        try:
            results, traces = run_p3_gate(
                repo_root=REPO_ROOT,
                run_id=run_id,
                instances=[source],
                prompt_template=prompt,
                adapter=adapter,
                inputs_path=run_dir / "gate_inputs.jsonl",
                trace_path=run_dir / "gate_trace.jsonl",
                results_path=run_dir / "gate_results.jsonl",
                failures_path=run_dir / "gate_failures.jsonl",
                resume=resume_incomplete,
            )
            result = results[0]
            metric = score_p3_gate_result(
                repo_root=REPO_ROOT, instance=source.data, result=result
            )
            _write_json(run_dir / "gate_metrics.json", metric)
        except Exception as error:
            manifest.update(
                status="failed",
                finished_at=_now(),
                error={"code": type(error).__name__, "message": str(error)},
            )
            _write_json(run_dir / "run_manifest.json", manifest)
            raise
        manifest.update(
            status="completed" if result["status"] == "completed" else "failed",
            finished_at=_now(),
            gate_trace_count=len(traces),
            gate_stop_reason=result["stop_reason"],
            predicted_trigger_frame=result["predicted_trigger_frame"],
            gate_metric_outcome=metric["outcome"],
        )
        _write_json(run_dir / "run_manifest.json", manifest)
        completed.append({"manifest": manifest, "metric": metric, "run_dir": run_dir})
        print(
            f"[{index}/{len(pending)}] gate_steps={len(traces)} "
            f"predicted_trigger_frame={result['predicted_trigger_frame']} "
            f"outcome={metric['outcome']}",
            flush=True,
        )

    report = _aggregate(args.run_prefix, plans)
    _write_json(_repo_path(args.report_path), report)
    print(f"completed_instances={report['instance_count']}")
    print(f"report_path={_repo_path(args.report_path)}")
    return 0


def _resolve_sources(
    loader: P3BenchmarkLoader, rows: list[dict[str, Any]]
) -> dict[str, P3InstanceSource]:
    expected = {str(row["p3_instance_id"]) for row in rows}
    if len(expected) != len(rows):
        raise ValueError("P3 full selection contains duplicate instance IDs")
    selected = list(loader.iter_instances(loader.datasets()))
    by_id = {source.instance_id: source for source in selected if source.instance_id in expected}
    if set(by_id) != expected:
        raise ValueError(f"P3 selection has unresolved instances: {sorted(expected - set(by_id))[:5]}")
    for row in rows:
        source = by_id[str(row["p3_instance_id"])]
        expected_identity = (str(row["dataset"]), str(row["split"]), str(row["video_id"]))
        if (source.dataset, source.split, source.video_id) != expected_identity:
            raise ValueError(f"P3 selection identity drift: {source.instance_id}")
    return by_id


def _plans(
    run_prefix: str,
    run_root: Path,
    rows: list[dict[str, Any]],
    sources: dict[str, P3InstanceSource],
) -> list[dict[str, Any]]:
    plans = []
    run_ids: set[str] = set()
    for row in rows:
        instance_id = str(row["p3_instance_id"])
        token = hashlib.sha256(instance_id.encode("utf-8")).hexdigest()[:16]
        run_id = f"{run_prefix}-{row['dataset'].replace('_', '-')}-{token}"
        if run_id in run_ids:
            raise ValueError(f"Duplicate P3 run ID: {run_id}")
        run_ids.add(run_id)
        plans.append(
            {
                "run_id": run_id,
                "run_dir": run_root / run_id,
                "source": sources[instance_id],
                "selection_row": row,
            }
        )
    return plans


def _validate_completed(
    plan: dict[str, Any], *, model_config: dict[str, Any]
) -> dict[str, Any]:
    run_dir = plan["run_dir"]
    manifest = _read_object(run_dir / "run_manifest.json")
    metric = _read_object(run_dir / "gate_metrics.json")
    result_rows = read_jsonl(run_dir / "gate_results.jsonl")
    source = plan["source"]
    if manifest.get("status") != "completed" or len(result_rows) != 1:
        raise ValueError(f"Existing P3 gate run is incomplete: {run_dir}")
    expected = {
        "run_id": plan["run_id"],
        "dataset": source.dataset,
        "video_id": source.video_id,
        "p3_instance_id": source.instance_id,
        "provider": model_config.get("provider"),
        "model": model_config.get("name"),
    }
    mismatches = [key for key, value in expected.items() if manifest.get(key) != value]
    if mismatches or result_rows[0].get("p3_instance_id") != source.instance_id:
        raise ValueError(f"Existing P3 gate run identity mismatch ({mismatches}): {run_dir}")
    if metric.get("p3_instance_id") != source.instance_id:
        raise ValueError(f"Existing P3 gate metric identity mismatch: {run_dir}")
    return {"manifest": manifest, "metric": metric, "run_dir": run_dir}


def _validate_resumable(
    plan: dict[str, Any], *, manifest: dict[str, Any], model_config: dict[str, Any]
) -> None:
    run_dir = plan["run_dir"]
    source = plan["source"]
    expected = {
        "run_id": plan["run_id"],
        "dataset": source.dataset,
        "video_id": source.video_id,
        "p3_instance_id": source.instance_id,
        "provider": model_config.get("provider"),
        "model": model_config.get("name"),
    }
    mismatches = [key for key, value in expected.items() if manifest.get(key) != value]
    if manifest.get("status") not in {"running", "failed"} or mismatches:
        raise ValueError(f"Existing P3 gate run cannot be resumed ({mismatches}): {run_dir}")
    required = (
        "gate_inputs.jsonl",
        "gate_trace.jsonl",
        "gate_results.jsonl",
        "gate_failures.jsonl",
    )
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise ValueError(f"Existing P3 gate run is missing resume files {missing}: {run_dir}")


def _aggregate(run_prefix: str, plans: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [_read_object(plan["run_dir"] / "gate_metrics.json") for plan in plans]
    manifests = [_read_object(plan["run_dir"] / "run_manifest.json") for plan in plans]
    outcomes = Counter(str(metric["outcome"]) for metric in metrics)
    delays = [
        int(metric["detection_delay_frames"])
        for metric in metrics
        if metric.get("detection_delay_frames") is not None
    ]
    policies: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for metric, manifest in zip(metrics, manifests):
        policies[str(manifest["trigger_policy_id"])].append(metric)
    positive = sum(metric["gold_event_status"] == "present" for metric in metrics)
    return {
        "schema_version": "p3_full_gate_summary.v1",
        "run_group_id": run_prefix,
        "created_at": _now(),
        "model": manifests[0]["model"],
        "instance_count": len(metrics),
        "dataset_counts": dict(sorted(Counter(metric["dataset"] for metric in metrics).items())),
        "split_counts": dict(sorted(Counter(plan["source"].split for plan in plans).items())),
        "outcome_counts": dict(sorted(outcomes.items())),
        "rates": {
            "s0_window_hit_rate": sum(metric["event_window_hit"] is True for metric in metrics) / len(metrics),
            "exact_onset_accuracy": sum(metric["exact_onset_hit"] is True for metric in metrics) / positive,
            "event_window_recall": sum(metric["event_window_hit"] is True for metric in metrics) / positive,
            "early_false_trigger_rate": outcomes["early_false_trigger"] / positive,
            "late_outside_window_rate": outcomes["late_outside_window"] / positive,
            "missed_event_rate": outcomes["missed_event"] / positive,
            "system_failure_rate": outcomes["system_failure"] / len(metrics),
        },
        "delay_frames_on_window_hits": {
            "count": len(delays),
            "mean": mean(delays) if delays else None,
            "median": median(delays) if delays else None,
            "minimum": min(delays, default=None),
            "maximum": max(delays, default=None),
        },
        "policy_counts": {key: len(value) for key, value in sorted(policies.items())},
    }


def _gate_step_count(source: P3InstanceSource) -> int:
    stream = source.data["stream"]
    return len(
        range(
            int(stream["start_frame"]),
            int(stream["evaluator_end_frame"]) + 1,
            int(stream["frame_stride"]),
        )
    )


def _repo_path(path: Path) -> Path:
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
