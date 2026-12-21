"""Run a frozen multi-track P3 gate pilot while loading one local model once."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import (  # noqa: E402
    load_p3_gate_prompt,
    load_yaml_object,
)
from usvqa.eval.p3_metrics import (  # noqa: E402
    score_p3_gate_result,
    summarize_p3_gate_metrics,
)
from usvqa.eval.p3_streaming import run_p3_gate  # noqa: E402
from usvqa.models.providers.local_transformers import LocalTransformersAdapter  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.runtime.hashing import sha256_file  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader, P3InstanceSource  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-config", type=Path, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument(
        "--model-config",
        type=Path,
        help="Override the pilot model while keeping the frozen selection and prompts.",
    )
    parser.add_argument("--run-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--report-root", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the frozen selection and print its size without loading the model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pilot_path = _repo_path(args.pilot_config)
    pilot = load_yaml_object(pilot_path)
    _validate_pilot_header(pilot)

    language = str(pilot["language"])
    split = str(pilot["split"])
    loader = P3BenchmarkLoader(
        REPO_ROOT,
        benchmark_version=str(pilot["benchmark_version"]),
        language=language,
    )
    tracks = _resolve_tracks(loader=loader, pilot=pilot, split=split)
    prompts = {
        track["track_id"]: load_p3_gate_prompt(
            REPO_ROOT,
            _repo_path(Path(str(track["prompt_config"]))),
        )
        for track in tracks
    }
    for track in tracks:
        prompt = prompts[track["track_id"]]
        if prompt.language != language:
            raise ValueError(
                f"Track prompt language differs from pilot language: {track['track_id']}"
            )

    run_root = _repo_path(args.run_root)
    configured_report_root = Path(str(pilot["report_root"]))
    report_root = _repo_path(args.report_root or configured_report_root)
    plans = _plan_runs(args.run_prefix, run_root, tracks)
    report_paths = {
        track["track_id"]: report_root / f"{args.run_prefix}.{track['track_id']}.json"
        for track in tracks
    }
    overview_path = report_root / f"{args.run_prefix}.json"
    _check_output_paths(plans=plans, report_paths=report_paths, overview_path=overview_path)

    total_instances = sum(len(track["instances"]) for track in tracks)
    total_steps = sum(_gate_step_count(source) for track in tracks for source in track["instances"])
    for track in tracks:
        steps = sum(_gate_step_count(source) for source in track["instances"])
        print(
            f"track={track['track_id']} dataset={track['dataset']} "
            f"instances={len(track['instances'])} maximum_gate_steps={steps}",
            flush=True,
        )
    print(f"total_instances={total_instances} maximum_gate_steps={total_steps}", flush=True)
    if args.dry_run:
        return 0

    model_path = _repo_path(args.model_config or Path(str(pilot["model_config"])))
    model_config = load_yaml_object(model_path)
    if model_config.get("provider") != "local_transformers":
        raise ValueError("Cross-dataset P3 batch requires a local_transformers model config")
    print("Loading the local model once for all P3 tracks.", flush=True)
    adapter = LocalTransformersAdapter(repo_root=REPO_ROOT, model_config=model_config)

    started_at = _now()
    track_summaries: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    all_traces: list[dict[str, Any]] = []
    all_inputs: list[dict[str, Any]] = []
    instance_index = 0
    for track in tracks:
        track_id = str(track["track_id"])
        prompt = prompts[track_id]
        track_metrics: list[dict[str, Any]] = []
        track_traces: list[dict[str, Any]] = []
        track_inputs: list[dict[str, Any]] = []
        for source in track["instances"]:
            instance_index += 1
            run_id, run_dir = plans[source.instance_id]
            print(
                f"[{instance_index}/{total_instances}] track={track_id} video_id={source.video_id}",
                flush=True,
            )
            run_dir.mkdir(parents=True)
            manifest = {
                "format_version": "p3_cross_dataset_runtime.v1",
                "run_id": run_id,
                "created_at": _now(),
                "status": "running",
                "benchmark_version": loader.benchmark_version,
                "language": language,
                "p3_instance_source_digest": loader.source_digest(),
                "dataset": source.dataset,
                "split": source.split,
                "video_id": source.video_id,
                "p3_instance_id": source.instance_id,
                "track_id": track_id,
                "trigger_policy_id": source.data["trigger_policy_id"],
                "event_type": source.data["event_type"],
                "selection_policy": pilot["selection"]["method"],
                "gate_step_count": _gate_step_count(source),
                "pilot_config_path": pilot_path.relative_to(REPO_ROOT).as_posix(),
                "model_config_path": model_path.relative_to(REPO_ROOT).as_posix(),
                "model_config_digest": sha256_file(model_path),
                "prompt_config_path": str(track["prompt_config"]),
                "prompt_config_digest": sha256_file(
                    _repo_path(Path(str(track["prompt_config"])))
                ),
                "provider": adapter.provider,
                "model": adapter.model,
                "prompt_template_id": prompt.template_id,
                "prompt_template_digest": prompt.digest,
                "media_policy": "full_prefix",
                "stream_cache_used": False,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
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
                )
                result = results[0]
                metric = score_p3_gate_result(
                    repo_root=REPO_ROOT,
                    instance=source.data,
                    result=result,
                )
                _write_json(run_dir / "gate_metrics.json", metric)
            except Exception as error:
                manifest.update(
                    {
                        "status": "failed",
                        "finished_at": _now(),
                        "error": {"code": type(error).__name__, "message": str(error)},
                    }
                )
                _write_json(run_dir / "run_manifest.json", manifest)
                raise

            manifest.update(
                {
                    "status": "completed" if result["status"] == "completed" else "failed",
                    "finished_at": _now(),
                    "gate_trace_count": len(traces),
                    "gate_stop_reason": result["stop_reason"],
                    "predicted_trigger_frame": result["predicted_trigger_frame"],
                    "gate_metric_outcome": metric["outcome"],
                }
            )
            _write_json(run_dir / "run_manifest.json", manifest)
            inputs = read_jsonl(run_dir / "gate_inputs.jsonl")
            track_metrics.append(metric)
            track_traces.extend(traces)
            track_inputs.extend(inputs)
            all_metrics.append(metric)
            all_traces.extend(traces)
            all_inputs.extend(inputs)
            print(
                f"[{instance_index}/{total_instances}] gate_steps={len(traces)} "
                f"predicted_trigger_frame={result['predicted_trigger_frame']} "
                f"outcome={metric['outcome']}",
                flush=True,
            )

        identity = {
            "benchmark_version": loader.benchmark_version,
            "language": language,
            "p3_instance_source_digest": loader.source_digest(),
            "trigger_policy_id": track["trigger_policy_id"],
            "event_type": track["event_type"],
            "provider": adapter.provider,
            "model": adapter.model,
            "model_config_digest": sha256_file(model_path),
            "prompt_template_id": prompt.template_id,
            "prompt_template_digest": prompt.digest,
        }
        summary = summarize_p3_gate_metrics(
            repo_root=REPO_ROOT,
            run_group_id=f"{args.run_prefix}.{track_id}",
            identity=identity,
            metrics=track_metrics,
            resources=_resource_summary(track_traces, track_inputs),
        )
        _write_json(report_paths[track_id], summary)
        track_summaries.append(summary)
        print(f"track_report={report_paths[track_id]}", flush=True)

    overview = _build_overview(
        run_prefix=args.run_prefix,
        pilot_path=pilot_path,
        model=adapter.model,
        started_at=started_at,
        track_summaries=track_summaries,
        metrics=all_metrics,
        resources=_resource_summary(all_traces, all_inputs),
        report_paths=report_paths,
    )
    _write_json(overview_path, overview)
    print(f"completed_instances={len(all_metrics)}", flush=True)
    print(f"overview_report={overview_path}", flush=True)
    return 0


def _validate_pilot_header(pilot: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "name",
        "benchmark_version",
        "language",
        "split",
        "model_config",
        "report_root",
        "selection",
        "tracks",
    }
    missing = sorted(required - pilot.keys())
    if missing:
        raise ValueError(f"P3 cross-dataset pilot is missing fields: {missing}")
    if pilot["schema_version"] != "p3_cross_dataset_gate_pilot.v1":
        raise ValueError("Unsupported P3 cross-dataset pilot schema")
    if pilot["language"] not in {"zh", "en"}:
        raise ValueError("P3 cross-dataset pilot language must be zh or en")
    if pilot["split"] not in {"train", "val", "test"}:
        raise ValueError("P3 cross-dataset pilot split is invalid")
    if not isinstance(pilot["tracks"], list) or not pilot["tracks"]:
        raise ValueError("P3 cross-dataset pilot must define at least one track")


def _resolve_tracks(
    *,
    loader: P3BenchmarkLoader,
    pilot: dict[str, Any],
    split: str,
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    seen_track_ids: set[str] = set()
    seen_instance_ids: set[str] = set()
    for raw_track in pilot["tracks"]:
        if not isinstance(raw_track, dict):
            raise ValueError("Each P3 pilot track must be an object")
        track = dict(raw_track)
        required = {
            "track_id",
            "dataset",
            "trigger_policy_id",
            "event_type",
            "prompt_config",
            "video_ids",
            "evaluator_only_strata",
        }
        missing = sorted(required - track.keys())
        if missing:
            raise ValueError(f"P3 pilot track is missing fields: {missing}")
        track_id = str(track["track_id"])
        if not re.fullmatch(r"[a-z0-9_]+", track_id):
            raise ValueError(f"Invalid P3 track_id: {track_id}")
        if track_id in seen_track_ids:
            raise ValueError(f"Duplicate P3 track_id: {track_id}")
        seen_track_ids.add(track_id)
        video_ids = [str(value) for value in track["video_ids"]]
        if not video_ids or len(video_ids) != len(set(video_ids)):
            raise ValueError(f"Track video_ids must be non-empty and unique: {track_id}")
        selected = loader.select_instances(
            datasets=[str(track["dataset"])],
            splits=[split],
            video_ids=video_ids,
        )
        by_video = {source.video_id: source for source in selected}
        missing_videos = [video_id for video_id in video_ids if video_id not in by_video]
        if missing_videos:
            raise ValueError(f"Track selection has unresolved videos: {track_id}: {missing_videos}")
        instances = [by_video[video_id] for video_id in video_ids]
        strata = track["evaluator_only_strata"]
        if not isinstance(strata, list) or len(strata) != len(instances):
            raise ValueError(f"Track strata count differs from video count: {track_id}")
        for source, stratum in zip(instances, strata):
            if source.instance_id in seen_instance_ids:
                raise ValueError(f"Duplicate P3 instance across tracks: {source.instance_id}")
            seen_instance_ids.add(source.instance_id)
            if source.data["trigger_policy_id"] != track["trigger_policy_id"]:
                raise ValueError(f"Track trigger policy mismatch: {source.instance_id}")
            if source.data["event_type"] != track["event_type"]:
                raise ValueError(f"Track event type mismatch: {source.instance_id}")
            expected = {
                "confirmation_frame": int(source.data["gold_event"]["confirmation_frame"]),
                "event_end_frame": int(source.data["gold_event"]["event_end_frame"]),
                "stream_frame_count": _gate_step_count(source),
            }
            actual = {field: int(stratum[field]) for field in expected}
            if actual != expected:
                raise ValueError(
                    f"Frozen P3 stratum has drifted: {source.instance_id}: "
                    f"expected={expected}, configured={actual}"
                )
        track["instances"] = instances
        resolved.append(track)
    return resolved


def _plan_runs(
    run_prefix: str,
    run_root: Path,
    tracks: list[dict[str, Any]],
) -> dict[str, tuple[str, Path]]:
    if not run_prefix or not re.fullmatch(r"[A-Za-z0-9._-]+", run_prefix):
        raise ValueError("run-prefix must contain only letters, digits, dot, underscore, or dash")
    plans: dict[str, tuple[str, Path]] = {}
    seen_run_ids: set[str] = set()
    for track in tracks:
        for source in track["instances"]:
            run_id = f"{run_prefix}-{track['track_id']}-{_slug(source.video_id)}"
            if run_id in seen_run_ids:
                raise ValueError(f"Duplicate planned P3 run_id: {run_id}")
            seen_run_ids.add(run_id)
            plans[source.instance_id] = (run_id, run_root / run_id)
    return plans


def _check_output_paths(
    *,
    plans: dict[str, tuple[str, Path]],
    report_paths: dict[str, Path],
    overview_path: Path,
) -> None:
    existing = [path for _, path in plans.values() if path.exists()]
    existing.extend(path for path in report_paths.values() if path.exists())
    if overview_path.exists():
        existing.append(overview_path)
    if existing:
        raise FileExistsError(f"Planned P3 outputs already exist: {existing[:5]}")


def _build_overview(
    *,
    run_prefix: str,
    pilot_path: Path,
    model: str,
    started_at: str,
    track_summaries: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    resources: dict[str, Any],
    report_paths: dict[str, Path],
) -> dict[str, Any]:
    outcomes = Counter(str(metric["outcome"]) for metric in metrics)
    delays = [
        int(metric["detection_delay_frames"])
        for metric in metrics
        if metric["detection_delay_frames"] is not None
    ]
    count = len(metrics)
    exact = sum(metric["exact_onset_hit"] is True for metric in metrics)
    window = sum(metric["event_window_hit"] is True for metric in metrics)
    return {
        "schema_version": "p3_cross_dataset_gate_summary.v1",
        "run_group_id": run_prefix,
        "pilot_config_path": pilot_path.relative_to(REPO_ROOT).as_posix(),
        "model": model,
        "started_at": started_at,
        "finished_at": _now(),
        "instance_count": count,
        "system_failure_count": outcomes["system_failure"],
        "outcome_counts": dict(sorted(outcomes.items())),
        "rates": {
            "exact_onset_accuracy": exact / count if count else None,
            "event_window_recall": window / count if count else None,
            "early_false_trigger_rate": outcomes["early_false_trigger"] / count if count else None,
            "late_outside_window_rate": outcomes["late_outside_window"] / count if count else None,
            "missed_event_rate": outcomes["missed_event"] / count if count else None,
            "system_failure_rate": outcomes["system_failure"] / count if count else None,
        },
        "delay_frames_on_window_hits": {
            "count": len(delays),
            "mean": mean(delays) if delays else None,
            "median": median(delays) if delays else None,
            "minimum": min(delays, default=None),
            "maximum": max(delays, default=None),
        },
        "resources": resources,
        "track_reports": [
            {
                "track_id": summary["run_group_id"].rsplit(".", 1)[-1],
                "trigger_policy_id": summary["trigger_policy_id"],
                "event_type": summary["event_type"],
                "instance_count": summary["instance_count"],
                "rates": summary["rates"],
                "report_path": report_paths[
                    summary["run_group_id"].rsplit(".", 1)[-1]
                ].relative_to(REPO_ROOT).as_posix(),
            }
            for summary in track_summaries
        ],
    }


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


def _gate_step_count(source: P3InstanceSource) -> int:
    stream = source.data["stream"]
    return (
        (int(stream["evaluator_end_frame"]) - int(stream["start_frame"]))
        // int(stream["frame_stride"])
        + 1
    )


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
