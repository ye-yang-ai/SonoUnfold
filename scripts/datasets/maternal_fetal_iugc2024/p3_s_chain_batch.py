"""Run IUGC P3 Direct and CoT at each model's first-Yes frame."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.maternal_fetal_iugc2024.p3_runtime import (  # noqa: E402
    DEFAULT_MODEL_CONFIG,
    resolve_iugc_p3_query_frame,
    run_iugc_p3_s_chain_modes,
)
from usvqa.eval.config import load_yaml_object  # noqa: E402
from usvqa.models.providers.local_transformers import LocalTransformersAdapter  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader, P3InstanceSource  # noqa: E402


ALL_TRACKS = ("model_triggered",)
ALL_MODES = ("direct", "model_conditioned", "gold_conditioned")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-run-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--gate-run-prefix", required=True)
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument(
        "--selection-path",
        type=Path,
        help="Restrict the batch to the exact video IDs in this JSON selection.",
    )
    parser.add_argument("--execution-track", action="append", choices=ALL_TRACKS, dest="tracks")
    parser.add_argument("--reasoning-mode", action="append", choices=ALL_MODES, dest="modes")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--state-path", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--max-instances",
        type=int,
        help="Run only the shortest N streams after validating the complete batch.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.expected_count <= 0:
        raise ValueError("--expected-count must be positive")
    if args.max_instances is not None and args.max_instances <= 0:
        raise ValueError("--max-instances must be positive")
    tracks = tuple(dict.fromkeys(args.tracks or ALL_TRACKS))
    modes = tuple(dict.fromkeys(args.modes or ALL_MODES))
    run_root = _repo_path(args.gate_run_root)
    model_path = _repo_path(args.model_config)
    state_path = _repo_path(
        args.state_path
        or Path("outputs/reports/p3_v1_4_zh")
        / f"{args.gate_run_prefix}-s-chain.batch_state.json"
    )
    model_config = load_yaml_object(model_path)
    if model_config.get("provider") != "local_transformers":
        raise ValueError("IUGC P3 S-chain batch requires a local_transformers model config")

    plans = _load_plans(
        run_root=run_root,
        run_prefix=args.gate_run_prefix,
        expected_count=args.expected_count,
        model_config=model_config,
        video_ids=(
            _selection_video_ids(args.selection_path)
            if args.selection_path is not None
            else None
        ),
    )
    if args.max_instances is not None:
        plans = plans[: args.max_instances]
    loader = P3BenchmarkLoader(REPO_ROOT, language="zh")
    sources = _resolve_sources(loader, plans)
    work = [
        (plan, sources[str(plan["manifest"]["p3_instance_id"])], track)
        for plan in plans
        for track in tracks
    ]
    completed = []
    pending = []
    for plan, source, track in work:
        output_root = Path(plan["run_dir"]) / "s_chain" / track
        if output_root.exists():
            if not args.resume:
                raise FileExistsError(f"P3 S-chain output already exists: {output_root}")
            summary = _completed_summary(
                output_root,
                source=source,
                execution_track=track,
                modes=modes,
            )
            completed.append(_progress_row(plan, track, summary, resumed=True))
        else:
            pending.append((plan, source, track))

    state: dict[str, Any] = {
        "format_version": "iugc_p3_s_chain_batch.v1",
        "gate_run_prefix": args.gate_run_prefix,
        "model": str(model_config["name"]),
        "model_config_path": model_path.relative_to(REPO_ROOT).as_posix(),
        "execution_tracks": list(tracks),
        "reasoning_modes": list(modes),
        "validated_gate_run_count": args.expected_count,
        "selected_instance_count": len(plans),
        "total_track_count": len(work),
        "status": "running",
        "started_at": _now(),
        "updated_at": _now(),
        "completed": completed,
    }
    _write_json(state_path, state)
    print(
        f"validated_gate_runs={args.expected_count} selected_instances={len(plans)} "
        f"completed_tracks={len(completed)} pending_tracks={len(pending)}",
        flush=True,
    )
    if not pending:
        state.update(
            {
                "status": "completed",
                "finished_at": _now(),
                "updated_at": _now(),
                "aggregate": _aggregate_summaries(work, modes=modes),
            }
        )
        _write_json(state_path, state)
        print(f"state_path={state_path}")
        return 0

    print("Loading the local model once for all pending S-chain tracks.", flush=True)
    adapter = LocalTransformersAdapter(repo_root=REPO_ROOT, model_config=model_config)
    try:
        for index, (plan, source, track) in enumerate(pending, 1):
            run_dir = Path(plan["run_dir"])
            output_root = run_dir / "s_chain" / track
            gate_result = plan["gate_result"]
            query_frame = resolve_iugc_p3_query_frame(
                source,
                execution_track=track,
                gate_result=gate_result,
            )
            print(
                f"[{index}/{len(pending)}] video_id={source.video_id} "
                f"track={track} query_frame={query_frame}",
                flush=True,
            )
            if query_frame is None:
                output_root.mkdir(parents=True)
                summary = {
                    "format_version": "iugc_p3_s_chain_modes.v1",
                    "p3_instance_id": source.instance_id,
                    "execution_track": track,
                    "query_frame": None,
                    "status": "skipped_no_model_trigger",
                    "modes": {},
                }
                _write_json(output_root / "run_summary.json", summary)
            else:
                summary = run_iugc_p3_s_chain_modes(
                    repo_root=REPO_ROOT,
                    output_root=output_root,
                    source=source,
                    execution_track=track,
                    query_frame=query_frame,
                    adapter=adapter,
                    model_config_path=model_path,
                    reasoning_modes=modes,
                    run_id_prefix=str(plan["manifest"]["run_id"]),
                    language=str(plan["manifest"]["language"]),
                )
            state["completed"].append(_progress_row(plan, track, summary, resumed=False))
            state["updated_at"] = _now()
            _write_json(state_path, state)
            print(
                f"[{index}/{len(pending)}] materialized={summary.get('materialized_count', 0)} "
                f"status={summary.get('status', 'completed')}",
                flush=True,
            )
    except Exception as error:
        state.update(
            {
                "status": "failed",
                "updated_at": _now(),
                "finished_at": _now(),
                "error": {"code": type(error).__name__, "message": str(error)},
            }
        )
        _write_json(state_path, state)
        raise

    state.update(
        {
            "status": "completed",
            "finished_at": _now(),
            "updated_at": _now(),
            "aggregate": _aggregate_summaries(work, modes=modes),
        }
    )
    _write_json(state_path, state)
    print(f"completed_tracks={len(state['completed'])}")
    print(f"state_path={state_path}")
    return 0


def _load_plans(
    *,
    run_root: Path,
    run_prefix: str,
    expected_count: int,
    model_config: dict[str, Any],
    video_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if video_ids is None:
        run_dirs = sorted(path for path in run_root.glob(f"{run_prefix}-*") if path.is_dir())
    else:
        run_dirs = [run_root / f"{run_prefix}-{_video_slug(video_id)}" for video_id in video_ids]
        missing = [path for path in run_dirs if not path.is_dir()]
        if missing:
            raise ValueError(f"Selected gate run directories are missing: {missing}")
    if len(run_dirs) != expected_count:
        raise ValueError(
            f"Expected {expected_count} gate run directories for {run_prefix}, found {len(run_dirs)}"
        )
    plans = []
    instance_ids: set[str] = set()
    video_ids: set[str] = set()
    for run_dir in run_dirs:
        manifest = _read_object(run_dir / "run_manifest.json")
        gate_result = _read_single_jsonl(run_dir / "gate_results.jsonl")
        if manifest.get("status") != "completed" or gate_result.get("status") != "completed":
            raise ValueError(f"Gate run is not completed: {run_dir}")
        if manifest.get("dataset") != "maternal_fetal_iugc2024" or manifest.get("split") != "test":
            raise ValueError(f"Gate run is not an IUGC test instance: {run_dir}")
        if manifest.get("provider") != model_config.get("provider") or manifest.get("model") != model_config.get("name"):
            raise ValueError(f"Gate run model differs from the S-chain model: {run_dir}")
        instance_id = str(manifest["p3_instance_id"])
        video_id = str(manifest["video_id"])
        if gate_result.get("p3_instance_id") != instance_id:
            raise ValueError(f"Gate result does not match its manifest: {run_dir}")
        if instance_id in instance_ids or video_id in video_ids:
            raise ValueError(f"Duplicate gate instance or video: {run_dir}")
        instance_ids.add(instance_id)
        video_ids.add(video_id)
        plans.append(
            {
                "run_dir": run_dir,
                "manifest": manifest,
                "gate_result": gate_result,
            }
        )
    return sorted(
        plans,
        key=lambda plan: (
            int(plan["manifest"].get("gate_trace_count", 10**9)),
            str(plan["manifest"]["video_id"]),
        ),
    )


def _selection_video_ids(path: Path) -> list[str]:
    selection_path = _repo_path(path)
    document = json.loads(selection_path.read_text(encoding="utf-8"))
    rows = document.get("instances") if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"P3 selection has no instances: {selection_path}")
    video_ids = [str(row["video_id"]) for row in rows]
    if len(video_ids) != len(set(video_ids)):
        raise ValueError(f"P3 selection contains duplicate video IDs: {selection_path}")
    return video_ids


def _video_slug(video_id: str) -> str:
    return video_id.rsplit("__", 1)[-1].replace("_", "-")


def _resolve_sources(
    loader: P3BenchmarkLoader,
    plans: list[dict[str, Any]],
) -> dict[str, P3InstanceSource]:
    video_ids = [str(plan["manifest"]["video_id"]) for plan in plans]
    selected = loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=["test"],
        video_ids=video_ids,
    )
    by_id = {source.instance_id: source for source in selected}
    expected = {str(plan["manifest"]["p3_instance_id"]) for plan in plans}
    if set(by_id) != expected:
        raise ValueError(
            f"Gate batch and current P3 registry differ: missing={sorted(expected - set(by_id))} "
            f"unexpected={sorted(set(by_id) - expected)}"
        )
    return by_id


def _completed_summary(
    output_root: Path,
    *,
    source: P3InstanceSource,
    execution_track: str,
    modes: tuple[str, ...],
) -> dict[str, Any]:
    summary_path = output_root / "run_summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Existing S-chain output is incomplete: {output_root}")
    summary = _read_object(summary_path)
    if summary.get("p3_instance_id") != source.instance_id:
        raise ValueError(f"Existing S-chain output belongs to another instance: {output_root}")
    if summary.get("execution_track") != execution_track:
        raise ValueError(f"Existing S-chain output uses another track: {output_root}")
    if summary.get("status") == "skipped_no_model_trigger":
        if execution_track != "model_triggered":
            raise ValueError(f"Only model-triggered S-chain may be skipped: {output_root}")
        return summary
    summaries = summary.get("modes")
    if not isinstance(summaries, dict) or any(mode not in summaries for mode in modes):
        raise ValueError(f"Existing S-chain output does not contain all requested modes: {output_root}")
    return summary


def _progress_row(
    plan: dict[str, Any],
    track: str,
    summary: dict[str, Any],
    *,
    resumed: bool,
) -> dict[str, Any]:
    return {
        "run_id": str(plan["manifest"]["run_id"]),
        "video_id": str(plan["manifest"]["video_id"]),
        "p3_instance_id": str(plan["manifest"]["p3_instance_id"]),
        "execution_track": track,
        "query_frame": summary.get("query_frame"),
        "status": summary.get("status", "completed"),
        "materialized_count": int(summary.get("materialized_count", 0)),
        "resumed": resumed,
    }


def _aggregate_summaries(
    work: list[tuple[dict[str, Any], P3InstanceSource, str]],
    *,
    modes: tuple[str, ...],
) -> dict[str, Any]:
    buckets: dict[tuple[str, str], dict[str, int]] = {}
    skipped_by_track: dict[str, int] = {}
    for plan, _, track in work:
        output_root = Path(plan["run_dir"]) / "s_chain" / track
        summary = _read_object(output_root / "run_summary.json")
        if summary.get("status") == "skipped_no_model_trigger":
            skipped_by_track[track] = skipped_by_track.get(track, 0) + 1
            continue
        for mode in modes:
            metrics = _read_object(output_root / mode / "metrics.json")
            counts = metrics["counts"]
            key = (track, mode)
            bucket = buckets.setdefault(
                key,
                {
                    "chain_count": 0,
                    "chain_exact_count": 0,
                    "selected_items": 0,
                    "prediction_records": 0,
                    "correct_items": 0,
                    "api_failures": 0,
                    "parse_failures": 0,
                    "missing_predictions": 0,
                },
            )
            bucket["chain_count"] += 1
            if int(counts["correct_items"]) == int(counts["selected_items"]):
                bucket["chain_exact_count"] += 1
            for name in (
                "selected_items",
                "prediction_records",
                "correct_items",
                "api_failures",
                "parse_failures",
                "missing_predictions",
            ):
                bucket[name] += int(counts[name])

    results: dict[str, Any] = {}
    for (track, mode), bucket in sorted(buckets.items()):
        selected = bucket["selected_items"]
        chains = bucket["chain_count"]
        results.setdefault(track, {})[mode] = {
            **bucket,
            "accuracy": bucket["correct_items"] / selected if selected else None,
            "chain_exact_rate": bucket["chain_exact_count"] / chains if chains else None,
        }
    return {
        "tracks": results,
        "skipped_no_model_trigger": skipped_by_track,
    }


def _repo_path(path: Path) -> Path:
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_single_jsonl(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError(f"Expected exactly one JSONL object: {path}")
    return rows[0]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
