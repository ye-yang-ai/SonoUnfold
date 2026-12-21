"""Run Direct and CoT at each model's first-Yes P3 trigger frame."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.brachial_plexus_us.qa import build_brachial_qa  # noqa: E402
from usvqa.datasets.busv_breastvid.qa import build_busv_qa  # noqa: E402
from usvqa.datasets.maternal_fetal_iugc2024.p3_runtime import (  # noqa: E402
    materialize_iugc_p3_s_chain,
)
from usvqa.datasets.thyroid_cine_clip.qa import build_thyroid_qa  # noqa: E402
from usvqa.eval.config import (  # noqa: E402
    build_run_config,
    load_run_config,
    load_yaml_object,
    prompt_for_run_config,
    write_run_config,
)
from usvqa.eval.metrics import score_runtime_run  # noqa: E402
from usvqa.eval.runner import run_batch, run_conditioned_batch  # noqa: E402
from usvqa.models.providers.local_transformers import LocalTransformersAdapter  # noqa: E402
from usvqa.qa.jsonl import read_jsonl, write_jsonl  # noqa: E402
from usvqa.runtime.benchmark_loader import BenchmarkLoader, QaSourceRecord  # noqa: E402
from usvqa.runtime.hashing import source_record_digest  # noqa: E402
from usvqa.runtime.input_compiler import InputCompiler  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader, P3InstanceSource  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


TRACKS = ("model_triggered",)
MODES = ("direct", "model_conditioned", "gold_conditioned")
VALID_RUNS = {
    ("model_triggered", "direct"),
    ("model_triggered", "model_conditioned"),
    ("model_triggered", "gold_conditioned"),
}
PROMPTS_BY_LANGUAGE = {
    "en": {
        "direct": Path("configs/prompts/qa/direct/en/prompt.yaml"),
        "model_conditioned": Path("configs/prompts/qa/conditioned/en/model_conditioned.yaml"),
        "gold_conditioned": Path("configs/prompts/qa/conditioned/en/gold_conditioned.yaml"),
    },
    "zh": {
        "direct": Path("configs/prompts/qa/direct/zh/prompt.yaml"),
        "model_conditioned": Path("configs/prompts/qa/conditioned/zh/model_conditioned.yaml"),
        "gold_conditioned": Path("configs/prompts/qa/conditioned/zh/gold_conditioned.yaml"),
    },
}
PILOTS_BY_LANGUAGE = {
    "en": Path("configs/eval/legacy/pilots/p3_canonical_development_en.yaml"),
    "zh": Path("configs/eval/legacy/pilots/p3_canonical_development_zh.yaml"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-path", type=Path, required=True)
    parser.add_argument("--gate-run-prefix", required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-prefix")
    parser.add_argument("--split", action="append", choices=("train", "test"), dest="splits")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--execution-track", action="append", choices=TRACKS, dest="tracks")
    parser.add_argument("--reasoning-mode", action="append", choices=MODES, dest="modes")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tracks = tuple(dict.fromkeys(args.tracks or TRACKS))
    modes = tuple(dict.fromkeys(args.modes or MODES))
    if "model_conditioned" in modes and (
        "direct" not in modes or modes.index("direct") > modes.index("model_conditioned")
    ):
        raise ValueError("Model-conditioned P3 requires Direct to run first")
    selection = _read_object(_repo_path(args.selection_path))
    language = str(selection.get("language"))
    if language not in PROMPTS_BY_LANGUAGE:
        raise ValueError(f"Unsupported P3 S-chain language: {language}")
    rows = selection.get("instances")
    if not isinstance(rows, list) or not rows:
        raise ValueError("P3 S-chain requires a non-empty frozen instance selection")
    selected_splits = set(args.splits or selection.get("splits", []))
    if args.splits:
        rows = [row for row in rows if str(row.get("split")) in selected_splits]
        selection = dict(selection)
        selection["instances"] = rows
        selection["splits"] = sorted(selected_splits)
        selection["instance_count"] = len(rows)
    if not rows:
        raise ValueError(f"P3 S-chain selection is empty for splits={sorted(selected_splits)}")
    if args.expected_count is not None and len(rows) != args.expected_count:
        raise ValueError(
            f"P3 S-chain selected {len(rows)} instances, expected {args.expected_count}"
        )
    model_path = _repo_path(args.model_config)
    model_config = load_yaml_object(model_path)
    if model_config.get("provider") != "local_transformers":
        raise ValueError("Full P3 S-chain requires a local_transformers model config")
    run_root = _repo_path(args.run_root)
    output_root = _repo_path(
        args.output_root
        or Path("outputs/runs") / f"{args.gate_run_prefix}-s-chain"
    )
    run_prefix = args.run_prefix or args.gate_run_prefix
    loader = P3BenchmarkLoader(
        REPO_ROOT,
        benchmark_version=str(selection["benchmark_version"]),
        language=str(selection["language"]),
    )
    sources = _resolve_sources(loader, rows)
    gates = _load_gate_results(
        rows=rows,
        sources=sources,
        run_root=run_root,
        run_prefix=args.gate_run_prefix,
        model_config=model_config,
    )
    trigger_count = sum(gate["predicted_trigger_frame"] is not None for gate in gates.values())
    print(
        f"validated_gate_runs={len(gates)} model_trigger_count={trigger_count} "
        f"tracks={','.join(tracks)} "
        f"modes={','.join(modes)}",
        flush=True,
    )
    if args.dry_run:
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    track_sources: dict[str, list[QaSourceRecord]] = {}
    for track in tracks:
        track_dir = output_root / track
        qa_path = track_dir / "runtime_qa.evaluator_only.jsonl"
        if qa_path.exists():
            if not args.resume:
                raise FileExistsError(f"P3 S-chain materialization exists: {qa_path}")
            resumed_rows = read_jsonl(qa_path)
            for row in resumed_rows:
                instance_id = str(row.get("p3_instance_id"))
                if instance_id not in gates or instance_id not in sources:
                    raise ValueError(f"Unknown instance in resumed P3 materialization: {instance_id}")
                trigger = _downstream_query_frame(sources[instance_id], gates[instance_id])
                if row.get("query_source") != "model_first_positive" or int(row["query"]["frame"]) != trigger:
                    raise ValueError(f"Resumed P3 materialization is not tied to the first trigger: {instance_id}")
            track_sources[track] = _sources_from_rows(resumed_rows, qa_path, sources)
        else:
            track_sources[track] = _materialize_model_track(
                output_root=track_dir,
                sources=sources,
                gates=gates,
                language=str(selection["language"]),
            )
        print(f"track={track} materialized_items={len(track_sources[track])}", flush=True)

    write_jsonl(
        output_root / "p3_downstream_eligibility.jsonl",
        [
            {
                "p3_instance_id": instance_id,
                "p3_gate_outcome": _gate_outcome(source, gates[instance_id]),
                "reasoning_mode": "model_conditioned",
                "eligibility_status": (
                    "eligible"
                    if (gates[instance_id].get("status") == "completed"
                        and isinstance(gates[instance_id].get("predicted_trigger_frame"), int)
                        and not isinstance(gates[instance_id].get("predicted_trigger_frame"), bool))
                    else "not_eligible_no_valid_trigger"
                ),
            }
            for instance_id, source in sorted(sources.items())
        ],
    )

    adapter = LocalTransformersAdapter(repo_root=REPO_ROOT, model_config=model_config)
    state = {
        "format_version": "p3_full_s_chain_batch.v1",
        "gate_run_prefix": args.gate_run_prefix,
        "model": model_config["name"],
        "run_prefix": run_prefix,
        "instance_count": len(rows),
        "model_trigger_count": trigger_count,
        "tracks": list(tracks),
        "modes": list(modes),
        "status": "running",
        "updated_at": _now(),
        "runs": {},
    }
    state_path = output_root / "batch_state.json"
    _write_json(state_path, state)
    try:
        for track in tracks:
            for mode in modes:
                if (track, mode) not in VALID_RUNS:
                    state["runs"][f"{track}:{mode}"] = {
                        "status": "not_eligible_protocol_design",
                        "item_count": 0,
                    }
                    continue
                mode_sources = track_sources[track]
                summary = _run_mode(
                    output_root=output_root,
                    gate_run_prefix=run_prefix,
                    track=track,
                    mode=mode,
                    source_records=mode_sources,
                    adapter=adapter,
                    model_path=model_path,
                    benchmark_version=str(selection["benchmark_version"]),
                    language=language,
                    resume=args.resume,
                )
                state["runs"][f"{track}:{mode}"] = summary
                state["updated_at"] = _now()
                _write_json(state_path, state)
    except Exception as error:
        state.update(
            status="failed",
            finished_at=_now(),
            updated_at=_now(),
            error={"code": type(error).__name__, "message": str(error)},
        )
        _write_json(state_path, state)
        raise
    state.update(status="completed", finished_at=_now(), updated_at=_now())
    _write_json(state_path, state)
    print(f"state_path={state_path}")
    return 0


def _materialize_model_track(
    *,
    output_root: Path,
    sources: dict[str, P3InstanceSource],
    gates: dict[str, dict[str, Any]],
    language: str,
) -> list[QaSourceRecord]:
    query_frames = {
        source.video_id: _downstream_query_frame(source, gates[instance_id])
        for instance_id, source in sources.items()
        if gates[instance_id].get("status") == "completed"
        and isinstance(gates[instance_id].get("predicted_trigger_frame"), int)
        and not isinstance(gates[instance_id].get("predicted_trigger_frame"), bool)
    }
    output_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    reports: dict[str, Any] = {}

    for instance_id, source in sources.items():
        if source.dataset != "maternal_fetal_iugc2024" or source.video_id not in query_frames:
            continue
        materialized = materialize_iugc_p3_s_chain(
            repo_root=REPO_ROOT,
            source=source,
            execution_track="model_triggered",
            query_frame=query_frames[source.video_id],
            language=language,
            assets_root=output_root / "runtime_assets" / "maternal_fetal_iugc2024",
        )
        all_rows.extend(materialized["records"])
    reports["maternal_fetal_iugc2024"] = {
        "triggered_videos": sum(
            source.dataset == "maternal_fetal_iugc2024" and source.video_id in query_frames
            for source in sources.values()
        ),
        "qa_count": sum(row["video_id"].startswith("maternal_fetal_iugc2024__") for row in all_rows),
    }

    builders = {
        "brachial_plexus_us": build_brachial_qa,
        "busv_breastvid": build_busv_qa,
        "thyroid_cine_clip": build_thyroid_qa,
    }
    for dataset, builder in builders.items():
        mapping = {
            video_id: frame
            for video_id, frame in query_frames.items()
            if video_id.startswith(f"{dataset}__")
        }
        if not mapping:
            reports[dataset] = {"triggered_videos": 0, "qa_count": 0}
            continue
        kwargs: dict[str, Any] = {
            "language": language,
            "splits": {source.split for source in sources.values()},
            "p3_runtime_query_frames": mapping,
            "p3_execution_track": "model_triggered",
            "p3_plans": [
                source.data
                for source in sources.values()
                if source.dataset == dataset
            ],
        }
        kwargs["asset_root"] = output_root.relative_to(REPO_ROOT) / "runtime_assets" / dataset
        built = builder(REPO_ROOT, **kwargs)
        if built["errors"]:
            raise ValueError(f"{dataset} dynamic P3 materialization failed: {built['errors'][:5]}")
        dataset_rows = [row for row in built["records"] if row["protocol"] == "P3"]
        all_rows.extend(dataset_rows)
        reports[dataset] = {
            "triggered_videos": len(mapping),
            "qa_count": len(dataset_rows),
            "skipped_count": len(built["skipped"]),
        }

    qa_ids = [str(row["qa_id"]) for row in all_rows]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError("Dynamic P3 S-chain materialization produced duplicate QA IDs")
    source_by_instance = {source.instance_id: source for source in sources.values()}
    for row in all_rows:
        instance_id = str(row["p3_instance_id"])
        gate = gates[instance_id]
        outcome = _gate_outcome(source_by_instance[instance_id], gate)
        row["p3_gate_outcome"] = outcome
        row["eligibility_status"] = "eligible"
        row["query_source"] = "model_first_positive"
    all_rows.sort(key=lambda row: (str(row["video_id"]), str(row["chain_id"]), int(row["step"])))
    qa_path = output_root / "runtime_qa.evaluator_only.jsonl"
    write_jsonl(qa_path, all_rows)
    _write_json(
        output_root / "materialization_report.json",
        {
            "format_version": "p3_full_dynamic_s_chain_materialization.v1",
            "execution_track": "model_triggered",
            "triggered_video_count": len(query_frames),
            "no_trigger_count": sum(
                gate.get("predicted_trigger_frame") is None for gate in gates.values()
            ),
            "qa_count": len(all_rows),
            "datasets": reports,
        },
    )
    return _sources_from_rows(all_rows, qa_path, sources)


def _downstream_query_frame(source: P3InstanceSource, gate: dict[str, Any]) -> int:
    predicted = gate.get("predicted_trigger_frame")
    if gate.get("status") != "completed" or not isinstance(predicted, int) or isinstance(predicted, bool):
        raise ValueError("P3 S-chain requires a completed gate with a valid first Yes")
    return predicted


def _gate_outcome(source: P3InstanceSource, gate: dict[str, Any]) -> str:
    if gate.get("status") != "completed":
        return "invalid_response"
    predicted = gate.get("predicted_trigger_frame")
    if predicted is None:
        return "no_trigger"
    window = source.data["gold_event"].get("valid_detection_window") or {}
    start = int(window["start_frame"])
    end = int(window["end_frame"])
    if int(predicted) < start:
        return "early_trigger"
    if int(predicted) > end:
        return "late_trigger"
    return "correct"


def _run_mode(
    *,
    output_root: Path,
    gate_run_prefix: str,
    track: str,
    mode: str,
    source_records: list[QaSourceRecord],
    adapter: LocalTransformersAdapter,
    model_path: Path,
    benchmark_version: str,
    language: str,
    resume: bool,
) -> dict[str, Any]:
    if not source_records:
        return {"status": "skipped_no_materialized_items", "item_count": 0}
    mode_dir = output_root / track / mode
    if mode_dir.exists() and not resume:
        raise FileExistsError(f"P3 S-chain mode output exists: {mode_dir}")
    if not mode_dir.exists():
        loader = BenchmarkLoader(
            REPO_ROOT,
            benchmark_version=benchmark_version,
            language=language,
        )
        run_id = f"{gate_run_prefix}-s-chain-{track}-{mode}"
        run_config, _, prompt = build_run_config(
            repo_root=REPO_ROOT,
            run_id=run_id,
            output_dir=mode_dir,
            pilot_path=REPO_ROOT / PILOTS_BY_LANGUAGE[language],
            loader=loader,
            model_config_path=model_path,
            prompt_config_path=REPO_ROOT / PROMPTS_BY_LANGUAGE[language][mode],
        )
        validate_contract(REPO_ROOT, "run_config", run_config)
        compiler = InputCompiler(
            repo_root=REPO_ROOT,
            run_config=run_config,
            prompt_template=prompt,
        )
        compiled_items = compiler.compile_records(source_records)
        items = (
            compiled_items
            if mode == "direct"
            else [item for item in compiled_items if item["routing"]["stage"] != "S1"]
        )
        mode_dir.mkdir(parents=True)
        write_run_config(mode_dir / "run_config.yaml", run_config)
        write_jsonl(mode_dir / "compiled_inputs.jsonl", items)
        if mode != "direct":
            write_jsonl(mode_dir / "compiled_inputs.base.jsonl", items)
        if mode == "gold_conditioned":
            write_jsonl(
                mode_dir / "anchor_inputs.jsonl",
                [item for item in compiled_items if item["routing"]["stage"] == "S1"],
            )
    else:
        run_config = load_run_config(REPO_ROOT, mode_dir)
        prompt = prompt_for_run_config(REPO_ROOT, run_config)
        base_path = mode_dir / "compiled_inputs.base.jsonl"
        items = read_jsonl(base_path if mode != "direct" else mode_dir / "compiled_inputs.jsonl")

    metrics_path = mode_dir / "metrics.json"
    if resume and metrics_path.exists():
        metrics = _read_object(metrics_path)
        counts = metrics.get("counts", {})
        expected_run_id = str(run_config["run_id"])
        completed_run_id = str(metrics.get("run_id", ""))
        prediction_count = int(counts.get("prediction_records", -1))
        missing_predictions = int(counts.get("missing_predictions", -1))
        selected_items = int(counts.get("selected_items", -1))
        predictions_path = mode_dir / "predictions.jsonl"
        stored_prediction_count = len(read_jsonl(predictions_path)) if predictions_path.exists() else -1
        if (
            completed_run_id != expected_run_id
            or selected_items != len(items)
            or prediction_count != len(items)
            or stored_prediction_count != len(items)
            or missing_predictions != 0
        ):
            raise ValueError(
                "Cannot resume from inconsistent completed mode: "
                f"mode_dir={mode_dir} expected_run_id={expected_run_id!r} "
                f"completed_run_id={completed_run_id!r} item_count={len(items)} "
                f"selected_items={selected_items} prediction_count={prediction_count} "
                f"stored_prediction_count={stored_prediction_count} "
                f"missing_predictions={missing_predictions}"
            )
        print(
            f"track={track} mode={mode} items={len(items)} status=already_completed",
            flush=True,
        )
        return {
            "status": "completed",
            "item_count": len(items),
            "prediction_count": prediction_count,
            "correct_items": int(counts["correct_items"]),
            "failure_count": int(counts["api_failures"]) + int(counts["parse_failures"]),
            "accuracy": metrics["metrics"]["accuracy"],
            "macro_f1": metrics["metrics"]["macro_f1"],
        }

    source_by_qa = {record.qa_id: record for record in source_records}
    print(f"track={track} mode={mode} items={len(items)}", flush=True)
    if mode == "direct":
        predictions = run_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=items,
            prompt_template=prompt,
            adapter=adapter,
            predictions_path=mode_dir / "predictions.jsonl",
            failures_path=mode_dir / "failures.jsonl",
            resume=resume,
        )
        actual_items = items
    else:
        if mode == "model_conditioned":
            direct_dir = output_root / track / "direct"
            direct_items = read_jsonl(direct_dir / "compiled_inputs.jsonl")
            anchor_items = [
                item for item in direct_items if item["routing"]["stage"] == "S1"
            ]
            anchor_predictions = {
                str(row["item_id"]): row
                for row in read_jsonl(direct_dir / "predictions.jsonl")
            }
        else:
            anchor_items = read_jsonl(mode_dir / "anchor_inputs.jsonl")
            anchor_predictions = None
        predictions, actual_items = run_conditioned_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=items,
            source_by_qa=source_by_qa,
            prompt_template=prompt,
            adapter=adapter,
            predictions_path=mode_dir / "predictions.jsonl",
            failures_path=mode_dir / "failures.jsonl",
            resume=resume,
            anchor_items=anchor_items,
            anchor_predictions_by_item_id=anchor_predictions,
        )
        temporary = mode_dir / "compiled_inputs.materialized.tmp.jsonl"
        write_jsonl(temporary, actual_items)
        temporary.replace(mode_dir / "compiled_inputs.jsonl")
    metrics = score_runtime_run(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=actual_items,
        predictions=predictions,
        source_by_qa=source_by_qa,
        run_dir=mode_dir,
    )
    counts = metrics["counts"]
    return {
        "status": "completed",
        "item_count": len(items),
        "prediction_count": len(predictions),
        "correct_items": int(counts["correct_items"]),
        "failure_count": int(counts["api_failures"]) + int(counts["parse_failures"]),
        "accuracy": metrics["metrics"]["accuracy"],
        "macro_f1": metrics["metrics"]["macro_f1"],
    }


def _sources_from_rows(
    rows: list[dict[str, Any]],
    source_path: Path,
    p3_sources: dict[str, P3InstanceSource],
) -> list[QaSourceRecord]:
    result = []
    for line_number, row in enumerate(rows, 1):
        instance_id = str(row["p3_instance_id"])
        source = p3_sources.get(instance_id)
        if source is None:
            raise ValueError(f"S-chain row references unknown P3 instance: {instance_id}")
        raw = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        result.append(
            QaSourceRecord(
                dataset=source.dataset,
                split=source.split,
                source_path=source_path,
                line_number=line_number,
                source_digest=source_record_digest(raw),
                data=row,
            )
        )
    return result


def _resolve_sources(
    loader: P3BenchmarkLoader, rows: list[dict[str, Any]]
) -> dict[str, P3InstanceSource]:
    expected = {str(row["p3_instance_id"]) for row in rows}
    selected = list(loader.iter_instances(loader.datasets()))
    result = {source.instance_id: source for source in selected if source.instance_id in expected}
    if set(result) != expected:
        raise ValueError("Full P3 selection and current registry differ")
    return result


def _load_gate_results(
    *,
    rows: list[dict[str, Any]],
    sources: dict[str, P3InstanceSource],
    run_root: Path,
    run_prefix: str,
    model_config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        instance_id = str(row["p3_instance_id"])
        token = hashlib.sha256(instance_id.encode()).hexdigest()[:16]
        run_id = f"{run_prefix}-{row['dataset'].replace('_', '-')}-{token}"
        run_dir = run_root / run_id
        manifest = _read_object(run_dir / "run_manifest.json")
        gate_rows = read_jsonl(run_dir / "gate_results.jsonl")
        if manifest.get("status") != "completed" or len(gate_rows) != 1:
            raise ValueError(f"P3 gate run is incomplete: {run_dir}")
        if (
            manifest.get("p3_instance_id") != instance_id
            or manifest.get("model") != model_config.get("name")
            or gate_rows[0].get("p3_instance_id") != instance_id
        ):
            raise ValueError(f"P3 gate run identity mismatch: {run_dir}")
        result[instance_id] = gate_rows[0]
    return result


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
