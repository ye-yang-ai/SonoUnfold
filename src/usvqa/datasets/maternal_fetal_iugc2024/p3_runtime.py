"""IUGC-specific orchestration for one P3 streaming gate run."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from usvqa.eval.config import (
    build_run_config,
    load_p3_gate_prompt,
    load_yaml_object,
    write_run_config,
)
from usvqa.eval.p3_streaming import run_p3_gate
from usvqa.eval.p3_metrics import score_p3_gate_result
from usvqa.eval.metrics import score_runtime_run
from usvqa.eval.runner import run_batch, run_conditioned_batch
from usvqa.models.base import ModelAdapter
from usvqa.models.providers.local_transformers import LocalTransformersAdapter
from usvqa.qa.chains import assign_stage_bundle_dependencies
from usvqa.qa.jsonl import read_jsonl, write_jsonl
from usvqa.qa.validation import validate_qa_records
from usvqa.runtime.benchmark_loader import BenchmarkLoader, QaSourceRecord
from usvqa.runtime.hashing import canonical_digest, sha256_file, source_record_digest
from usvqa.runtime.input_compiler import InputCompiler
from usvqa.runtime.p3_loader import P3BenchmarkLoader, P3InstanceSource
from usvqa.runtime.schemas import validate_contract

from .qa import (
    DEFAULT_EVIDENCE,
    DEFAULT_FRAMES,
    DEFAULT_TEMPLATES,
    DEFAULT_VIDEOS,
    _answer_for,
    _asset_for,
    _group,
    _plane_frame_status,
    _question_text,
    _runtime_template,
)


DATASET_ID = "maternal_fetal_iugc2024"
DEFAULT_MODEL_CONFIG = Path("configs/eval/legacy/models/qwen2_5_vl_7b_local.yaml")
DEFAULT_GATE_PROMPT_CONFIG = Path("configs/eval/legacy/prompts/p3_gate_iugc_zh_v2.yaml")
DEFAULT_S_CHAIN_PILOT = Path("configs/eval/legacy/pilots/iugc_p3_s_chain_qwen2_5_vl_7b.yaml")
PROMPT_CONFIG_BY_MODE = {
    "direct": Path("configs/eval/legacy/prompts/direct_zh_v1.yaml"),
    "model_conditioned": Path("configs/eval/legacy/prompts/model_conditioned_zh_v3_json.yaml"),
    "gold_conditioned": Path("configs/eval/legacy/prompts/gold_conditioned_zh_v3_json.yaml"),
}
PROMPT_CONFIG_BY_LANGUAGE = {
    "zh": PROMPT_CONFIG_BY_MODE,
    "en": {
        "direct": Path("configs/eval/legacy/prompts/direct_en_v3.yaml"),
        "model_conditioned": Path("configs/eval/legacy/prompts/model_conditioned_en_v3.yaml"),
        "gold_conditioned": Path("configs/eval/legacy/prompts/gold_conditioned_en_v3.yaml"),
    },
}


def select_iugc_p3_instance(
    loader: P3BenchmarkLoader,
    *,
    split: str = "test",
    video_id: str | None = None,
) -> P3InstanceSource:
    """Select an explicit video, or the shortest deterministic IUGC stream."""
    instances = loader.select_instances(
        datasets=[DATASET_ID],
        splits=[split],
        video_ids=[video_id] if video_id else None,
    )
    if not instances:
        selector = video_id or "shortest stream"
        raise ValueError(f"No IUGC P3 streaming instance matches {split=}, selector={selector!r}")
    instances.sort(key=lambda source: (_gate_step_count(source), source.video_id, source.instance_id))
    return instances[0]


def run_iugc_p3_runtime(
    *,
    repo_root: Path,
    run_dir: Path,
    run_id: str,
    split: str = "test",
    video_id: str | None = None,
    model_config_path: Path = DEFAULT_MODEL_CONFIG,
    prompt_config_path: Path = DEFAULT_GATE_PROMPT_CONFIG,
    adapter: ModelAdapter | None = None,
    max_retries: int = 0,
    retry_retryable_errors: bool = True,
) -> tuple[P3InstanceSource, dict[str, Any], list[dict[str, Any]]]:
    """Run one IUGC stream through the real local adapter or an injected test adapter."""
    repo_root = repo_root.resolve()
    run_dir = run_dir if run_dir.is_absolute() else repo_root / run_dir
    run_dir = run_dir.resolve()
    if not run_id:
        raise ValueError("IUGC P3 run_id must not be empty")
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")

    model_path = model_config_path if model_config_path.is_absolute() else repo_root / model_config_path
    model_path = model_path.resolve()
    prompt_config = prompt_config_path if prompt_config_path.is_absolute() else repo_root / prompt_config_path
    prompt_config = prompt_config.resolve()
    model_config = load_yaml_object(model_path)
    if model_config.get("provider") != "local_transformers" and adapter is None:
        raise ValueError("IUGC P3 runtime requires a local_transformers model config")

    prompt = load_p3_gate_prompt(repo_root, prompt_config)
    loader = P3BenchmarkLoader(repo_root, language=prompt.language)
    source = select_iugc_p3_instance(loader, split=split, video_id=video_id)
    active_adapter = adapter or LocalTransformersAdapter(
        repo_root=repo_root,
        model_config=model_config,
    )

    run_dir.mkdir(parents=True)
    manifest = {
        "format_version": "iugc_p3_runtime.v1",
        "run_id": run_id,
        "created_at": _now(),
        "status": "running",
        "benchmark_version": loader.benchmark_version,
        "language": prompt.language,
        "p3_instance_source_digest": loader.source_digest(),
        "dataset": DATASET_ID,
        "split": source.split,
        "video_id": source.video_id,
        "p3_instance_id": source.instance_id,
        "trigger_policy_id": source.data["trigger_policy_id"],
        "event_type": source.data["event_type"],
        "selection_policy": "explicit_video_id" if video_id else "shortest_stream_then_video_id",
        "gate_step_count": _gate_step_count(source),
        "model_config_path": model_path.relative_to(repo_root).as_posix(),
        "model_config_digest": sha256_file(model_path),
        "prompt_config_path": prompt_config.relative_to(repo_root).as_posix(),
        "prompt_config_digest": sha256_file(prompt_config),
        "provider": active_adapter.provider,
        "model": active_adapter.model,
        "prompt_template_id": prompt.template_id,
        "prompt_template_digest": prompt.digest,
        "media_policy": "full_prefix",
        "stream_cache_used": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    manifest_path = run_dir / "run_manifest.json"
    _write_json(manifest_path, manifest)

    try:
        results, traces = run_p3_gate(
            repo_root=repo_root,
            run_id=run_id,
            instances=[source],
            prompt_template=prompt,
            adapter=active_adapter,
            inputs_path=run_dir / "gate_inputs.jsonl",
            trace_path=run_dir / "gate_trace.jsonl",
            results_path=run_dir / "gate_results.jsonl",
            failures_path=run_dir / "gate_failures.jsonl",
            max_retries=max_retries,
            retry_retryable_errors=retry_retryable_errors,
        )
    except Exception as error:
        manifest.update(
            {
                "status": "failed",
                "finished_at": _now(),
                "error": {"code": type(error).__name__, "message": str(error)},
            }
        )
        _write_json(manifest_path, manifest)
        raise

    result = results[0]
    gate_metric = score_p3_gate_result(
        repo_root=repo_root,
        instance=source.data,
        result=result,
    )
    _write_json(run_dir / "gate_metrics.json", gate_metric)
    manifest.update(
        {
            "status": "completed" if result["status"] == "completed" else "failed",
            "finished_at": _now(),
            "gate_trace_count": len(traces),
            "gate_stop_reason": result["stop_reason"],
            "predicted_trigger_frame": result["predicted_trigger_frame"],
            "gate_metric_outcome": gate_metric["outcome"],
        }
    )
    _write_json(manifest_path, manifest)
    return source, result, traces


def resolve_iugc_p3_query_frame(
    source: P3InstanceSource,
    *,
    execution_track: str,
    gate_result: dict[str, Any] | None = None,
) -> int | None:
    if execution_track != "model_triggered":
        raise ValueError("UTEval 1.5 IUGC P3 supports only model-triggered execution")
    if gate_result is None:
        raise ValueError("model_triggered S-chain requires a gate result")
    if gate_result.get("p3_instance_id") != source.instance_id:
        raise ValueError("P3 gate result does not belong to the selected instance")
    frame = gate_result.get("predicted_trigger_frame")
    if frame is not None and not isinstance(frame, int):
        raise ValueError("P3 predicted_trigger_frame must be an integer or null")
    return frame


def materialize_iugc_p3_s_chain(
    *,
    repo_root: Path,
    source: P3InstanceSource,
    execution_track: str,
    query_frame: int,
    language: str = "zh",
    assets_root: Path | None = None,
) -> dict[str, Any]:
    """Rebuild evaluator-owned IUGC P3 QA at the model's first-Yes frame."""
    repo_root = repo_root.resolve()
    runtime_assets_root = (
        assets_root.resolve()
        if assets_root is not None
        else repo_root
        / "data/annotations/benchmark_v1.4/maternal_fetal_iugc2024/assets/P3/overlays"
    )
    if source.dataset != DATASET_ID:
        raise ValueError(f"IUGC materializer received another dataset: {source.dataset}")
    expected_frame = resolve_iugc_p3_query_frame(
        source,
        execution_track=execution_track,
        gate_result={
            "p3_instance_id": source.instance_id,
            "predicted_trigger_frame": query_frame,
        },
    )
    if expected_frame != query_frame:
        raise ValueError("P3 runtime query frame differs from the model's first Yes")
    stream = source.data["stream"]
    start = int(stream["start_frame"])
    end = int(stream["evaluator_end_frame"])
    stride = int(stream["frame_stride"])
    if query_frame < start or query_frame > end or (query_frame - start) % stride:
        raise ValueError(f"IUGC P3 query frame is outside the stream: {source.instance_id}:{query_frame}")

    videos = {str(row["video_id"]): row for row in read_jsonl(repo_root / DEFAULT_VIDEOS)}
    video = videos.get(source.video_id)
    if video is None:
        raise ValueError(f"IUGC P3 video manifest row is missing: {source.video_id}")
    all_evidence = read_jsonl(repo_root / DEFAULT_EVIDENCE)
    evidence_rows = [row for row in all_evidence if row.get("video_id") == source.video_id]
    evidence_by_id = {str(row["evidence_id"]): row for row in all_evidence}
    grouped = _group(evidence_rows)
    frame_paths = {
        (str(row["video_id"]), int(row["frame_index"])): str(row["path"])
        for row in read_jsonl(repo_root / DEFAULT_FRAMES)
        if row.get("video_id") == source.video_id
    }
    template_document = json.loads((repo_root / DEFAULT_TEMPLATES).read_text(encoding="utf-8"))
    templates_by_id = {
        str(template["template_id"]): template
        for template in template_document["templates"]
    }
    template_ids = [str(value) for value in source.data["s_chain_template_ids"]]
    missing_templates = [template_id for template_id in template_ids if template_id not in templates_by_id]
    if missing_templates:
        raise ValueError(f"IUGC P3 runtime templates are missing: {missing_templates}")

    chain_id = str(source.data["execution_tracks"][execution_track]["chain_id"])
    frame_role = "first_model_positive_frame"
    trigger_event_id = f"{source.instance_id}__model_trigger__f{query_frame}"
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    asset_rows: list[dict[str, Any]] = []
    for template_id in template_ids:
        canonical_template = templates_by_id[template_id]
        template = _runtime_template(canonical_template)
        ineligible_reason = _runtime_ineligible_reason(template, grouped, query_frame)
        if ineligible_reason is not None:
            skipped.append({"template_id": template_id, "reason": ineligible_reason})
            continue
        seed = int(
            canonical_digest(
                {
                    "p3_instance_id": source.instance_id,
                    "execution_track": execution_track,
                    "query_frame": query_frame,
                    "template_id": template_id,
                }
            )[:16],
            16,
        )
        answer_data = _answer_for(
            template,
            grouped,
            query_frame,
            video,
            language,
            seed,
            query_frame,
        )
        if answer_data is None:
            skipped.append({"template_id": template_id, "reason": "insufficient_evidence_at_query_frame"})
            continue
        choices, answer, answer_evidence, answer_rule = answer_data
        step = len(records) + 1
        stage = str(template["skill"])
        suffix = template_id.split("_", 2)[-1]
        qa_id = (
            f"{source.video_id}__p3_{execution_track}__{stage.lower()}__"
            f"{suffix}__{query_frame}__{step:03d}"
        )
        row: dict[str, Any] = {
            "qa_id": qa_id,
            "template_id": template_id,
            "video_id": source.video_id,
            "protocol": "P3",
            "chain_id": chain_id,
            "step": step,
            "depends_on": [],
            "context_from": [],
            "cot": dict(template.get("cot") or {}),
            "query": {
                "frame": query_frame,
                "trigger": "p3_event_gate",
                "mode": "p3_s_chain_anchor",
                "frame_role": frame_role,
                "input_policy": "prefix_only",
                "visible_frame_end": query_frame,
                "end_of_stream": False,
                "source_end_known": False,
            },
            "question": _question_text(template, language),
            "response_type": "single_choice",
            "choices": choices,
            "answer": answer,
            "answer_rule": answer_rule,
            "skill": stage,
            "answer_evidence_ids": [str(item["evidence_id"]) for item in answer_evidence],
            "p3_instance_id": source.instance_id,
            "trigger_policy_id": str(source.data["trigger_policy_id"]),
            "trigger_event_id": trigger_event_id,
            "p3_trigger_type": "streaming_event",
            "execution_track": execution_track,
            "runtime_gold_policy": {
                "rule": str(template["gold_policy"]["rule"]),
                "recomputed_at_query_frame": True,
                "frame_substitution": False,
            },
        }
        if template["kind"] in {"landmark_overlay", "mask_overlay", "measurement_overlay"}:
            asset = _asset_for(
                template,
                repo_root=repo_root,
                video_id=source.video_id,
                frame=query_frame,
                frame_paths=frame_paths,
                evidence_rows=evidence_rows,
                assets_root=runtime_assets_root,
                allow_external_assets=assets_root is not None,
            )
            if asset is None:
                skipped.append({"template_id": template_id, "reason": "overlay_source_missing_at_query_frame"})
                continue
            row["choice_assets"], asset_row = asset
            row["reference_asset"] = asset_row["reference_asset"]
            row["answer"] = asset_row["correct_choice"]
            asset_rows.append(asset_row)
        records.append(row)

    if not records:
        raise ValueError(f"IUGC P3 S-chain has no materializable QA at frame {query_frame}")
    assign_stage_bundle_dependencies(records)
    validation_errors = validate_qa_records(
        records,
        videos,
        evidence_by_id,
        repo_root=repo_root,
    )
    if validation_errors:
        raise ValueError(f"IUGC P3 runtime QA validation failed: {validation_errors[:5]}")
    return {
        "records": records,
        "asset_rows": asset_rows,
        "report": {
            "format_version": "iugc_p3_s_chain_materialization.v1",
            "p3_instance_id": source.instance_id,
            "video_id": source.video_id,
            "execution_track": execution_track,
            "query_frame": query_frame,
            "template_count": len(template_ids),
            "materialized_count": len(records),
            "skipped_count": len(skipped),
            "skipped": skipped,
        },
    }


def run_iugc_p3_s_chain_modes(
    *,
    repo_root: Path,
    output_root: Path,
    source: P3InstanceSource,
    execution_track: str,
    query_frame: int,
    adapter: ModelAdapter,
    model_config_path: Path = DEFAULT_MODEL_CONFIG,
    reasoning_modes: tuple[str, ...] = ("direct", "model_conditioned", "gold_conditioned"),
    pilot_path: Path = DEFAULT_S_CHAIN_PILOT,
    run_id_prefix: str | None = None,
    language: str = "zh",
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    output_root = output_root if output_root.is_absolute() else repo_root / output_root
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"P3 S-chain output already exists: {output_root}")
    modes = tuple(dict.fromkeys(reasoning_modes))
    if language not in PROMPT_CONFIG_BY_LANGUAGE:
        raise ValueError(f"Unsupported P3 S-chain language: {language}")
    prompt_configs = PROMPT_CONFIG_BY_LANGUAGE[language]
    if not modes or any(mode not in prompt_configs for mode in modes):
        raise ValueError(f"Unsupported P3 S-chain reasoning modes: {modes}")
    if "model_conditioned" in modes and (
        "direct" not in modes or modes.index("direct") > modes.index("model_conditioned")
    ):
        raise ValueError("P3 Model-conditioned execution requires Direct to run first")

    output_root.mkdir(parents=True)
    materialized = materialize_iugc_p3_s_chain(
        repo_root=repo_root,
        source=source,
        execution_track=execution_track,
        query_frame=query_frame,
        language=language,
        assets_root=output_root / "runtime_assets",
    )
    runtime_qa_path = output_root / "runtime_qa.evaluator_only.jsonl"
    write_jsonl(runtime_qa_path, materialized["records"])
    write_jsonl(output_root / "runtime_assets.evaluator_only.jsonl", materialized["asset_rows"])
    _write_json(output_root / "materialization_report.json", materialized["report"])
    source_records = build_iugc_p3_runtime_sources(
        source=source,
        source_path=runtime_qa_path,
        rows=materialized["records"],
    )
    source_by_qa = {record.qa_id: record for record in source_records}
    loader = BenchmarkLoader(repo_root, language=language)
    pilot = pilot_path if pilot_path.is_absolute() else repo_root / pilot_path
    model_path = model_config_path if model_config_path.is_absolute() else repo_root / model_config_path
    effective_run_id_prefix = run_id_prefix or output_root.name
    if not effective_run_id_prefix:
        raise ValueError("P3 S-chain run_id_prefix must not be empty")
    summaries: dict[str, Any] = {}
    direct_anchor_items: list[dict[str, Any]] = []
    direct_anchor_predictions: dict[str, dict[str, Any]] = {}
    for mode in modes:
        mode_dir = output_root / mode
        run_id = f"{effective_run_id_prefix}-{execution_track}-{mode}"
        prompt_config = repo_root / prompt_configs[mode]
        run_config, _, prompt_template = build_run_config(
            repo_root=repo_root,
            run_id=run_id,
            output_dir=mode_dir,
            pilot_path=pilot,
            loader=loader,
            model_config_path=model_path,
            prompt_config_path=prompt_config,
        )
        run_config["selection"]["splits"] = [source.split]
        validate_contract(repo_root, "run_config", run_config)
        compiler = InputCompiler(
            repo_root=repo_root,
            run_config=run_config,
            prompt_template=prompt_template,
        )
        compiled_items = compiler.compile_records(source_records)
        items = (
            compiled_items
            if mode == "direct"
            else [item for item in compiled_items if item["routing"]["stage"] != "S1"]
        )
        mode_dir.mkdir(parents=True)
        write_run_config(mode_dir / "run_config.yaml", run_config)
        if mode == "direct":
            write_jsonl(mode_dir / "compiled_inputs.jsonl", items)
            predictions = run_batch(
                repo_root=repo_root,
                run_config=run_config,
                items=items,
                prompt_template=prompt_template,
                adapter=adapter,
                predictions_path=mode_dir / "predictions.jsonl",
                failures_path=mode_dir / "failures.jsonl",
            )
            actual_items = items
            direct_anchor_items = [
                item for item in items if item["routing"]["stage"] == "S1"
            ]
            direct_anchor_predictions = {
                str(prediction["item_id"]): prediction for prediction in predictions
            }
        else:
            write_jsonl(mode_dir / "compiled_inputs.base.jsonl", items)
            predictions, actual_items = run_conditioned_batch(
                repo_root=repo_root,
                run_config=run_config,
                items=items,
                source_by_qa=source_by_qa,
                prompt_template=prompt_template,
                adapter=adapter,
                predictions_path=mode_dir / "predictions.jsonl",
                failures_path=mode_dir / "failures.jsonl",
                anchor_items=(
                    direct_anchor_items
                    if mode == "model_conditioned"
                    else [
                        item for item in compiled_items
                        if item["routing"]["stage"] == "S1"
                    ]
                ),
                anchor_predictions_by_item_id=(
                    direct_anchor_predictions if mode == "model_conditioned" else None
                ),
            )
            write_jsonl(mode_dir / "compiled_inputs.jsonl", actual_items)
        metrics = score_runtime_run(
            repo_root=repo_root,
            run_config=run_config,
            items=actual_items,
            predictions=predictions,
            source_by_qa=source_by_qa,
            run_dir=mode_dir,
        )
        summaries[mode] = {
            "run_id": run_id,
            "item_count": len(items),
            "prediction_count": len(predictions),
            "failure_count": sum(
                prediction["status"] != "completed" or prediction["parse_status"] != "ok"
                for prediction in predictions
            ),
            "accuracy": metrics["metrics"]["accuracy"],
            "macro_f1": metrics["metrics"]["macro_f1"],
        }
    summary = {
        "format_version": "iugc_p3_s_chain_modes.v1",
        "p3_instance_id": source.instance_id,
        "execution_track": execution_track,
        "query_frame": query_frame,
        "language": language,
        "materialized_count": len(source_records),
        "modes": summaries,
    }
    _write_json(output_root / "run_summary.json", summary)
    return summary


def _runtime_ineligible_reason(
    template: dict[str, Any],
    grouped: dict[str, list[dict[str, Any]]],
    query_frame: int,
) -> str | None:
    kind = str(template["kind"])
    segmentation = [
        row
        for row in grouped.get("segmentation", [])
        if row.get("frame_start") == query_frame and row.get("frame_end") == query_frame
    ]
    measurement = [
        row
        for row in grouped.get("fetal_head_measurement", [])
        if row.get("frame_start") == query_frame and row.get("frame_end") == query_frame
    ]
    if kind in {"landmark_overlay", "measurement_overlay"} and not (segmentation and measurement):
        return "current_frame_has_no_segmentation_and_measurement_pair"
    if kind == "mask_overlay" and not segmentation:
        return "current_frame_has_no_segmentation"
    if kind == "numeric_interval" and not measurement:
        return "current_frame_has_no_measurement"
    if kind == "action":
        plane_status = _plane_frame_status(grouped, query_frame)
        if plane_status is None:
            return "current_frame_has_no_plane_label"
    return None


def build_iugc_p3_runtime_sources(
    *,
    source: P3InstanceSource,
    source_path: Path,
    rows: list[dict[str, Any]],
) -> list[QaSourceRecord]:
    records: list[QaSourceRecord] = []
    for line_number, row in enumerate(rows, 1):
        raw_line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        records.append(
            QaSourceRecord(
                dataset=source.dataset,
                split=source.split,
                source_path=source_path,
                line_number=line_number,
                source_digest=source_record_digest(raw_line),
                data=row,
            )
        )
    return records


def _gate_step_count(source: P3InstanceSource) -> int:
    stream = source.data["stream"]
    return len(
        range(
            int(stream["start_frame"]),
            int(stream["evaluator_end_frame"]) + 1,
            int(stream["frame_stride"]),
        )
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
