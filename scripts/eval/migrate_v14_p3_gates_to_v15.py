#!/usr/bin/env python3
"""Migrate approved Benchmark v1.4 P3 gates into a UTEval v1.5 experiment."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config_layout import load_model_profile, load_suite_config  # noqa: E402
from usvqa.eval.p3_metrics import score_p3_gate_result  # noqa: E402
from usvqa.eval.selection import validate_selection_manifest  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.release.identity import validate_identity  # noqa: E402
from usvqa.release.runtime import ReleaseP3Loader  # noqa: E402
from usvqa.runtime.hashing import canonical_digest, sha256_file  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


MIGRATION_POLICY_ID = "p3-gate-v14-direct-adoption-v15-20261031"
DEFAULT_EXPERIMENT_ID = "p3-gate-v14-migrated-v15-20261031-01"
EXPECTED_SOURCE_INSTANCE_COUNT = 447

MIGRATIONS: dict[str, dict[str, str]] = {
    "glm_4_6v_flash": {
        "model_config": "configs/eval/models/open_source/glm_4_6v_flash.yaml",
        "source_prefix": "p3-glm-4-6v-flash-v1-4-en-test-447-binary-choice-v1-20261024-01",
        "source_report": "outputs/reports/p3_v1_4_en_binary_choice_v1/p3-glm-4-6v-flash-v1-4-en-test-447-binary-choice-v1-20261024-01.gate.json",
    },
    "huatuogpt_vision_7b": {
        "model_config": "configs/eval/models/open_source/huatuogpt_vision_7b.yaml",
        "source_prefix": "p3-huatuogpt-vision-7b-v1-4-en-test-447-binary-choice-xy-v1-20261024-01",
        "source_report": "outputs/reports/p3_v1_4_en_binary_choice_xy_v1/p3-huatuogpt-vision-7b-v1-4-en-test-447-binary-choice-xy-v1-20261024-01.gate.json",
    },
    "internvl3_5_8b": {
        "model_config": "configs/eval/models/open_source/internvl3_5_8b.yaml",
        "source_prefix": "p3-internvl3-5-8b-v1-4-en-test-447-20261022-01",
        "source_report": "outputs/reports/p3_v1_4_en/p3-internvl3-5-8b-v1-4-en-test-447-20261022-01.gate.json",
    },
    "llava_med_7b": {
        "model_config": "configs/eval/models/open_source/llava_med_7b.yaml",
        "source_prefix": "p3-llava-med-7b-v1-4-en-test-447-binary-choice-v1-20261024-01",
        "source_report": "outputs/reports/p3_v1_4_en_binary_choice_v1/p3-llava-med-7b-v1-4-en-test-447-binary-choice-v1-20261024-01.gate.json",
    },
    "lingshu_i_8b": {
        "model_config": "configs/eval/models/open_source/lingshu_i_8b.yaml",
        "source_prefix": "p3-lingshu-i-8b-v1-4-en-test-447-20261022-01",
        "source_report": "outputs/reports/p3_v1_4_en/p3-lingshu-i-8b-v1-4-en-test-447-20261022-01.gate.json",
    },
    "minicpm_v_4_5": {
        "model_config": "configs/eval/models/open_source/minicpm_v_4_5.yaml",
        "source_prefix": "p3-minicpm-v-4-5-v1-4-en-test-447-20261022-01",
        "source_report": "outputs/reports/p3_v1_4_en/p3-minicpm-v-4-5-v1-4-en-test-447-20261022-01.gate.json",
    },
    "qwen2_5_vl_7b": {
        "model_config": "configs/eval/models/open_source/qwen2_5_vl_7b.yaml",
        "source_prefix": "p3-qwen2-5-vl-7b-v1-4-en-test-447-20261022-01",
        "source_report": "outputs/reports/p3_v1_4_en/p3-qwen2-5-vl-7b-v1-4-en-test-447-20261022-01.gate.json",
    },
    "qwen3_vl_8b_instruct": {
        "model_config": "configs/eval/models/open_source/qwen3_vl_8b_instruct.yaml",
        "source_prefix": "p3-qwen3-vl-8b-v1-4-en-test-447-20261022-01",
        "source_report": "outputs/reports/p3_v1_4_en/p3-qwen3-vl-8b-v1-4-en-test-447-20261022-01.gate.json",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path("configs/eval/suites/formal.yaml"))
    parser.add_argument(
        "--release-root", type=Path, default=Path("data/releases/uteval_v1.5_test")
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("data/selections/uteval_v1.5_test_formal_en.json"),
    )
    parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--model", action="append", choices=tuple(MIGRATIONS))
    parser.add_argument("--write", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.experiment_id):
        raise ValueError("Experiment ID must be a lowercase path-safe slug")

    suite_path = _repo_path(args.suite)
    release_root = _repo_path(args.release_root)
    selection_path = _repo_path(args.selection)
    suite = load_suite_config(REPO_ROOT, suite_path)
    if suite["purpose"] != "formal" or "P3" not in suite["selection"]["protocols"]:
        raise ValueError("Migration requires the formal suite with P3 enabled")

    loader = ReleaseP3Loader(
        REPO_ROOT,
        release_root,
        "en",
        include_gold=True,
        allowed_statuses=("final",),
    )
    selection = _read_object(selection_path)
    validate_selection_manifest(
        repo_root=REPO_ROOT, release=loader.manifest, manifest=selection
    )
    sources = loader.select_instances(
        p3_ids=selection["p3_ids"], datasets=selection["datasets"]
    )
    if not sources:
        raise ValueError("Formal P3 selection contains no instances")
    source_by_id = {source.instance_id: source for source in sources}
    runtime_links = _load_runtime_links(release_root, set(source_by_id))
    source_by_video = {
        str(link["internal_video_id"]): {
            "source": source_by_id[p3_id],
            "link": link,
        }
        for p3_id, link in runtime_links.items()
    }
    if len(source_by_video) != len(sources):
        raise ValueError("Formal P3 release contains duplicate internal video IDs")

    identity = _release_identity(loader.manifest, selection)
    selected_models = list(dict.fromkeys(args.model or MIGRATIONS))
    plans = [
        _build_model_plan(
            model_id=model_id,
            config=MIGRATIONS[model_id],
            experiment_id=args.experiment_id,
            identity=identity,
            selection=selection,
            loader=loader,
            source_by_video=source_by_video,
        )
        for model_id in selected_models
    ]

    report = _migration_report(
        experiment_id=args.experiment_id,
        identity=identity,
        selection=selection,
        plans=plans,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not args.write:
        print("dry_run=passed")
        return 0

    target = REPO_ROOT / "outputs/experiments" / args.experiment_id
    if target.exists():
        raise FileExistsError(f"Migration experiment already exists: {target}")
    staging = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
    try:
        _write_experiment(
            staging=staging,
            target=target,
            experiment_id=args.experiment_id,
            suite_path=suite_path,
            release_root=release_root,
            selection_path=selection_path,
            identity=identity,
            selection=selection,
            plans=plans,
            report=report,
        )
        staging.replace(target)
    finally:
        if staging.exists():
            raise RuntimeError(f"Incomplete migration staging directory remains: {staging}")
    print(f"written={target.relative_to(REPO_ROOT).as_posix()}")
    return 0


def _build_model_plan(
    *,
    model_id: str,
    config: dict[str, str],
    experiment_id: str,
    identity: dict[str, str],
    selection: dict[str, Any],
    loader: ReleaseP3Loader,
    source_by_video: dict[str, Any],
) -> dict[str, Any]:
    model_path = _repo_path(Path(config["model_config"]))
    _, model_profile, provider_profile = load_model_profile(REPO_ROOT, model_path)
    if model_profile["model_id"] != model_id:
        raise ValueError(f"Model profile ID mismatch for {model_id}")
    if "P3" not in model_profile["capabilities"]["eligible_protocols"]:
        raise ValueError(f"Migrated model is not P3 eligible: {model_id}")

    old_by_video = _load_source_runs(config["source_prefix"])
    expected_videos = set(source_by_video)
    missing = sorted(expected_videos - set(old_by_video))
    if missing:
        raise ValueError(
            f"{model_id} source is missing selected release videos: {missing[:5]}"
        )

    run_id = f"{experiment_id}__{model_id}__p3__gate__a01"
    converted: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    mappings: list[dict[str, Any]] = []
    prompt_inventory: dict[tuple[str, str, str], dict[str, Any]] = {}
    source_started: list[str] = []
    source_finished: list[str] = []
    for video_id, release_entry in source_by_video.items():
        source = release_entry["source"]
        release_link = release_entry["link"]
        old = old_by_video[video_id]
        old_manifest = old["manifest"]
        old_result = old["result"]
        converted_result = _convert_result(
            result=old_result,
            source=source,
            run_id=f"{run_id}::{source.instance_id}",
        )
        validate_contract(REPO_ROOT, "p3_gate_result", converted_result)
        metric = score_p3_gate_result(
            repo_root=REPO_ROOT,
            instance=source.data,
            result=converted_result,
        )
        converted.append(converted_result)
        metrics.append(metric)
        mappings.append(
            {
                "video_id": video_id,
                "source_run_id": old_manifest["run_id"],
                "source_p3_instance_id": old_result["p3_instance_id"],
                "v1_5_internal_p3_instance_id": release_link["internal_p3_instance_id"],
                "v1_5_p3_id": source.instance_id,
                "v1_5_sample_id": source.video_id,
                "predicted_trigger_frame": converted_result["predicted_trigger_frame"],
                "outcome": metric["outcome"],
                "source_result_digest": canonical_digest(old_result),
            }
        )
        prompt_key = (
            str(old_manifest["prompt_template_id"]),
            str(old_manifest["prompt_template_digest"]),
            str(old_manifest["prompt_config_digest"]),
        )
        prompt_inventory[prompt_key] = {
            "template_id": prompt_key[0],
            "template_digest": prompt_key[1],
            "config_digest": prompt_key[2],
            "answer_format": str(old_manifest.get("answer_format", "binary_gate_json_v1")),
        }
        source_started.append(str(old_result["started_at"]))
        source_finished.append(str(old_result["finished_at"]))

    if len(converted) != len(source_by_video):
        raise ValueError(f"{model_id} did not convert the selected P3 instances")
    outcomes = Counter(str(metric["outcome"]) for metric in metrics)
    renamed_internal = sum(
        row["source_p3_instance_id"] != row["v1_5_internal_p3_instance_id"]
        for row in mappings
    )
    source_report = _repo_path(Path(config["source_report"]))
    model_relative = model_path.relative_to(REPO_ROOT).as_posix()
    provider_path = _repo_path(Path(str(model_profile["provider_config"])))
    return {
        "model_id": model_id,
        "model_profile": model_relative,
        "model_profile_digest": sha256_file(model_path),
        "provider_config_digest": sha256_file(provider_path),
        "provider_class": provider_profile["provider_class"],
        "source_capability_status": model_profile["capabilities"]["status"],
        "run_id": run_id,
        "source_prefix": config["source_prefix"],
        "source_report": source_report.relative_to(REPO_ROOT).as_posix(),
        "source_report_digest": sha256_file(source_report),
        "prompt_inventory": sorted(prompt_inventory.values(), key=lambda row: row["template_id"]),
        "results": converted,
        "metrics": metrics,
        "mappings": mappings,
        "outcome_counts": dict(sorted(outcomes.items())),
        "window_hits": sum(metric["event_window_hit"] is True for metric in metrics),
        "public_identity_remap_count": len(mappings),
        "renamed_internal_instance_count": renamed_internal,
        "source_started_at": min(source_started),
        "source_finished_at": max(source_finished),
        "release_p3_source_digest": loader.source_digest(),
        "selection_digest": selection["selection_digest"],
        "identity": identity,
    }


def _load_source_runs(prefix: str) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    paths = sorted((REPO_ROOT / "outputs/runs").glob(f"{prefix}-*/run_manifest.json"))
    for manifest_path in paths:
        manifest = _read_object(manifest_path)
        if manifest.get("status") != "completed":
            continue
        if manifest.get("benchmark_version") != "1.4" or manifest.get("language") != "en":
            raise ValueError(f"Unexpected source identity: {manifest_path}")
        result_path = manifest_path.parent / "gate_results.jsonl"
        rows = read_jsonl(result_path)
        if len(rows) != 1:
            raise ValueError(f"Expected one source gate result: {result_path}")
        result = rows[0]
        validate_contract(REPO_ROOT, "p3_gate_result", result)
        if result.get("status") != "completed":
            raise ValueError(f"Source gate result is not completed: {result_path}")
        video_id = str(manifest["video_id"])
        if video_id in runs:
            raise ValueError(f"Duplicate completed source video for {prefix}: {video_id}")
        runs[video_id] = {"manifest": manifest, "result": result}
    if len(runs) != EXPECTED_SOURCE_INSTANCE_COUNT:
        raise ValueError(
            f"{prefix} has {len(runs)} completed source videos, "
            f"expected {EXPECTED_SOURCE_INSTANCE_COUNT}"
        )
    return runs


def _load_runtime_links(
    release_root: Path, selected_p3_ids: set[str]
) -> dict[str, dict[str, Any]]:
    path = release_root / "evaluation/p3_runtime/sources.en.jsonl"
    links: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        p3_id = str(row["p3_id"])
        if p3_id not in selected_p3_ids:
            continue
        if p3_id in links:
            raise ValueError(f"Duplicate release runtime P3 ID: {p3_id}")
        if not row.get("internal_video_id") or not row.get("internal_p3_instance_id"):
            raise ValueError(f"Release runtime link is incomplete: {p3_id}")
        links[p3_id] = row
    missing = sorted(selected_p3_ids - set(links))
    if missing:
        raise ValueError(f"Release runtime links are missing P3 IDs: {missing[:5]}")
    return links


def _convert_result(*, result: dict[str, Any], source: Any, run_id: str) -> dict[str, Any]:
    return {
        "schema_version": "p3_gate_result.v1",
        "run_id": run_id,
        "p3_instance_id": source.instance_id,
        "dataset": str(source.data["dataset_id"]),
        "video_id": str(source.data["video_id"]),
        "evaluation_type": str(source.data["evaluation_type"]),
        "event_type": str(source.data["event_type"]),
        "status": str(result["status"]),
        "predicted_trigger_frame": result.get("predicted_trigger_frame"),
        "stop_reason": str(result["stop_reason"]),
        "last_processed_frame": int(result["last_processed_frame"]),
        "trace_count": int(result["trace_count"]),
        "started_at": str(result["started_at"]),
        "finished_at": str(result["finished_at"]),
    }


def _migration_report(
    *,
    experiment_id: str,
    identity: dict[str, str],
    selection: dict[str, Any],
    plans: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": "uteval.p3_gate_migration_report.v1",
        "migration_policy_id": MIGRATION_POLICY_ID,
        "experiment_id": experiment_id,
        "benchmark_version": "1.5",
        "selection_digest": selection["selection_digest"],
        "identity": identity,
        "decision": "adopt_completed_v1_4_gate_predictions_without_retesting",
        "model_count": len(plans),
        "models": [
            {
                "model_id": plan["model_id"],
                "status": "completed_migrated",
                "instance_count": len(plan["results"]),
                "public_identity_remap_count": plan["public_identity_remap_count"],
                "renamed_internal_instance_count": plan["renamed_internal_instance_count"],
                "window_hits": plan["window_hits"],
                "event_window_recall": plan["window_hits"] / len(plan["results"]),
                "outcome_counts": plan["outcome_counts"],
                "source_prefix": plan["source_prefix"],
                "source_report": plan["source_report"],
                "source_report_digest": plan["source_report_digest"],
            }
            for plan in plans
        ],
    }


def _write_experiment(
    *,
    staging: Path,
    target: Path,
    experiment_id: str,
    suite_path: Path,
    release_root: Path,
    selection_path: Path,
    identity: dict[str, str],
    selection: dict[str, Any],
    plans: list[dict[str, Any]],
    report: dict[str, Any],
) -> None:
    staging.mkdir(parents=True)
    (staging / "selection.json").write_bytes(selection_path.read_bytes())
    now = _now()
    experiment_runs: list[dict[str, Any]] = []
    for plan in plans:
        relative_run = Path("runs") / plan["model_id"] / "P3/gate/attempt-01"
        run_dir = staging / relative_run
        instances_dir = run_dir / "instances"
        instances_dir.mkdir(parents=True)
        for result, metric, mapping in zip(
            plan["results"], plan["metrics"], plan["mappings"], strict=True
        ):
            instance_dir = instances_dir / str(result["p3_instance_id"])
            instance_dir.mkdir()
            _write_jsonl(instance_dir / "gate_results.jsonl", [result])
            _write_json(instance_dir / "gate_metric.json", metric)
            _write_json(instance_dir / "migration_provenance.json", mapping)
        _write_jsonl(run_dir / "gate_metrics.jsonl", plan["metrics"])
        _write_json(
            run_dir / "migration_provenance.json",
            {
                "schema_version": "uteval.p3_gate_migration_provenance.v1",
                "migration_policy_id": MIGRATION_POLICY_ID,
                "source_benchmark_version": "1.4",
                "target_benchmark_version": "1.5",
                "source_prefix": plan["source_prefix"],
                "source_report": plan["source_report"],
                "source_report_digest": plan["source_report_digest"],
                "source_prompt_inventory": plan["prompt_inventory"],
                "source_capability_status": plan["source_capability_status"],
                "instance_mapping_digest": canonical_digest(plan["mappings"]),
                "instance_count": len(plan["mappings"]),
                "public_identity_remap_count": plan["public_identity_remap_count"],
                "renamed_internal_instance_count": plan["renamed_internal_instance_count"],
            },
        )
        _write_json(
            run_dir / "run_manifest.json",
            {
                "schema_version": "uteval.p3_gate_run_manifest.v1",
                "run_id": plan["run_id"],
                "status": "completed",
                "created_at": now,
                "identity": identity,
                "selection_digest": selection["selection_digest"],
                "release_p3_source_digest": plan["release_p3_source_digest"],
                "model_profile": plan["model_profile"],
                "model_profile_digest": plan["model_profile_digest"],
                "provider_config_digest": plan["provider_config_digest"],
                "provider_class": plan["provider_class"],
                "prompt_inventory": plan["prompt_inventory"],
                "instance_count": len(plan["results"]),
                "completed_instance_count": len(plan["results"]),
                "media_policy": "full_prefix",
                "stream_cache_used": False,
                "s_chain_status": "available",
                "execution_origin": "migrated_v1_4_gate",
                "migration_policy_id": MIGRATION_POLICY_ID,
                "source_started_at": plan["source_started_at"],
                "source_finished_at": plan["source_finished_at"],
                "finished_at": now,
                "updated_at": now,
            },
        )
        experiment_runs.append(
            {
                "run_id": plan["run_id"],
                "path": (target / relative_run).relative_to(REPO_ROOT).as_posix(),
                "model_profile": plan["model_profile"],
                "protocol": "P3",
                "reasoning_mode": "direct",
                "status": "completed",
            }
        )

    manifest = {
        "schema_version": "uteval.experiment.v1",
        "experiment_id": experiment_id,
        "created_at": now,
        "updated_at": now,
        "status": "completed",
        "purpose": "formal",
        "suite_manifest": suite_path.relative_to(REPO_ROOT).as_posix(),
        "release_root": release_root.relative_to(REPO_ROOT).as_posix(),
        "release_status": "final",
        "identity": identity,
        "selection_manifest": (target / "selection.json").relative_to(REPO_ROOT).as_posix(),
        "selection_digest": selection["selection_digest"],
        "runs": sorted(experiment_runs, key=lambda row: row["path"]),
    }
    validate_contract(REPO_ROOT, "experiment_manifest", manifest)
    _write_json(staging / "experiment_manifest.json", manifest)
    _write_json(staging / "migration_report.json", report)
    _write_text(staging / "migration_report.md", _render_markdown(report))


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# P3 Gate v1.4 to v1.5 Migration",
        "",
        f"- Policy: `{report['migration_policy_id']}`",
        f"- Experiment: `{report['experiment_id']}`",
        f"- Selection digest: `{report['selection_digest']}`",
        f"- Models: {report['model_count']}",
        "- Status: completed",
        "",
        "| Model | Instances | Public remaps | Internal ID renames | Window recall | Source |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for model in report["models"]:
        lines.append(
            "| {model_id} | {instance_count} | {public_identity_remap_count} | "
            "{renamed_internal_instance_count} | "
            "{recall:.2%} | `{source_prefix}` |".format(
                recall=model["event_window_recall"], **model
            )
        )
    lines.extend(
        [
            "",
            "These gates are adopted from completed v1.4 predictions by explicit project decision.",
            "Per-instance provenance preserves the original run ID, result digest, and ID mapping.",
        ]
    )
    return "\n".join(lines) + "\n"


def _release_identity(
    release: dict[str, Any], selection: dict[str, Any]
) -> dict[str, str]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    identity = {
        "benchmark_version": "1.5",
        "git_commit": commit,
        "data_release_digest": str(release["data_release_digest"]),
        "schema_digest": str(release["schema_digest"]),
        "prompt_bundle_digest": str(release["prompt_bundle_digest"]),
        "selection_digest": str(selection["selection_digest"]),
        "scorer_digest": str(release["scorer_digest"]),
    }
    validate_identity(identity)
    return identity


def _repo_path(path: Path) -> Path:
    resolved = (path if path.is_absolute() else REPO_ROOT / path).resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"Path must stay below the repository: {resolved}")
    return resolved


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
        newline="\n",
    )


def _write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8", newline="\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
