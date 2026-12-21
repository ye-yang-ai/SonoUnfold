"""Prepare or execute the release-native P3 event gate inside one experiment."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_yaml_object  # noqa: E402
from usvqa.eval.config_layout import load_model_profile, load_suite_config  # noqa: E402
from usvqa.eval.experiment import (  # noqa: E402
    register_experiment_run,
    update_experiment_run_status,
)
from usvqa.eval.p3_metrics import score_p3_gate_result  # noqa: E402
from usvqa.eval.p3_gate_migrations import resolve_migrated_p3_gate  # noqa: E402
from usvqa.eval.p3_streaming import run_p3_gate  # noqa: E402
from usvqa.eval.prompts import P3GatePromptTemplate  # noqa: E402
from usvqa.eval.selection import validate_selection_manifest  # noqa: E402
from usvqa.models.registry import create_adapter  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.release.identity import validate_identity  # noqa: E402
from usvqa.release.runtime import ReleaseFrameStore, ReleaseP3Loader  # noqa: E402
from usvqa.runtime.hashing import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--max-instances", type=int)
    parser.add_argument("--probe-p3-id", help="Run one selected P3 instance for a bounded probe.")
    parser.add_argument(
        "--stop-after-instances",
        type=int,
        help="Stop after this many completed instances while preserving the full run identity.",
    )
    parser.add_argument(
        "--max-cost-ca",
        type=float,
        help="Required hard request-time cost cap for API execution.",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-from-run", type=Path)
    parser.add_argument("--exclude-processed-run", type=Path)
    parser.add_argument("--shortest-first", action="store_true")
    parser.add_argument("--prior-ledger", action="append", type=Path, default=[])
    parser.add_argument("--continue-on-instance-failure", action="store_true")
    parser.add_argument("--max-retries-override", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.experiment_id):
        raise ValueError("Experiment ID must be a lowercase path-safe slug")
    positive_limits = (args.max_instances, args.stop_after_instances, args.max_cost_ca)
    if args.attempt < 1 or any(value is not None and value <= 0 for value in positive_limits):
        raise ValueError("Attempt, instance limits, and cost limits must be positive")
    if args.plan_only and (args.execute or args.resume):
        raise ValueError("--plan-only cannot be combined with --execute or --resume")
    if args.continue_from_run is None and args.prior_ledger:
        raise ValueError("--prior-ledger requires --continue-from-run")
    if args.exclude_processed_run is not None and args.continue_from_run is None:
        raise ValueError("--exclude-processed-run requires --continue-from-run")
    if args.continue_from_run is not None and not args.continue_on_instance_failure:
        raise ValueError("Continuation requires --continue-on-instance-failure")
    if args.max_retries_override is not None and args.max_retries_override < 0:
        raise ValueError("--max-retries-override must be non-negative")

    suite_path = _repo_path(args.suite)
    release_root = _repo_path(args.release_root)
    selection_path = _repo_path(args.selection)
    model_path = _repo_path(args.model_config)
    suite = load_suite_config(REPO_ROOT, suite_path)
    if "P3" not in suite["selection"]["protocols"]:
        raise ValueError("Suite does not include P3")
    model_runtime, model_profile, provider_profile = load_model_profile(
        REPO_ROOT, model_path
    )
    if args.execute and provider_profile["provider_class"] == "api":
        if args.max_cost_ca is None:
            raise ValueError("API P3 execution requires an explicit --max-cost-ca")
    if args.continue_from_run is not None and args.max_cost_ca is None:
        raise ValueError("Continuation requires the original --max-cost-ca")
    retry_count = (
        int(args.max_retries_override)
        if args.max_retries_override is not None
        else int(model_runtime["max_retries"])
    )
    if args.continue_on_instance_failure and retry_count:
        if (
            model_profile["model_id"] != "gemini_3_8_flash"
            or retry_count != 1
            or not model_runtime.get("p3_gate_retry_http_525_only")
            or not model_runtime.get("p3_gate_retry_http_503")
        ):
            raise ValueError("Miss continuation allows one selective 525/503 retry only for Gemini")
    if "P3" not in model_profile["capabilities"]["eligible_protocols"]:
        raise ValueError(f"Model {model_profile['model_id']} is not eligible for P3")

    loader = ReleaseP3Loader(
        REPO_ROOT,
        release_root,
        "en",
        include_gold=True,
        allowed_statuses=tuple(suite["release_policy"]["allowed_statuses"]),
    )
    if (
        suite["purpose"] == "formal"
        and not loader.manifest["capabilities"].get(
            "p3_frozen_formal_s_chain_scoring"
        )
    ):
        raise ValueError(
            "Formal P3 requires release-native frozen dynamic S-chain scoring; "
            "this release supports the gate only"
        )
    selection = _read_object(selection_path)
    validate_selection_manifest(
        repo_root=REPO_ROOT, release=loader.manifest, manifest=selection
    )
    if selection["suite_id"] != suite["suite_id"] or "P3" not in selection["protocols"]:
        raise ValueError("Selection does not match the requested P3 suite")
    migrated_gate = resolve_migrated_p3_gate(
        REPO_ROOT,
        model_id=str(model_profile["model_id"]),
        model_profile=model_path,
        release_id=str(selection["release_id"]),
        data_release_digest=str(loader.manifest["data_release_digest"]),
        selection_digest=str(selection["selection_digest"]),
        split=str(selection["split"]),
        language=str(selection["language"]),
    )
    if migrated_gate is not None:
        relative_gate = migrated_gate.gate_dir.relative_to(REPO_ROOT).as_posix()
        print(f"model_id={model_profile['model_id']}")
        print("gate_status=completed_migrated")
        print("action=skip")
        print(f"instances={migrated_gate.instance_count}")
        print(f"migration_policy_id={migrated_gate.migration_policy_id}")
        print(f"reuse_gate={relative_gate}")
        return 0
    if suite["purpose"] == "formal" and model_profile["capabilities"]["status"] != "verified":
        raise ValueError("Formal P3 requires verified model capabilities")
    sources = loader.select_instances(
        p3_ids=selection["p3_ids"], datasets=selection["datasets"]
    )
    if args.probe_p3_id:
        if args.max_instances is not None:
            raise ValueError("--probe-p3-id cannot be combined with --max-instances")
        sources = [source for source in sources if source.instance_id == args.probe_p3_id]
    if args.max_instances is not None:
        sources = sources[: args.max_instances]
    if not sources:
        raise ValueError("P3 selection produced no release instances")
    continuation = None
    prior_cost = Decimal("0")
    if args.continue_from_run is not None:
        continuation = _validate_continuation_source(
            args.continue_from_run,
            sources=sources,
            selection_digest=str(selection["selection_digest"]),
            release=loader.manifest,
            model_id=str(model_profile["model_id"]),
            model_profile=model_path.relative_to(REPO_ROOT).as_posix(),
            max_cost_ca=float(args.max_cost_ca),
        )
        prior_cost, prior_ledgers = _audit_prior_ledgers(
            args.prior_ledger,
            source_ledger=Path(continuation["source_run_dir"]) / "provider_ledger.jsonl",
        )
        continuation["prior_ledgers"] = prior_ledgers
        continuation["prior_accounted_cost_ca"] = float(prior_cost)
        sources = sources[continuation["source_instance_count"] :]
        if args.exclude_processed_run is not None:
            processed = _validate_processed_run(
                args.exclude_processed_run,
                sources=sources,
                selection_digest=str(selection["selection_digest"]),
                release=loader.manifest,
                model_id=str(model_profile["model_id"]),
                model_profile=model_path.relative_to(REPO_ROOT).as_posix(),
                model_profile_digest=sha256_file(model_path),
                prior_ledgers=prior_ledgers,
                source_run_id=continuation["source_run_id"],
            )
            continuation["excluded_processed_run"] = processed
            sources = [
                source for source in sources
                if source.instance_id != processed["instance_id"]
            ]
        if not sources:
            raise ValueError("Continuation has no remaining P3 instances")
    if args.shortest_first:
        sources = sorted(sources, key=_frame_order_key)
    remaining_cost = (
        _remaining_cost_ca(args.max_cost_ca, prior_cost)
        if args.max_cost_ca is not None else None
    )
    if args.execute and provider_profile["provider_class"] == "api":
        model_runtime["max_cost_ca"] = remaining_cost
        model_runtime["enforce_cost_limit"] = True
        model_runtime["max_retries"] = retry_count
    if args.plan_only:
        print(f"model_id={model_profile['model_id']}")
        print("gate_status=pending")
        print("action=schedule")
        print(f"instances={len(sources)}")
        if continuation is not None:
            print(f"source_instances={continuation['source_instance_count']}")
            print(f"source_failed_instance={continuation['source_failed_instance_id']}")
            print(f"prior_accounted_cost_ca={prior_cost}")
            print(f"remaining_cost_ca={remaining_cost}")
        if args.shortest_first:
            print(f"first_p3_ids={','.join(source.instance_id for source in sources[:10])}")
        return 0

    commit, dirty = _git_state()
    if suite["purpose"] == "formal" and dirty:
        raise ValueError("Formal P3 requires a clean Git worktree")
    release = loader.manifest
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
    prompts, prompt_inventory = _load_release_prompts(
        release_root, sources, require_final=suite["purpose"] == "formal"
    )

    run_id = (
        f"{args.experiment_id}__{model_profile['model_id']}__"
        f"p3__gate__a{args.attempt:02d}"
    )
    experiment_root = REPO_ROOT / "outputs/experiments" / args.experiment_id
    run_dir = (
        experiment_root
        / "runs"
        / str(model_profile["model_id"])
        / "P3"
        / "gate"
        / f"attempt-{args.attempt:02d}"
    )
    manifest_path = run_dir / "run_manifest.json"
    expected = {
        "schema_version": "uteval.p3_gate_run_manifest.v1",
        "run_id": run_id,
        "status": "prepared",
        "created_at": _now(),
        "identity": identity,
        "selection_digest": selection["selection_digest"],
        "release_p3_source_digest": loader.source_digest(),
        "model_profile": model_path.relative_to(REPO_ROOT).as_posix(),
        "model_profile_digest": sha256_file(model_path),
        "provider_config_digest": sha256_file(
            _repo_path(Path(str(model_profile["provider_config"])))
        ),
        "provider_class": provider_profile["provider_class"],
        "prompt_inventory": prompt_inventory,
        "instance_count": len(sources),
        "instance_order": (
            [source.instance_id for source in sources] if args.shortest_first else None
        ),
        "media_policy": "full_prefix",
        "stream_cache_used": False,
        "cost_limit_ca": args.max_cost_ca,
        "continuation": continuation,
        "failure_policy": "system_failure_miss" if args.continue_on_instance_failure else "stop",
        "effective_max_retries": retry_count,
        "s_chain_status": (
            "available"
            if release["capabilities"].get("p3_frozen_formal_s_chain_scoring")
            else "blocked_release_capability"
        ),
    }
    if args.probe_p3_id:
        expected["probe_p3_id"] = args.probe_p3_id
    if run_dir.exists():
        if not args.execute or not args.resume:
            raise FileExistsError(f"P3 run directory already exists: {run_dir}")
        existing = _read_object(manifest_path)
        immutable = set(expected) - {"status", "created_at", "cost_limit_ca"}
        mismatches = [key for key in immutable if existing.get(key) != expected.get(key)]
        if mismatches:
            raise ValueError(f"Existing P3 run identity mismatch: {mismatches}")
        manifest = existing
        if args.max_cost_ca is not None:
            previous_cap = manifest.get("cost_limit_ca")
            if previous_cap is not None and float(args.max_cost_ca) < float(previous_cap):
                raise ValueError("Cannot resume P3 with a lower hard cost cap")
            manifest["cost_limit_ca"] = float(args.max_cost_ca)
    else:
        run_dir.mkdir(parents=True)
        manifest = expected
        _write_json(manifest_path, manifest)

    register_experiment_run(
        repo_root=REPO_ROOT,
        experiment_root=experiment_root,
        experiment_id=args.experiment_id,
        purpose=str(suite["purpose"]),
        suite_manifest=suite_path.relative_to(REPO_ROOT).as_posix(),
        release_root=release_root.relative_to(REPO_ROOT).as_posix(),
        release_status=str(release["release_status"]),
        identity=identity,
        selection_source=selection_path,
        selection_digest=str(selection["selection_digest"]),
        entry={
            "run_id": run_id,
            "path": run_dir.relative_to(REPO_ROOT).as_posix(),
            "model_profile": model_path.relative_to(REPO_ROOT).as_posix(),
            "protocol": "P3",
            "reasoning_mode": "direct",
            "status": manifest["status"] if args.resume else "prepared",
        },
    )
    print(f"run_id={run_id}")
    print(f"instances={len(sources)}")
    print(f"run_dir={run_dir.relative_to(REPO_ROOT).as_posix()}")
    print(f"s_chain_status={manifest['s_chain_status']}")
    if not args.execute:
        return 0

    frame_store = ReleaseFrameStore(
        repo_root=REPO_ROOT,
        release_root=release_root,
        verified_manifest=loader.manifest,
    )
    adapter = create_adapter(
        {
            "model": model_runtime,
            "output_dir": run_dir.relative_to(REPO_ROOT).as_posix(),
            "cache": suite["runtime"]["cache"],
        },
        repo_root=REPO_ROOT,
    )
    manifest["status"] = "running"
    manifest["started_at"] = manifest.get("started_at", _now())
    _write_json(manifest_path, manifest)
    update_experiment_run_status(
        repo_root=REPO_ROOT, run_dir=run_dir, status="running"
    )
    completed = 0
    miss_reasons: Counter[str] = Counter()
    for source in sources:
        if (
            args.stop_after_instances is not None
            and completed >= args.stop_after_instances
        ):
            break
        part = run_dir / "instances" / source.instance_id
        result_path = part / "gate_results.jsonl"
        metric_path = part / "gate_metric.json"
        if args.resume and args.continue_on_instance_failure:
            _guard_incomplete_instance(part, result_path)
        resume_action = (
            _resume_action(
                result_path, metric_path,
                count_failure_as_miss=args.continue_on_instance_failure,
            )
            if args.resume else "run"
        )
        if resume_action in {"reuse", "rescore"}:
            if resume_action == "rescore":
                result = read_jsonl(result_path)[0]
                metric = score_p3_gate_result(
                    repo_root=REPO_ROOT, instance=source.data, result=result
                )
                _write_json(metric_path, metric)
            if args.continue_on_instance_failure:
                saved_result = read_jsonl(result_path)[0]
                if saved_result["status"] == "failed":
                    reason = _failure_reason(part)
                    if reason == "cost_limit":
                        raise RuntimeError("P3 cost limit reached; refusing to count it as a miss")
                    miss_reasons[reason] += 1
            completed += 1
            manifest["completed_instance_count"] = completed
            manifest["missed_instance_count"] = sum(miss_reasons.values())
            manifest["miss_reason_counts"] = dict(sorted(miss_reasons.items()))
            _write_json(manifest_path, manifest)
            continue
        part.mkdir(parents=True, exist_ok=True)
        prompt = prompts[_prompt_key(source.data)]
        results, _ = run_p3_gate(
            repo_root=REPO_ROOT,
            run_id=f"{run_id}::{source.instance_id}",
            instances=[source],
            prompt_template=prompt,
            adapter=adapter,
            inputs_path=part / "gate_inputs.jsonl",
            trace_path=part / "gate_trace.jsonl",
            results_path=result_path,
            failures_path=part / "gate_failures.jsonl",
            max_retries=retry_count,
            resume=args.resume and (part / "gate_inputs.jsonl").exists(),
            frame_store=frame_store,
        )
        metric = score_p3_gate_result(
            repo_root=REPO_ROOT, instance=source.data, result=results[0]
        )
        _write_json(metric_path, metric)
        if results[0]["status"] != "completed":
            if not args.continue_on_instance_failure:
                raise RuntimeError(
                    f"P3 Gate stopped at failed instance {source.instance_id}; "
                    f"inspect {part}. Resume only after fixing the cause."
                )
            reason = _failure_reason(part)
            if reason == "cost_limit":
                raise RuntimeError("P3 cost limit reached; refusing to count it as a miss")
            miss_reasons[reason] += 1
        completed += 1
        manifest["completed_instance_count"] = completed
        manifest["missed_instance_count"] = sum(miss_reasons.values())
        manifest["miss_reason_counts"] = dict(sorted(miss_reasons.items()))
        _write_json(manifest_path, manifest)
    if completed < len(sources):
        manifest.update(
            status="prepared",
            probe_finished_at=_now(),
            completed_instance_count=completed,
            execution_stop_reason="instance_limit",
        )
        _write_json(manifest_path, manifest)
        update_experiment_run_status(
            repo_root=REPO_ROOT, run_dir=run_dir, status="prepared"
        )
        print(f"probe_completed_instances={completed}")
        print(f"remaining_instances={len(sources) - completed}")
        return 0
    manifest.update(status="completed", finished_at=_now(), completed_instance_count=completed)
    _write_json(manifest_path, manifest)
    update_experiment_run_status(
        repo_root=REPO_ROOT, run_dir=run_dir, status="completed"
    )
    print(f"completed_instances={completed}")
    return 0


def _validate_continuation_source(
    value: Path,
    *,
    sources: list[Any],
    selection_digest: str,
    release: dict[str, Any],
    model_id: str,
    model_profile: str,
    max_cost_ca: float,
) -> dict[str, Any]:
    source_dir = (value if value.is_absolute() else REPO_ROOT / value).resolve()
    manifest_path = source_dir / "run_manifest.json"
    source_manifest = _read_object(manifest_path)
    identity = source_manifest.get("identity", {})
    required_identity = {
        "data_release_digest": release["data_release_digest"],
        "schema_digest": release["schema_digest"],
        "prompt_bundle_digest": release["prompt_bundle_digest"],
        "selection_digest": selection_digest,
        "scorer_digest": release["scorer_digest"],
    }
    mismatches = [
        key for key, expected in required_identity.items()
        if identity.get(key) != expected
    ]
    if (
        source_manifest.get("schema_version") != "uteval.p3_gate_run_manifest.v1"
        or source_manifest.get("status") != "failed"
        or source_manifest.get("selection_digest") != selection_digest
        or source_manifest.get("model_profile") != model_profile
        or source_manifest.get("instance_count") != len(sources)
        or Decimal(str(source_manifest.get("cost_limit_ca"))) != Decimal(str(max_cost_ca))
        or f"__{model_id}__p3__gate__" not in str(source_manifest.get("run_id"))
        or mismatches
    ):
        raise ValueError(f"Continuation source identity/status mismatch: {mismatches}")
    instances_dir = source_dir / "instances"
    source_ids = {part.name for part in instances_dir.iterdir() if part.is_dir()}
    count = len(source_ids)
    if count < 1 or count > len(sources):
        raise ValueError("Continuation source has an invalid instance count")
    expected_ids = [source.instance_id for source in sources[:count]]
    if source_ids != set(expected_ids):
        raise ValueError("Continuation source is not a contiguous selection prefix")
    for index, instance_id in enumerate(expected_ids):
        part = instances_dir / instance_id
        result_rows = read_jsonl(part / "gate_results.jsonl")
        metric = _read_object(part / "gate_metric.json")
        traces = read_jsonl(part / "gate_trace.jsonl")
        inputs = read_jsonl(part / "gate_inputs.jsonl")
        if len(result_rows) != 1 or not traces or len(traces) != len(inputs):
            raise ValueError(f"Continuation source has incomplete evidence: {part}")
        result = result_rows[0]
        if (
            result.get("p3_instance_id") != instance_id
            or metric.get("p3_instance_id") != instance_id
            or result.get("trace_count") != len(traces)
            or result.get("run_id") != metric.get("run_id")
        ):
            raise ValueError(f"Continuation source result identity mismatch: {part}")
        if index < count - 1:
            if result.get("status") != "completed" or metric.get("system_failure"):
                raise ValueError(f"Continuation source prefix is not completed: {part}")
        else:
            failures = read_jsonl(part / "gate_failures.jsonl")
            if (
                result.get("status") != "failed"
                or result.get("stop_reason") not in {"adapter_error", "invalid_response"}
                or metric.get("outcome") != "system_failure"
                or metric.get("system_failure") is not True
                or len(failures) != 1
                or failures[0] != traces[-1]
                or _failure_reason(part) == "cost_limit"
            ):
                raise ValueError(f"Continuation source failure evidence mismatch: {part}")
    return {
        "source_run_dir": str(source_dir),
        "source_manifest_digest": sha256_file(manifest_path),
        "source_run_id": source_manifest["run_id"],
        "source_instance_count": count,
        "source_failed_instance_id": expected_ids[-1],
        "source_failed_reason": _failure_reason(instances_dir / expected_ids[-1]),
        "source_model_profile_digest": source_manifest["model_profile_digest"],
    }


def _frame_order_key(source: Any) -> tuple[int, str]:
    stream = source.data["stream"]
    start = int(stream["start_frame"])
    end = int(stream["evaluator_end_frame"])
    stride = int(stream["frame_stride"])
    if stride < 1 or end < start:
        raise ValueError(f"Invalid P3 stream frame range: {source.instance_id}")
    return ((end - start) // stride + 1, source.instance_id)


def _validate_processed_run(
    value: Path,
    *,
    sources: list[Any],
    selection_digest: str,
    release: dict[str, Any],
    model_id: str,
    model_profile: str,
    model_profile_digest: str,
    prior_ledgers: list[dict[str, Any]],
    source_run_id: str,
) -> dict[str, Any]:
    run_dir = (value if value.is_absolute() else REPO_ROOT / value).resolve()
    manifest_path = run_dir / "run_manifest.json"
    manifest = _read_object(manifest_path)
    identity = manifest.get("identity", {})
    expected_identity = {
        "data_release_digest": release["data_release_digest"],
        "schema_digest": release["schema_digest"],
        "prompt_bundle_digest": release["prompt_bundle_digest"],
        "selection_digest": selection_digest,
        "scorer_digest": release["scorer_digest"],
    }
    if (
        manifest.get("schema_version") != "uteval.p3_gate_run_manifest.v1"
        or manifest.get("status") not in {"prepared", "completed"}
        or manifest.get("completed_instance_count") != 1
        or manifest.get("instance_count") != len(sources)
        or manifest.get("selection_digest") != selection_digest
        or manifest.get("model_profile") != model_profile
        or manifest.get("model_profile_digest") != model_profile_digest
        or manifest.get("continuation", {}).get("source_run_id") != source_run_id
        or f"__{model_id}__p3__gate__" not in str(manifest.get("run_id"))
        or any(identity.get(key) != value for key, value in expected_identity.items())
    ):
        raise ValueError("Processed P3 run identity/status mismatch")
    ledger_path = (run_dir / "provider_ledger.jsonl").resolve()
    audited = {row["path"]: row for row in prior_ledgers}
    if (
        str(ledger_path) not in audited
        or audited[str(ledger_path)]["sha256"] != sha256_file(ledger_path)
    ):
        raise ValueError("Processed P3 run ledger is missing from prior cost audit")
    instances_dir = run_dir / "instances"
    parts = [part for part in instances_dir.iterdir() if part.is_dir()]
    if len(parts) != 1 or parts[0].name not in {source.instance_id for source in sources}:
        raise ValueError("Processed P3 run must contain exactly one remaining instance")
    part = parts[0]
    results = read_jsonl(part / "gate_results.jsonl")
    traces = read_jsonl(part / "gate_trace.jsonl")
    inputs = read_jsonl(part / "gate_inputs.jsonl")
    metric = _read_object(part / "gate_metric.json")
    if (
        len(results) != 1 or not traces or len(traces) != len(inputs)
        or results[0].get("p3_instance_id") != part.name
        or results[0].get("run_id") != metric.get("run_id")
        or metric.get("p3_instance_id") != part.name
        or results[0].get("trace_count") != len(traces)
    ):
        raise ValueError("Processed P3 run has incomplete instance evidence")
    result = results[0]
    if result.get("status") == "completed":
        if metric.get("system_failure") is True:
            raise ValueError("Completed P3 instance has a system failure metric")
        reason = None
    elif result.get("status") == "failed":
        failures = read_jsonl(part / "gate_failures.jsonl")
        if (
            result.get("stop_reason") not in {"adapter_error", "invalid_response"}
            or metric.get("system_failure") is not True
            or metric.get("outcome") != "system_failure"
            or len(failures) != 1 or failures[0] != traces[-1]
        ):
            raise ValueError("Processed P3 failure is not an auditable miss")
        reason = _failure_reason(part)
        if reason == "cost_limit":
            raise ValueError("Cost limit cannot be excluded as a miss")
    else:
        raise ValueError("Processed P3 instance is not terminal")
    return {
        "run_dir": str(run_dir),
        "manifest_sha256": sha256_file(manifest_path),
        "instance_id": part.name,
        "status": result["status"],
        "miss_reason": reason,
        "ledger_sha256": sha256_file(ledger_path),
    }


def _audit_prior_ledgers(
    paths: list[Path], *, source_ledger: Path
) -> tuple[Decimal, list[dict[str, Any]]]:
    if not paths:
        raise ValueError("Continuation requires all prior cost ledgers")
    resolved = [
        (path if path.is_absolute() else REPO_ROOT / path).resolve()
        for path in paths
    ]
    if len(resolved) != len(set(resolved)) or source_ledger.resolve() not in resolved:
        raise ValueError("Prior ledgers must be distinct and include the source run ledger")
    total = Decimal("0")
    audit: list[dict[str, Any]] = []
    for path in resolved:
        rows = read_jsonl(path)
        if not rows:
            raise ValueError(f"Prior ledger is empty: {path}")
        subtotal = Decimal("0")
        for row in rows:
            if row.get("schema_version") != "chatanywhere_api_ledger.v1":
                raise ValueError(f"Prior ledger has an unknown schema: {path}")
            cost = Decimal(str(row["accounted_cost_ca"]))
            if not cost.is_finite() or cost < 0:
                raise ValueError(f"Prior ledger contains an invalid cost: {path}")
            subtotal += cost
        total += subtotal
        audit.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "entry_count": len(rows),
            "accounted_cost_ca": str(subtotal),
        })
    return total, audit


def _remaining_cost_ca(cap: float, prior_cost: Decimal) -> float:
    remaining = Decimal(str(cap)) - prior_cost
    if remaining <= 0:
        raise ValueError("P3 cost cap is exhausted by prior ledgers")
    value = float(remaining.quantize(Decimal("0.000001"), rounding=ROUND_DOWN))
    if value <= 0:
        raise ValueError("P3 remaining cost is below the accounting precision")
    return value


def _failure_reason(part: Path) -> str:
    traces = read_jsonl(part / "gate_trace.jsonl")
    if not traces:
        raise ValueError(f"Failed P3 instance has no trace: {part}")
    last = traces[-1]
    error = last.get("error")
    if isinstance(error, dict) and error.get("code"):
        return str(error["code"])
    if last.get("parse_status") != "ok":
        return "invalid_response"
    raise ValueError(f"Failed P3 instance has no auditable reason: {part}")


def _guard_incomplete_instance(part: Path, result_path: Path) -> None:
    if part.is_dir() and not result_path.is_file() and any(part.glob("gate_*")):
        raise RuntimeError(
            f"Incomplete P3 instance may contain a billed request: {part}. "
            "Audit and mark it as a miss before resuming; no automatic resend."
        )


def _resume_action(
    result_path: Path, metric_path: Path, *, count_failure_as_miss: bool = False
) -> str:
    if not result_path.is_file():
        return "run"
    results = read_jsonl(result_path)
    if len(results) != 1:
        raise ValueError(f"Expected one P3 Gate result: {result_path}")
    result = results[0]
    if result.get("status") == "completed":
        return "reuse" if metric_path.is_file() else "rescore"
    if count_failure_as_miss and result.get("status") == "failed":
        if result.get("stop_reason") in {"adapter_error", "invalid_response"}:
            return "reuse" if metric_path.is_file() else "rescore"
    if result.get("status") == "failed" and result.get("stop_reason") == "adapter_error":
        return "retry"
    raise ValueError(
        f"P3 Gate result cannot be resumed automatically: {result_path}"
    )


def _load_release_prompts(
    release_root: Path,
    sources: list[Any],
    *,
    require_final: bool,
) -> tuple[dict[str, P3GatePromptTemplate], list[dict[str, str]]]:
    root = release_root / "evaluation/prompts/canonical"
    registry = load_yaml_object(root / "registry.yaml")
    entries = {
        str(row["config_path"]): row
        for row in registry["entries"]
        if row.get("family") == "p3_gate" and row.get("language") == "en"
    }
    prompts: dict[str, P3GatePromptTemplate] = {}
    inventory: list[dict[str, str]] = []
    for key in sorted({_prompt_key(source.data) for source in sources}):
        relative = Path("p3_gate") / key / "en.yaml"
        configured = f"configs/prompts/{relative.as_posix()}"
        entry = entries.get(configured)
        if entry is None:
            raise ValueError(f"Release prompt registry has no P3 profile: {configured}")
        if require_final and entry.get("status") != "final":
            raise ValueError(f"Formal P3 prompt is not final: {configured}")
        config_path = root / relative
        config = load_yaml_object(config_path)
        template_relative = Path(str(config["template_path"])).relative_to(
            "configs/prompts"
        )
        prompt = P3GatePromptTemplate.load(
            str(config["template_id"]),
            root / template_relative,
            "en",
            str(config["answer_format"]),
        )
        prompts[key] = prompt
        inventory.append(
            {
                "profile": key,
                "template_id": prompt.template_id,
                "template_digest": prompt.digest,
                "config_digest": sha256_file(config_path),
            }
        )
    return prompts, inventory


def _prompt_key(instance: dict[str, Any]) -> str:
    dataset = str(instance["dataset_id"])
    event = str(instance["event_type"])
    if dataset == "maternal_fetal_iugc2024":
        return "iugc"
    if dataset == "brachial_plexus_us":
        return "brachial"
    if dataset == "thyroid_cine_clip":
        return "thyroid"
    if dataset == "busv_breastvid":
        return "busv_multi" if event.startswith("multi_instance") else "busv_single"
    raise ValueError(f"No canonical P3 prompt profile for {dataset}/{event}")


def _git_state() -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, check=True,
        capture_output=True, text=True,
    ).stdout
    return commit, bool(status.strip())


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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        try:
            failed_args = parse_args()
            failed_model = _repo_path(failed_args.model_config)
            _, failed_profile, _ = load_model_profile(REPO_ROOT, failed_model)
            failed_dir = (
                REPO_ROOT
                / "outputs/experiments"
                / failed_args.experiment_id
                / "runs"
                / str(failed_profile["model_id"])
                / "P3"
                / "gate"
                / f"attempt-{failed_args.attempt:02d}"
            )
            failed_manifest = failed_dir / "run_manifest.json"
            if (
                failed_manifest.is_file()
                and _read_object(failed_manifest).get("status") == "running"
            ):
                update_experiment_run_status(
                    repo_root=REPO_ROOT, run_dir=failed_dir, status="failed"
                )
        except Exception:
            pass
        raise
