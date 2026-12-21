#!/usr/bin/env python3
"""Recover public Direct anchors and prepare corrected P1/P2 conditioned runs."""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.closed.reuse import request_condition  # noqa: E402
from usvqa.eval.config import load_jsonl, load_run_config, write_run_config  # noqa: E402
from usvqa.eval.experiment import update_experiment_run_status  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.runtime.hashing import canonical_digest, sha256_file  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


DEFAULT_EXPERIMENT_ID = "formal-p12-test-public-en-20261101-01"
DEFAULT_SELECTION = Path(
    "data/selections/test_public_holdout_v1/public.release.selection.json"
)
LEGACY_PARTITION_SELECTION = Path(
    "data/selections/test_public_holdout_v1/public.selection.json"
)
DEFAULT_RELEASE_ROOT = Path("data/releases/uteval_v1.5_test_public")
DEFAULT_SUITE = Path("configs/eval/suites/formal.yaml")
EXPECTED_PARTITION_DIGEST = (
    "b45da316b7ceef0e2e8dab73df29482e8885120f48ce27eb9b46a017451b9db3"
)

MODEL_CONFIGS = {
    model_id: Path(f"configs/eval/models/open_source/{model_id}.yaml")
    for model_id in (
        "qwen3_vl_8b_instruct",
        "qwen3_vl_30b_a3b_instruct",
        "qwen2_5_vl_7b",
        "glm_4_6v_flash",
        "minicpm_v_4_5",
        "llava_onevision_1_5_8b_instruct",
        "lingshu_32b",
    )
}
PROTOCOLS = ("P1", "P2")
MODES = ("direct", "model_conditioned", "gold_conditioned")
SOURCE_EXPERIMENTS = (
    "formal-p12-four-models-en-test-20261031-01",
    "pilot-p12-stratified-chain-heavy-models-en-test-20261031-01",
    "pilot-p12-open-model-conditioned-en-test-20261101-01",
    "pilot-p12-open-model-probes-en-test-20261031-01",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in (
        "prepare-direct",
        "prepare-gold",
        "prepare-conditioned",
        "finalize",
        "status",
    ):
        child = subparsers.add_parser(command)
        child.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
        child.add_argument(
            "--artifact-root",
            type=Path,
            default=REPO_ROOT,
            help="Repository-like root containing reusable experiment artifacts.",
        )
        child.add_argument("--model", action="append", choices=tuple(MODEL_CONFIGS))
        if command == "prepare-direct":
            child.add_argument("--recompute", action="store_true")
        if command == "prepare-conditioned":
            child.add_argument(
                "--direct-experiment-id",
                help="Experiment containing completed, audited Direct anchors; defaults to the target experiment.",
            )
        if command == "finalize":
            child.add_argument("--score", action="store_true")
            child.add_argument(
                "--reasoning-mode",
                action="append",
                choices=("direct", "gold_conditioned"),
                help="Reusable mode to finalize; defaults to direct only.",
            )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models = tuple(args.model or MODEL_CONFIGS)
    experiment_root = REPO_ROOT / "outputs/experiments" / args.experiment_id
    if args.command == "prepare-direct":
        _validate_public_selection(REPO_ROOT / DEFAULT_SELECTION)
        _prepare_target_runs(args.experiment_id, models, modes=("direct",))
        for model_id in models:
            for protocol in PROTOCOLS:
                run_dir = _target_run_dir(
                    experiment_root, model_id, protocol, "direct"
                )
                if args.recompute:
                    _clear_seed(run_dir)
                _seed_run(
                    run_dir=run_dir,
                    artifact_root=args.artifact_root.resolve(),
                    model_id=model_id,
                    protocol=protocol,
                    mode="direct",
                )
        _write_experiment_reuse_summary(experiment_root)
        return 0
    if args.command == "prepare-gold":
        _validate_public_selection(REPO_ROOT / DEFAULT_SELECTION)
        _prepare_target_runs(args.experiment_id, models, modes=("gold_conditioned",))
        for model_id in models:
            for protocol in PROTOCOLS:
                _seed_run(
                    run_dir=_target_run_dir(
                        experiment_root,
                        model_id,
                        protocol,
                        "gold_conditioned",
                    ),
                    artifact_root=args.artifact_root.resolve(),
                    model_id=model_id,
                    protocol=protocol,
                    mode="gold_conditioned",
                )
        _write_experiment_reuse_summary(experiment_root)
        return 0
    if args.command == "prepare-conditioned":
        _validate_public_selection(REPO_ROOT / DEFAULT_SELECTION)
        _prepare_conditioned_runs(
            experiment_id=args.experiment_id,
            direct_experiment_id=args.direct_experiment_id or args.experiment_id,
            models=models,
        )
        return 0
    if args.command == "finalize":
        modes = tuple(args.reasoning_mode or ("direct",))
        failures = 0
        for model_id in models:
            for protocol in PROTOCOLS:
                for mode in modes:
                    run_dir = _target_run_dir(
                        experiment_root, model_id, protocol, mode
                    )
                    try:
                        complete = _finalize_run(run_dir)
                        if complete and args.score:
                            _score_and_audit(run_dir)
                    except Exception as exc:
                        failures += 1
                        print(f"ERROR run={run_dir} error={exc}", file=sys.stderr)
            _write_experiment_reuse_summary(experiment_root)
        return 1 if failures else 0
    _print_status(experiment_root, models)
    return 0


def _validate_public_selection(path: Path) -> None:
    value = _read_object(path)
    legacy = _read_object(REPO_ROOT / LEGACY_PARTITION_SELECTION)
    legacy_policy = legacy.get("sampling_policy", {})
    if legacy_policy.get("partition_role") != "public":
        raise ValueError("Legacy selection is not the frozen public partition")
    if legacy_policy.get("partition_digest") != EXPECTED_PARTITION_DIGEST:
        raise ValueError("Public partition digest differs from the frozen digest")
    if value.get("split") != "test" or value.get("language") != "en":
        raise ValueError("Public selection must be English test")
    if value.get("release_id") != "uteval_v1.5_test_public":
        raise ValueError("Public selection is not bound to the public release")
    for key in ("qa_ids", "p3_ids", "sample_ids"):
        if value.get(key) != legacy.get(key):
            raise ValueError(f"Public selection changed frozen membership: {key}")


def _prepare_target_runs(
    experiment_id: str,
    models: Iterable[str],
    *,
    modes: Iterable[str],
) -> None:
    script = REPO_ROOT / "scripts/eval/prepare_release_run.py"
    for model_id in models:
        for protocol in PROTOCOLS:
            for mode in modes:
                run_dir = _target_run_dir(
                    REPO_ROOT / "outputs/experiments" / experiment_id,
                    model_id,
                    protocol,
                    mode,
                )
                if run_dir.exists():
                    continue
                subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--suite",
                        str(DEFAULT_SUITE),
                        "--release-root",
                        str(DEFAULT_RELEASE_ROOT),
                        "--selection",
                        str(DEFAULT_SELECTION),
                        "--model-config",
                        str(MODEL_CONFIGS[model_id]),
                        "--protocol",
                        protocol,
                        "--reasoning-mode",
                        mode,
                        "--experiment-id",
                        experiment_id,
                    ],
                    cwd=REPO_ROOT,
                    check=True,
                )


def _prepare_conditioned_runs(
    *,
    experiment_id: str,
    direct_experiment_id: str,
    models: Iterable[str],
) -> None:
    script = REPO_ROOT / "scripts/eval/prepare_release_run.py"
    target_root = REPO_ROOT / "outputs/experiments" / experiment_id
    direct_root = REPO_ROOT / "outputs/experiments" / direct_experiment_id
    for model_id in models:
        for protocol in PROTOCOLS:
            run_dir = _target_run_dir(
                target_root, model_id, protocol, "model_conditioned"
            )
            if run_dir.exists():
                raise FileExistsError(
                    f"Refusing to reuse an existing Model-conditioned run: {run_dir}"
                )
            anchor_dir = _target_run_dir(
                direct_root, model_id, protocol, "direct"
            )
            _validate_direct_anchor(anchor_dir)
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--suite",
                    str(DEFAULT_SUITE),
                    "--release-root",
                    str(DEFAULT_RELEASE_ROOT),
                    "--selection",
                    str(DEFAULT_SELECTION),
                    "--model-config",
                    str(MODEL_CONFIGS[model_id]),
                    "--protocol",
                    protocol,
                    "--reasoning-mode",
                    "model_conditioned",
                    "--experiment-id",
                    experiment_id,
                    "--direct-anchor-run-dir",
                    str(anchor_dir),
                ],
                cwd=REPO_ROOT,
                check=True,
            )


def _validate_direct_anchor(run_dir: Path) -> None:
    required = (
        run_dir / "run_config.yaml",
        run_dir / "run_manifest.json",
        run_dir / "compiled_inputs.jsonl",
        run_dir / "predictions.jsonl",
        run_dir / "metrics.json",
        run_dir / "audit_report.json",
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Direct anchor is incomplete ({', '.join(missing)}): {run_dir}"
        )
    manifest = _read_object(run_dir / "run_manifest.json")
    audit = _read_object(run_dir / "audit_report.json")
    if manifest.get("status") != "completed" or audit.get("status") != "passed":
        raise ValueError(f"Direct anchor is not completed and audited: {run_dir}")


def _seed_run(
    *,
    run_dir: Path,
    artifact_root: Path,
    model_id: str,
    protocol: str,
    mode: str,
) -> None:
    reuse_manifest_path = run_dir / "reuse_manifest.json"
    if reuse_manifest_path.exists():
        return
    target_config = load_run_config(REPO_ROOT, run_dir)
    base_path = run_dir / "compiled_inputs.base.jsonl"
    target_items = load_jsonl(
        base_path if base_path.exists() else run_dir / "compiled_inputs.jsonl"
    )
    source_dirs = _candidate_source_dirs(
        artifact_root, model_id, protocol, mode
    )
    source_data = [_load_source(path) for path in source_dirs]
    groups = _chain_groups(target_items)
    reused_items: dict[str, dict[str, Any]] = {}
    reused_predictions: dict[str, dict[str, Any]] = {}
    source_by_qa: dict[str, str] = {}
    missing_chains: list[str] = []
    incompatibilities: Counter[str] = Counter()
    for chain_id, chain_items in groups:
        selected = None
        for source in source_data:
            reason = _chain_reuse_reason(
                target_config=target_config,
                target_items=chain_items,
                source=source,
                mode=mode,
            )
            if reason == "compatible":
                selected = source
                break
            incompatibilities[reason] += 1
        if selected is None:
            missing_chains.append(chain_id)
            continue
        for target_item in chain_items:
            qa_id = str(target_item["qa_id"])
            reused_items[qa_id] = copy.deepcopy(selected["items"][qa_id])
            reused_predictions[qa_id] = _rewrite_prediction(
                selected["predictions"][qa_id], target_config["run_id"]
            )
            source_by_qa[qa_id] = selected["relative_path"]

    ordered_reused_items = [
        reused_items[str(item["qa_id"])]
        for item in target_items
        if str(item["qa_id"]) in reused_items
    ]
    ordered_reused_predictions = [
        reused_predictions[str(item["qa_id"])]
        for item in target_items
        if str(item["qa_id"]) in reused_predictions
    ]
    write_jsonl(run_dir / "reused_compiled_inputs.jsonl", ordered_reused_items)
    write_jsonl(run_dir / "reused_predictions.jsonl", ordered_reused_predictions)
    missing_chain_set = set(missing_chains)
    missing_items = [
        item
        for item in target_items
        if str(item["routing"]["chain_id"]) in missing_chain_set
    ]
    source_counts = Counter(source_by_qa.values())
    manifest = {
        "schema_version": "uteval.p12_public_reuse.v1",
        "created_at": _now(),
        "target_run_id": target_config["run_id"],
        "selection_digest": target_config["selection"]["selection_digest"],
        "partition_digest": EXPECTED_PARTITION_DIGEST,
        "model_id": model_id,
        "protocol": protocol,
        "reasoning_mode": mode,
        "target_item_count": len(target_items),
        "reused_item_count": len(ordered_reused_items),
        "missing_item_count": len(missing_items),
        "target_chain_count": len(groups),
        "reused_chain_count": len(groups) - len(missing_chains),
        "missing_chain_count": len(missing_chains),
        "source_item_counts": dict(sorted(source_counts.items())),
        "source_run_digests": {
            source["relative_path"]: source["digest"] for source in source_data
        },
        "incompatibility_observations": dict(sorted(incompatibilities.items())),
        "missing_chain_ids": missing_chains,
        "status": "complete" if not missing_items else "awaiting_supplement",
    }
    _write_object(reuse_manifest_path, manifest)
    if missing_items:
        _write_supplement(run_dir, target_config, missing_items, mode)
        print(
            f"prepared run={target_config['run_id']} reused={len(ordered_reused_items)} "
            f"missing={len(missing_items)}"
        )
    else:
        _materialize_complete_run(
            run_dir=run_dir,
            target_config=target_config,
            target_items=target_items,
            item_by_qa=reused_items,
            prediction_by_qa=reused_predictions,
        )
        print(f"reused_complete run={target_config['run_id']} items={len(target_items)}")


def _candidate_source_dirs(
    artifact_root: Path, model_id: str, protocol: str, mode: str
) -> list[Path]:
    output: list[Path] = []
    for experiment_id in SOURCE_EXPERIMENTS:
        parent = (
            artifact_root
            / "outputs/experiments"
            / experiment_id
            / "runs"
            / model_id
            / protocol
            / mode
        )
        candidates = sorted(
            parent.glob("attempt-*"), key=_attempt_number, reverse=True
        )
        for run_dir in candidates:
            manifest_path = run_dir / "run_manifest.json"
            required = (
                run_dir / "run_config.yaml",
                run_dir / "compiled_inputs.jsonl",
                run_dir / "predictions.jsonl",
            )
            if not manifest_path.is_file() or not all(path.is_file() for path in required):
                continue
            if _read_object(manifest_path).get("status") != "completed":
                continue
            output.append(run_dir)
    return output


def _load_source(run_dir: Path) -> dict[str, Any]:
    config = _read_yaml(run_dir / "run_config.yaml")
    items = load_jsonl(run_dir / "compiled_inputs.jsonl")
    predictions = load_jsonl(run_dir / "predictions.jsonl")
    item_by_qa = {str(row["qa_id"]): row for row in items}
    prediction_by_qa = {str(row["qa_id"]): row for row in predictions}
    if len(item_by_qa) != len(items) or len(prediction_by_qa) != len(predictions):
        raise ValueError(f"Duplicate QA IDs in source run: {run_dir}")
    relative = run_dir.relative_to(run_dir.parents[7]).as_posix()
    return {
        "path": run_dir,
        "relative_path": relative,
        "config": config,
        "items": item_by_qa,
        "predictions": prediction_by_qa,
        "digest": canonical_digest(
            {
                "run_config": sha256_file(run_dir / "run_config.yaml"),
                "compiled_inputs": sha256_file(run_dir / "compiled_inputs.jsonl"),
                "predictions": sha256_file(run_dir / "predictions.jsonl"),
            }
        ),
    }


def _chain_reuse_reason(
    *,
    target_config: dict[str, Any],
    target_items: list[dict[str, Any]],
    source: dict[str, Any],
    mode: str,
) -> str:
    source_config = source["config"]
    if str(source_config["selection"]["protocols"][0]) != str(
        target_config["selection"]["protocols"][0]
    ):
        return "protocol_mismatch"
    if str(source_config["prompt"]["reasoning_mode"]) != mode:
        return "mode_mismatch"
    target_model = target_config["model"]
    source_model = source_config["model"]
    model_keys = (
        "provider",
        "name",
        "requested_version",
        "input_transport",
        "temperature",
        "max_output_tokens",
    )
    if any(source_model.get(key) != target_model.get(key) for key in model_keys):
        return "model_request_mismatch"
    for target_item in target_items:
        qa_id = str(target_item["qa_id"])
        source_item = source["items"].get(qa_id)
        prediction = source["predictions"].get(qa_id)
        if source_item is None or prediction is None:
            return "source_missing_chain_item"
        if _base_item_digest(source_item) != _base_item_digest(target_item):
            return "base_input_mismatch"
        if _portable_request_condition(source_config, source_item) != (
            _portable_request_condition(target_config, source_item)
        ):
            return "request_condition_mismatch"
        if mode == "direct" and source_item["audit"]["input_digest"] != target_item[
            "audit"
        ]["input_digest"]:
            return "direct_input_digest_mismatch"
        if str(prediction.get("item_id")) != str(source_item["item_id"]):
            return "prediction_item_mismatch"
        if str(prediction.get("input_digest")) != str(
            source_item["audit"]["input_digest"]
        ):
            return "prediction_input_mismatch"
    return "compatible"


def _base_item_digest(item: dict[str, Any]) -> str:
    value = copy.deepcopy(item)
    value["model_input"]["conditioned_context"] = None
    value["model_input"]["media"] = [
        media
        for media in value["model_input"]["media"]
        if media.get("role") != "prior_stage_evidence"
    ]
    for sequence_index, media in enumerate(value["model_input"]["media"]):
        media["sequence_index"] = sequence_index
        # Release partitioning may relocate an identical hard-linked asset. The
        # path is evaluator plumbing; the content digest is the model-visible identity.
        media["path"] = f"sha256:{media['content_digest']}"
    value["audit"].pop("input_digest", None)
    value["audit"].pop("conditioned_context_digest", None)
    return canonical_digest(value)


def _portable_request_condition(
    run_config: dict[str, Any], item: dict[str, Any]
) -> str:
    value = request_condition(run_config, item)
    # The public partition has a distinct source bundle digest even when the
    # selected QA, prompt, media bytes, and compiled input digest are identical.
    value.pop("qa_source_digest", None)
    return canonical_digest(value)


def _clear_seed(run_dir: Path) -> None:
    supplement = run_dir / "supplement"
    if supplement.exists():
        shutil.rmtree(supplement)
    for name in (
        "reuse_manifest.json",
        "reused_compiled_inputs.jsonl",
        "reused_predictions.jsonl",
        "predictions.jsonl",
        "failures.jsonl",
        "metrics.json",
        "per_item_results.jsonl",
        "score_report.md",
        "conditioned_context_audit.jsonl",
        "p4_gate_exclusions.jsonl",
    ):
        path = run_dir / name
        if path.exists():
            path.unlink()
    base_path = run_dir / "compiled_inputs.base.jsonl"
    if base_path.is_file():
        shutil.copyfile(base_path, run_dir / "compiled_inputs.jsonl")


def _write_supplement(
    run_dir: Path,
    target_config: dict[str, Any],
    missing_items: list[dict[str, Any]],
    mode: str,
) -> None:
    supplement = run_dir / "supplement"
    supplement.mkdir(parents=True, exist_ok=False)
    config = copy.deepcopy(target_config)
    config["run_id"] = str(target_config["run_id"]) + "__supplement"
    config["output_dir"] = supplement.relative_to(REPO_ROOT).as_posix()
    if isinstance(config.get("cache"), dict):
        config["cache"]["namespace"] = config["run_id"]
    write_run_config(supplement / "run_config.yaml", config)
    write_jsonl(supplement / "compiled_inputs.jsonl", missing_items)
    if mode != "direct":
        write_jsonl(supplement / "compiled_inputs.base.jsonl", missing_items)
    _write_object(
        supplement / "run_manifest.json",
        {
            "schema_version": "uteval.run_manifest.v1",
            "run_id": config["run_id"],
            "status": "prepared",
            "created_at": _now(),
            "identity": config["benchmark"]["identity"],
            "protocol": config["selection"]["protocols"][0],
            "reasoning_mode": mode,
            "model_profile": config["model"]["profile_path"],
            "item_count": len(missing_items),
            "supplement_for": target_config["run_id"],
        },
    )


def _finalize_run(run_dir: Path) -> bool:
    manifest_path = run_dir / "reuse_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Reuse manifest is missing: {run_dir}")
    manifest = _read_object(manifest_path)
    target_config = load_run_config(REPO_ROOT, run_dir)
    base_path = run_dir / "compiled_inputs.base.jsonl"
    target_items = load_jsonl(
        base_path if base_path.exists() else run_dir / "compiled_inputs.jsonl"
    )
    reused_items = {
        str(row["qa_id"]): row
        for row in load_jsonl(run_dir / "reused_compiled_inputs.jsonl")
    }
    reused_predictions = {
        str(row["qa_id"]): row
        for row in load_jsonl(run_dir / "reused_predictions.jsonl")
    }
    if int(manifest["missing_item_count"]) == 0:
        if not (run_dir / "predictions.jsonl").is_file():
            _materialize_complete_run(
                run_dir=run_dir,
                target_config=target_config,
                target_items=target_items,
                item_by_qa=reused_items,
                prediction_by_qa=reused_predictions,
            )
        return True
    supplement = run_dir / "supplement"
    predictions_path = supplement / "predictions.jsonl"
    if not predictions_path.is_file():
        print(f"pending run={target_config['run_id']} supplement_not_complete")
        return False
    supplement_items = {
        str(row["qa_id"]): row
        for row in load_jsonl(supplement / "compiled_inputs.jsonl")
    }
    supplement_predictions = {
        str(row["qa_id"]): _rewrite_prediction(row, target_config["run_id"])
        for row in load_jsonl(predictions_path)
    }
    if len(supplement_predictions) != int(manifest["missing_item_count"]):
        print(
            f"pending run={target_config['run_id']} "
            f"supplement_predictions={len(supplement_predictions)} "
            f"expected={manifest['missing_item_count']}"
        )
        return False
    all_items = {**reused_items, **supplement_items}
    all_predictions = {**reused_predictions, **supplement_predictions}
    _materialize_complete_run(
        run_dir=run_dir,
        target_config=target_config,
        target_items=target_items,
        item_by_qa=all_items,
        prediction_by_qa=all_predictions,
    )
    manifest["status"] = "complete"
    manifest["completed_at"] = _now()
    manifest["supplement_run_id"] = load_run_config(REPO_ROOT, supplement)["run_id"]
    manifest["supplement_prediction_digest"] = sha256_file(predictions_path)
    _write_object(manifest_path, manifest)
    print(
        f"finalized run={target_config['run_id']} reused={manifest['reused_item_count']} "
        f"supplemented={manifest['missing_item_count']}"
    )
    return True


def _materialize_complete_run(
    *,
    run_dir: Path,
    target_config: dict[str, Any],
    target_items: list[dict[str, Any]],
    item_by_qa: dict[str, dict[str, Any]],
    prediction_by_qa: dict[str, dict[str, Any]],
) -> None:
    expected_ids = [str(row["qa_id"]) for row in target_items]
    if set(expected_ids) != set(item_by_qa) or set(expected_ids) != set(
        prediction_by_qa
    ):
        raise ValueError("Merged public run does not exactly cover the target QA IDs")
    items = [item_by_qa[qa_id] for qa_id in expected_ids]
    predictions = [
        _rewrite_prediction(prediction_by_qa[qa_id], target_config["run_id"])
        for qa_id in expected_ids
    ]
    for item, prediction in zip(items, predictions):
        if str(item["qa_id"]) != str(prediction["qa_id"]):
            raise ValueError("Merged prediction order differs from compiled inputs")
        if str(item["audit"]["input_digest"]) != str(prediction["input_digest"]):
            raise ValueError("Merged prediction input digest differs from compiled input")
        validate_contract(REPO_ROOT, "eval_item", item)
        validate_contract(REPO_ROOT, "prediction", prediction)
    write_jsonl(run_dir / "compiled_inputs.jsonl", items)
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    write_jsonl(
        run_dir / "failures.jsonl",
        [
            row
            for row in predictions
            if row["status"] != "completed" or row["parse_status"] != "ok"
        ],
    )


def _score_and_audit(run_dir: Path) -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/eval/score_run.py"), "--run-dir", str(run_dir)],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/eval/audit_run.py"), "--run-dir", str(run_dir)],
        cwd=REPO_ROOT,
        check=True,
    )


def _write_experiment_reuse_summary(experiment_root: Path) -> None:
    manifests = [
        _read_object(path) for path in sorted(experiment_root.glob("runs/*/P[12]/*/attempt-01/reuse_manifest.json"))
    ]
    if not manifests:
        return
    summary = {
        "schema_version": "uteval.p12_public_reuse_summary.v1",
        "updated_at": _now(),
        "experiment_id": experiment_root.name,
        "partition_digest": EXPECTED_PARTITION_DIGEST,
        "run_count": len(manifests),
        "target_items": sum(int(row["target_item_count"]) for row in manifests),
        "reused_items": sum(int(row["reused_item_count"]) for row in manifests),
        "missing_items": sum(int(row["missing_item_count"]) for row in manifests),
        "statuses": dict(Counter(str(row["status"]) for row in manifests)),
        "runs": manifests,
    }
    _write_object(experiment_root / "reuse_summary.json", summary)


def _print_status(experiment_root: Path, models: Iterable[str]) -> None:
    for model_id in models:
        for protocol in PROTOCOLS:
            for mode in MODES:
                run_dir = _target_run_dir(experiment_root, model_id, protocol, mode)
                manifest_path = run_dir / "reuse_manifest.json"
                if not manifest_path.is_file():
                    print(f"{model_id}\t{protocol}\t{mode}\tnot_prepared")
                    continue
                manifest = _read_object(manifest_path)
                supplement = run_dir / "supplement/predictions.jsonl"
                supplement_count = len(load_jsonl(supplement)) if supplement.is_file() else 0
                completed = (run_dir / "metrics.json").is_file()
                print(
                    f"{model_id}\t{protocol}\t{mode}\t{manifest['status']}\t"
                    f"reused={manifest['reused_item_count']}\t"
                    f"missing={manifest['missing_item_count']}\t"
                    f"supplement={supplement_count}\tscored={str(completed).lower()}"
                )


def _chain_groups(
    items: list[dict[str, Any]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for item in items:
        chain_id = str(item["routing"]["chain_id"])
        if chain_id not in grouped:
            order.append(chain_id)
        grouped[chain_id].append(item)
    return [(chain_id, grouped[chain_id]) for chain_id in order]


def _rewrite_prediction(row: dict[str, Any], run_id: str) -> dict[str, Any]:
    value = copy.deepcopy(row)
    value["run_id"] = run_id
    return value


def _target_run_dir(
    experiment_root: Path, model_id: str, protocol: str, mode: str
) -> Path:
    return experiment_root / "runs" / model_id / protocol / mode / "attempt-01"


def _attempt_number(path: Path) -> int:
    match = re.fullmatch(r"attempt-(\d+)", path.name)
    return int(match.group(1)) if match else -1


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML object: {path}")
    return value


def _write_object(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
