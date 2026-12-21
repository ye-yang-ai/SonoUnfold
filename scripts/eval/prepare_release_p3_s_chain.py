"""Materialize and compile release-native P3 S-chains from a completed gate run."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import build_release_run_config, write_run_config  # noqa: E402
from usvqa.eval.anchors import (  # noqa: E402
    gold_anchor_metadata,
    load_direct_anchor,
    select_gold_anchor_items,
)
from usvqa.eval.config_layout import load_model_profile, load_suite_config  # noqa: E402
from usvqa.eval.experiment import register_prepared_run  # noqa: E402
from usvqa.eval.p3_gate_migrations import resolve_migrated_p3_gate  # noqa: E402
from usvqa.eval.p3_metrics import score_p3_gate_result  # noqa: E402
from usvqa.qa.jsonl import read_jsonl, write_jsonl  # noqa: E402
from usvqa.release.p3_materializer import ReleaseP3Materializer  # noqa: E402
from usvqa.release.runtime import (  # noqa: E402
    ReleaseFrameStore,
    ReleaseP3Loader,
    load_verified_release_manifest,
)
from usvqa.runtime.hashing import canonical_digest, sha256_file  # noqa: E402
from usvqa.runtime.input_compiler import InputCompiler  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument(
        "--reasoning-mode",
        choices=("direct", "model_conditioned", "gold_conditioned"),
        required=True,
    )
    parser.add_argument("--direct-anchor-run-dir", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.experiment_id):
        raise ValueError("Experiment ID must be a lowercase path-safe slug")
    if args.attempt < 1:
        raise ValueError("Attempt must be positive")

    suite_path = _repo_path(args.suite)
    release_root = _repo_path(args.release_root)
    selection_path = _repo_path(args.selection)
    model_path = _repo_path(args.model_config)
    suite = load_suite_config(REPO_ROOT, suite_path)
    if "P3" not in suite["selection"]["protocols"]:
        raise ValueError("Suite does not include P3")
    _, model_profile, _ = load_model_profile(REPO_ROOT, model_path)
    model_id = str(model_profile["model_id"])
    if args.reasoning_mode not in suite["reasoning_modes"]["P3"]:
        raise ValueError("Suite does not allow the requested P3 reasoning mode")
    if args.reasoning_mode == "model_conditioned" and args.direct_anchor_run_dir is None:
        raise ValueError("Model-conditioned P3 requires --direct-anchor-run-dir")
    if args.reasoning_mode != "model_conditioned" and args.direct_anchor_run_dir is not None:
        raise ValueError("A Direct anchor may be supplied only for Model-conditioned P3")
    modes = [args.reasoning_mode]

    manifest = load_verified_release_manifest(
        release_root,
        allowed_statuses=tuple(suite["release_policy"]["allowed_statuses"]),
    )
    if not manifest["capabilities"].get("p3_frozen_formal_s_chain_scoring"):
        raise ValueError("Release does not freeze formal P3 S-chain materialization")
    loader = ReleaseP3Loader(
        REPO_ROOT,
        release_root,
        "en",
        include_gold=True,
        allowed_statuses=tuple(suite["release_policy"]["allowed_statuses"]),
        verified_manifest=manifest,
    )
    selection = _read_object(selection_path)
    sources = loader.select_instances(
        p3_ids=selection["p3_ids"], datasets=selection["datasets"]
    )

    experiment_root = REPO_ROOT / "outputs/experiments" / args.experiment_id
    migrated_gate = resolve_migrated_p3_gate(
        REPO_ROOT,
        model_id=model_id,
        model_profile=model_path,
        release_id=str(selection["release_id"]),
        data_release_digest=str(manifest["data_release_digest"]),
        selection_digest=str(selection["selection_digest"]),
        split=str(selection["split"]),
        language=str(selection["language"]),
    )
    gate_dir = (
        migrated_gate.gate_dir
        if migrated_gate is not None
        else (
            experiment_root
            / "runs"
            / model_id
            / "P3"
            / "gate"
            / f"attempt-{args.attempt:02d}"
        )
    )
    gate_source = gate_dir.relative_to(REPO_ROOT).as_posix()
    gate_manifest = _read_object(gate_dir / "run_manifest.json")
    if gate_manifest.get("status") != "completed":
        raise ValueError("P3 S-chain requires a completed gate run")
    if gate_manifest.get("selection_digest") != selection.get("selection_digest"):
        raise ValueError("P3 gate selection differs from the S-chain selection")
    if gate_manifest.get("model_profile") != model_path.relative_to(REPO_ROOT).as_posix():
        raise ValueError("P3 gate model profile differs from the S-chain model")

    results: list[dict[str, Any]] = []
    trigger_frames: dict[str, int] = {}
    gate_outcomes: dict[str, str] = {}
    for source in sources:
        path = gate_dir / "instances" / source.instance_id / "gate_results.jsonl"
        rows = read_jsonl(path)
        if len(rows) != 1 or rows[0].get("p3_instance_id") != source.instance_id:
            raise ValueError(f"Invalid P3 gate result: {source.instance_id}")
        result = rows[0]
        results.append(result)
        gate_metric = score_p3_gate_result(
            repo_root=REPO_ROOT,
            instance=source.data,
            result=result,
        )
        frame = result.get("predicted_trigger_frame")
        if (
            result.get("status") == "completed"
            and isinstance(frame, int)
            and not isinstance(frame, bool)
        ):
            trigger_frames[source.instance_id] = frame
            gate_outcomes[source.instance_id] = str(gate_metric["outcome"])
    gate_digest = canonical_digest(
        {
            "run_id": gate_manifest["run_id"],
            "identity": gate_manifest["identity"],
            "selection_digest": gate_manifest["selection_digest"],
            "results": results,
        }
    )

    materialization_root = (
        experiment_root
        / "runs"
        / model_id
        / "P3"
        / "materialization"
        / args.reasoning_mode
        / f"attempt-{args.attempt:02d}"
    )
    if materialization_root.exists():
        raise FileExistsError(f"P3 materialization already exists: {materialization_root}")
    materializer = ReleaseP3Materializer(
        repo_root=REPO_ROOT,
        release_root=release_root,
        output_root=materialization_root,
        allowed_statuses=tuple(suite["release_policy"]["allowed_statuses"]),
        verified_manifest=manifest,
    )
    records = materializer.materialize(
        sources=sources,
        trigger_frames=trigger_frames,
        gate_outcomes=gate_outcomes,
        language="en",
    )
    qa_path = materialization_root / "runtime_qa.evaluator_only.jsonl"
    frame_store = ReleaseFrameStore(
        repo_root=REPO_ROOT,
        release_root=release_root,
        verified_manifest=manifest,
        runtime_asset_root=materialization_root,
    )
    source_by_qa = {record.qa_id: record for record in records}
    anchor = None
    if args.direct_anchor_run_dir is not None:
        anchor = load_direct_anchor(
            repo_root=REPO_ROOT,
            run_dir=_repo_path(args.direct_anchor_run_dir),
            protocol="P3",
            model_profile_digest=sha256_file(model_path),
            selection_digest=str(selection["selection_digest"]),
            source_by_qa=source_by_qa,
            expected_identity=_expected_identity(manifest, selection),
            expected_input_policy=dict(suite["runtime"]["input_policy"]),
            expected_language="en",
        )

    for mode in modes:
        run_dir = (
            experiment_root
            / "runs"
            / model_id
            / "P3"
            / mode
            / f"attempt-{args.attempt:02d}"
        )
        if run_dir.exists():
            raise FileExistsError(f"P3 S-chain run already exists: {run_dir}")
        run_id = (
            f"{args.experiment_id}__{model_id}__p3__{mode}__a{args.attempt:02d}"
        )
        run_config, _, prompt, qa_ids = build_release_run_config(
            repo_root=REPO_ROOT,
            run_id=run_id,
            output_dir=run_dir,
            suite_path=suite_path,
            release_loader=loader,
            selection_manifest_path=selection_path,
            model_config_path=model_path,
            protocol="P3",
            reasoning_mode=mode,
            dynamic_records=records,
            dynamic_qa_source_path=qa_path,
            p3_gate_run_digest=gate_digest,
            direct_anchor=anchor.metadata if anchor is not None else None,
        )
        compiler = InputCompiler(
            repo_root=REPO_ROOT,
            run_config=run_config,
            prompt_template=prompt,
            frame_store=frame_store,
        )
        compiled = compiler.compile_records(records)
        selected_qa_ids = set(qa_ids)
        items = [item for item in compiled if str(item["qa_id"]) in selected_qa_ids]
        if [item["qa_id"] for item in items] != qa_ids:
            raise ValueError("Compiled P3 records differ from materialized source order")
        anchor_items = (
            select_gold_anchor_items(
                compiled_items=compiled,
                downstream_items=items,
                source_by_qa=source_by_qa,
            ) if mode == "gold_conditioned" else []
        )
        run_dir.mkdir(parents=True)
        write_run_config(run_dir / "run_config.yaml", run_config)
        write_jsonl(run_dir / "compiled_inputs.jsonl", items)
        if mode != "direct":
            write_jsonl(run_dir / "compiled_inputs.base.jsonl", items)
        if anchor_items:
            write_jsonl(run_dir / "anchor_inputs.jsonl", anchor_items)
        gold_anchor = (
            gold_anchor_metadata(run_dir / "anchor_inputs.jsonl", anchor_items)
            if anchor_items
            else None
        )
        _write_json(
            run_dir / "run_manifest.json",
            {
                "schema_version": "uteval.run_manifest.v1",
                "run_id": run_id,
                "status": "prepared",
                "created_at": _now(),
                "identity": run_config["benchmark"]["identity"],
                "protocol": "P3",
                "reasoning_mode": mode,
                "model_profile": run_config["model"]["profile_path"],
                "p3_gate_run_digest": gate_digest,
                "p3_gate_source": gate_source,
                "p3_gate_migration_policy_id": (
                    migrated_gate.migration_policy_id
                    if migrated_gate is not None
                    else None
                ),
                "triggered_instance_count": len(trigger_frames),
                "item_count": len(items),
                "direct_anchor": anchor.metadata if anchor is not None else None,
                "gold_anchor": gold_anchor,
            },
        )
        register_prepared_run(
            repo_root=REPO_ROOT,
            experiment_root=experiment_root,
            experiment_id=args.experiment_id,
            run_config=run_config,
            protocol="P3",
            reasoning_mode=mode,
        )
        print(f"mode={mode} items={len(items)} run_dir={run_dir.relative_to(REPO_ROOT)}")
    print(f"gate_digest={gate_digest}")
    print(f"gate_source={gate_source}")
    print(f"triggered_instances={len(trigger_frames)}")
    return 0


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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _expected_identity(release: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    return {
        "benchmark_version": "1.5",
        "data_release_digest": str(release["data_release_digest"]),
        "schema_digest": str(release["schema_digest"]),
        "prompt_bundle_digest": str(release["prompt_bundle_digest"]),
        "selection_digest": str(selection["selection_digest"]),
        "scorer_digest": str(release["scorer_digest"]),
    }


if __name__ == "__main__":
    raise SystemExit(main())
