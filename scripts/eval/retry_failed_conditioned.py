"""Retry failed conditioned records and descendants whose context changes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from usvqa.eval import runner  # noqa: E402
from usvqa.eval.anchors import load_direct_anchor  # noqa: E402
from usvqa.eval.config import load_jsonl, load_run_config, prompt_for_run_config  # noqa: E402
from usvqa.models.registry import create_adapter  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.release.runtime import ReleaseLoader  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    config = load_run_config(ROOT, run_dir)
    if config["prompt"]["reasoning_mode"] != "model_conditioned" or config["selection"]["protocols"] != ["P4"]:
        raise ValueError("This supplement requires a P4 model-conditioned run")

    base_items = load_jsonl(run_dir / "compiled_inputs.base.jsonl")
    old_items = load_jsonl(run_dir / "compiled_inputs.jsonl")
    old_predictions = load_jsonl(run_dir / "predictions.jsonl")
    if len(base_items) != len(old_items) or len(old_items) != len(old_predictions):
        raise ValueError("Conditioned run is incomplete")
    old_by_id = {str(row["item_id"]): row for row in old_predictions}
    if len(old_by_id) != len(old_predictions):
        raise ValueError("Duplicate prediction item ID")
    for item, prediction in zip(old_items, old_predictions):
        runner._validate_resume_prediction(config, item, prediction)
    failed_before = sum(row["status"] != "completed" or row["parse_status"] != "ok" for row in old_predictions)
    if not failed_before:
        print(f"predictions={len(old_predictions)} failures=0 retried=0")
        return 0

    release = ReleaseLoader(
        ROOT,
        ROOT / str(config["benchmark"]["release_root"]),
        language=str(config["prompt"]["language"]),
        allowed_statuses=(str(config["benchmark"]["release_status"]),),
    )
    sources = release.records_by_qa_id(config["selection"]["datasets"])
    anchor_metadata = config["direct_anchor"]
    anchor = load_direct_anchor(
        repo_root=ROOT,
        run_dir=ROOT / str(anchor_metadata["run_dir"]),
        protocol="P4",
        model_profile_digest=str(config["model"]["profile_digest"]),
        selection_digest=str(config["selection"]["selection_digest"]),
        source_by_qa=sources,
        expected_identity=dict(config["benchmark"]["identity"]),
        expected_input_policy=dict(config["input_policy"]),
        expected_language=str(config["prompt"]["language"]),
        expected_metadata=anchor_metadata,
    )
    downstream_chains = {str(item["routing"]["chain_id"]) for item in base_items}
    anchor_items = [item for item in anchor.items if str(item["routing"]["chain_id"]) in downstream_chains]

    stage = run_dir / ".retry_conditioned_stage"
    stage.mkdir(exist_ok=True)
    stage_predictions = stage / "predictions.jsonl"
    stage_failures = stage / "failures.jsonl"
    if stage_predictions.exists() != stage_failures.exists():
        raise ValueError("Incomplete retry staging outputs")
    history = run_dir / "failure_attempts.jsonl"
    retried: set[str] = set()
    original_run_one = runner._run_one

    def reuse_or_retry(*, run_config, item, prompt_template, adapter):
        item_id = str(item["item_id"])
        previous = old_by_id[item_id]
        if (previous["status"] == "completed" and previous["parse_status"] == "ok"
                and previous["input_digest"] == item["audit"]["input_digest"]):
            return previous
        with history.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(previous, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        retried.add(item_id)
        return original_run_one(
            run_config=run_config, item=item, prompt_template=prompt_template, adapter=adapter
        )

    runner._run_one = reuse_or_retry
    try:
        predictions, materialized = runner.run_conditioned_batch(
            repo_root=ROOT,
            run_config=config,
            items=base_items,
            source_by_qa=sources,
            prompt_template=prompt_for_run_config(ROOT, config),
            adapter=create_adapter(config, repo_root=ROOT),
            predictions_path=stage_predictions,
            failures_path=stage_failures,
            anchor_items=anchor_items,
            anchor_predictions_by_item_id=anchor.predictions_by_item_id,
            resume=stage_predictions.exists(),
        )
    finally:
        runner._run_one = original_run_one

    if len(predictions) != len(old_predictions) or len(materialized) != len(old_items):
        raise ValueError("Retry changed the cohort size")
    items_by_id = {str(item["item_id"]): item for item in materialized}
    for prediction in predictions:
        item = items_by_id[str(prediction["item_id"])]
        validate_contract(ROOT, "prediction", prediction)
        runner._validate_resume_prediction(config, item, prediction)
    write_jsonl(stage / "compiled_inputs.jsonl", materialized)
    for name in ("predictions.jsonl", "failures.jsonl", "compiled_inputs.jsonl", "conditioned_context_audit.jsonl"):
        (stage / name).replace(run_dir / name)
    stage.rmdir()
    failures = sum(row["status"] != "completed" or row["parse_status"] != "ok" for row in predictions)
    print(f"predictions={len(predictions)} failures={failures} retried={len(retried)}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
