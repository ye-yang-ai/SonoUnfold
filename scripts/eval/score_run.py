"""Score one completed run against evaluator-only benchmark gold."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_jsonl, load_run_config  # noqa: E402
from usvqa.eval.experiment import update_experiment_run_status  # noqa: E402
from usvqa.eval.metrics import score_runtime_run  # noqa: E402
from usvqa.eval.p3_metrics import score_p3_gate_result  # noqa: E402
from usvqa.eval.runner import p4_w1_allows_progress  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.release.p3_materializer import load_materialized_p3_records  # noqa: E402
from usvqa.release.runtime import ReleaseLoader, ReleaseP3Loader  # noqa: E402
from usvqa.runtime.hashing import canonical_digest, sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a completed benchmark run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    run_config = load_run_config(REPO_ROOT, run_dir)
    release_root = run_config["benchmark"].get("release_root")
    if release_root:
        if run_config["selection"]["protocols"] == ["P3"]:
            loader = ReleaseP3Loader(
                REPO_ROOT,
                REPO_ROOT / str(release_root),
                language=str(run_config["prompt"]["language"]),
                include_gold=True,
                allowed_statuses=(str(run_config["benchmark"]["release_status"]),),
            )
            dynamic_path = REPO_ROOT / str(
                run_config["benchmark"].get("dynamic_qa_source", "")
            )
            if not dynamic_path.is_file():
                raise FileNotFoundError("Materialized P3 QA source is missing")
            if sha256_file(dynamic_path) != run_config["benchmark"]["qa_source_digest"]:
                raise ValueError("Materialized P3 QA source digest differs from RunConfig")
            records = load_materialized_p3_records(dynamic_path)
            records, gate_outcomes = _p3_records_with_gate_outcomes(
                run_dir=run_dir,
                run_config=run_config,
                loader=loader,
                records=records,
            )
            write_jsonl(run_dir / "p3_gate_outcomes.jsonl", gate_outcomes)
            source_by_qa = {record.qa_id: record for record in records}
            items = load_jsonl(run_dir / "compiled_inputs.jsonl")
            predictions = load_jsonl(run_dir / "predictions.jsonl")
            if run_config["prompt"]["reasoning_mode"] == "gold_conditioned":
                items, predictions = _gold_downstream_scoring_cohort(
                    items, predictions, protocol="P3"
                )
                write_jsonl(run_dir / "scoring_inputs.jsonl", items)
                write_jsonl(run_dir / "scoring_predictions.jsonl", predictions)
            metrics = score_runtime_run(
                repo_root=REPO_ROOT,
                run_config=run_config,
                items=items,
                predictions=predictions,
                source_by_qa=source_by_qa,
                run_dir=run_dir,
                allow_existing=True,
            )
            if run_config.get("schema_version") == "2.0":
                update_experiment_run_status(
                    repo_root=REPO_ROOT, run_dir=run_dir, status="completed"
                )
            print(f"selected={len(predictions)}")
            print(f"accuracy={metrics['metrics']['accuracy']}")
            print(f"metrics={run_dir / 'metrics.json'}")
            return 0
        ReleaseLoader(
            REPO_ROOT,
            REPO_ROOT / str(release_root),
            language=str(run_config["prompt"]["language"]),
            allowed_statuses=(str(run_config["benchmark"]["release_status"]),),
        )
        is_direct_p4 = (
            run_config["selection"]["protocols"] == ["P4"]
            and run_config["prompt"]["reasoning_mode"] == "direct"
        )
        base_inputs_path = run_dir / "compiled_inputs.base.jsonl"
        compiled_items = load_jsonl(
            base_inputs_path
            if is_direct_p4 and base_inputs_path.is_file()
            else run_dir / "compiled_inputs.jsonl"
        )
        raw_predictions = load_jsonl(run_dir / "predictions.jsonl")
        scoring_predictions = raw_predictions
        persist_scoring_view = False
        if is_direct_p4:
            materialized_items = load_jsonl(run_dir / "compiled_inputs.jsonl")
            w1_items = [
                item for item in compiled_items
                if item["routing"]["stage"] == "W1"
            ]
            w1_only = (
                len(materialized_items) == len(w1_items)
                and {item["item_id"] for item in materialized_items}
                == {item["item_id"] for item in w1_items}
            )
            compiled_items, scoring_predictions, exclusions = _direct_p4_scoring_cohort(
                compiled_items, raw_predictions, w1_only=w1_only
            )
            write_jsonl(run_dir / "p4_gate_exclusions.jsonl", exclusions)
            persist_scoring_view = True
        elif run_config["prompt"]["reasoning_mode"] == "gold_conditioned":
            compiled_items, scoring_predictions = _gold_downstream_scoring_cohort(
                compiled_items, raw_predictions,
                protocol=str(run_config["selection"]["protocols"][0]),
            )
            persist_scoring_view = True
        scoring_predictions_path = run_dir / "predictions.jsonl"
        if persist_scoring_view:
            write_jsonl(run_dir / "scoring_inputs.jsonl", compiled_items)
            write_jsonl(run_dir / "scoring_predictions.jsonl", scoring_predictions)
            scoring_predictions_path = run_dir / "scoring_predictions.jsonl"
        displayed_choices_by_qa = {
            str(row["qa_id"]): dict(row["model_input"]["choices"])
            for row in compiled_items
        }
        if len(displayed_choices_by_qa) != len(compiled_items):
            raise ValueError("Compiled inputs contain duplicate QA IDs")
        script_path = REPO_ROOT / "scripts/releases/score_test_release.py"
        spec = importlib.util.spec_from_file_location("usvqa_release_scorer", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load release scorer: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        metrics, results = module.score_release(
            REPO_ROOT / str(release_root),
            str(run_config["prompt"]["language"]),
            scoring_predictions_path,
            qa_ids=set(displayed_choices_by_qa),
            displayed_choices_by_qa=displayed_choices_by_qa,
        )
        metrics.update(
            run_id=str(run_config["run_id"]),
            identity=dict(run_config["benchmark"]["identity"]),
            selection_digest=str(run_config["selection"]["selection_digest"]),
            release_status=str(run_config["benchmark"]["release_status"]),
        )
        module.write_outputs(run_dir, metrics, results, allow_existing=True)
        if run_config.get("schema_version") == "2.0":
            update_experiment_run_status(
                repo_root=REPO_ROOT, run_dir=run_dir, status="completed"
            )
        print(f"selected={len(results)}")
        print(f"accuracy={metrics['overall']['accuracy']}")
        print(f"metrics={run_dir / 'metrics.json'}")
        return 0
    raise ValueError("Active model scoring requires a self-contained release")


def _direct_p4_scoring_cohort(
    items: list[dict], predictions: list[dict], *, w1_only: bool = False
) -> tuple[list[dict], list[dict], list[dict]]:
    """Reuse raw Direct predictions while excluding W2/W3 after non-Yes W1."""
    prediction_by_item = {str(row["item_id"]): row for row in predictions}
    if len(prediction_by_item) != len(predictions):
        raise ValueError("Direct P4 predictions contain duplicate item IDs")
    w1_by_chain = {
        str(item["routing"]["chain_id"]): item
        for item in items
        if item["routing"]["stage"] == "W1"
    }
    eligible_chains = {
        chain_id
        for chain_id, item in w1_by_chain.items()
        if p4_w1_allows_progress(item, prediction_by_item.get(str(item["item_id"])))
    }
    selected: list[dict] = []
    exclusions: list[dict] = []
    for item in items:
        stage = str(item["routing"]["stage"])
        chain_id = str(item["routing"]["chain_id"])
        if stage == "W1" or (not w1_only and chain_id in eligible_chains):
            selected.append(item)
        else:
            item_id = str(item["item_id"])
            was_requested = item_id in prediction_by_item
            exclusions.append({
                "item_id": str(item["item_id"]),
                "qa_id": str(item["qa_id"]),
                "chain_id": chain_id,
                "stage": stage,
                "status": (
                    "previously_requested_excluded_from_scoring"
                    if was_requested
                    else "not_requested"
                ),
                "reason": (
                    "w1_only_deferred"
                    if w1_only and chain_id in eligible_chains
                    else "direct_w1_not_yes_or_failed"
                ),
            })
    selected_item_ids = {str(item["item_id"]) for item in selected}
    selected_predictions = [
        row for row in predictions if str(row["item_id"]) in selected_item_ids
    ]
    return selected, selected_predictions, exclusions


def _gold_downstream_scoring_cohort(
    items: list[dict], predictions: list[dict], *, protocol: str
) -> tuple[list[dict], list[dict]]:
    """Score legacy Gold runs on downstream stages while preserving raw artifacts."""
    first_stage = "W1" if protocol == "P4" else "S1"
    selected = [
        item for item in items if str(item["routing"]["stage"]) != first_stage
    ]
    selected_item_ids = {str(item["item_id"]) for item in selected}
    selected_predictions = [
        row for row in predictions if str(row["item_id"]) in selected_item_ids
    ]
    return selected, selected_predictions


def _p3_records_with_gate_outcomes(
    *, run_dir: Path, run_config: dict, loader, records: list
) -> tuple[list, list[dict]]:
    """Attach evaluator-only gate outcomes to legacy materialized P3 records."""
    existing = {
        str(record.data["p3_instance_id"]): str(record.data["p3_gate_outcome"])
        for record in records
        if record.data.get("p3_gate_outcome")
    }
    selection_path = REPO_ROOT / str(run_config["selection"]["selection_manifest"])
    selection_manifest = json.loads(selection_path.read_text(encoding="utf-8"))
    p3_ids = [str(value) for value in selection_manifest["p3_ids"]]
    sources = loader.select_instances(
        p3_ids=p3_ids, datasets=run_config["selection"]["datasets"]
    )
    if len(existing) < len({str(record.data["p3_instance_id"]) for record in records}):
        run_manifest = json.loads(
            (run_dir / "run_manifest.json").read_text(encoding="utf-8")
        )
        gate_source = run_manifest.get("p3_gate_source")
        gate_dir = (
            REPO_ROOT / str(gate_source)
            if gate_source
            else run_dir.parent.parent / "gate" / run_dir.name
        )
        gate_manifest = json.loads(
            (gate_dir / "run_manifest.json").read_text(encoding="utf-8")
        )
        if gate_manifest.get("status") != "completed":
            raise ValueError("P3 scoring requires a completed gate run")
        if gate_manifest.get("selection_digest") != run_config["selection"]["selection_digest"]:
            raise ValueError("P3 gate selection differs from the S-chain run")
        results = []
        for source in sources:
            rows = load_jsonl(
                gate_dir / "instances" / source.instance_id / "gate_results.jsonl"
            )
            if len(rows) != 1:
                raise ValueError(f"Invalid P3 gate result: {source.instance_id}")
            result = rows[0]
            results.append(result)
            metric = score_p3_gate_result(
                repo_root=REPO_ROOT, instance=source.data, result=result
            )
            existing[source.instance_id] = str(metric["outcome"])
        digest = canonical_digest(
            {
                "run_id": gate_manifest["run_id"],
                "identity": gate_manifest["identity"],
                "selection_digest": gate_manifest["selection_digest"],
                "results": results,
            }
        )
        if digest != run_config["selection"]["p3_gate_run_digest"]:
            raise ValueError("P3 gate results differ from the S-chain RunConfig")
    augmented = []
    for record in records:
        p3_id = str(record.data["p3_instance_id"])
        outcome = existing.get(p3_id)
        if outcome is None:
            raise ValueError(f"P3 materialized record has no gate outcome: {p3_id}")
        data = dict(record.data)
        data["p3_gate_outcome"] = outcome
        augmented.append(replace(record, data=data))
    outcome_rows = [
        {"p3_instance_id": p3_id, "outcome": existing[p3_id]}
        for p3_id in p3_ids
        if p3_id in existing
    ]
    return augmented, outcome_rows


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        try:
            failed_args = parse_args()
            failed_dir = (
                failed_args.run_dir
                if failed_args.run_dir.is_absolute()
                else REPO_ROOT / failed_args.run_dir
            )
            failed_config = load_run_config(REPO_ROOT, failed_dir)
            failed_manifest = failed_dir / "run_manifest.json"
            if (
                failed_config.get("schema_version") == "2.0"
                and failed_manifest.is_file()
                and json.loads(failed_manifest.read_text(encoding="utf-8")).get(
                    "status"
                )
                == "running"
            ):
                update_experiment_run_status(
                    repo_root=REPO_ROOT, run_dir=failed_dir, status="failed"
                )
        except Exception:
            pass
        raise
