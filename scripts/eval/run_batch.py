"""Execute compiled inputs through the configured model adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_jsonl, load_run_config, prompt_for_run_config  # noqa: E402
from usvqa.eval.anchors import load_direct_anchor, load_gold_anchor  # noqa: E402
from usvqa.eval.experiment import update_experiment_run_status  # noqa: E402
from usvqa.eval.runner import (  # noqa: E402
    run_batch,
    run_conditioned_batch,
    run_p4_direct_gated_batch,
)
from usvqa.models.registry import create_adapter  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.release.p3_materializer import load_materialized_p3_records  # noqa: E402
from usvqa.release.runtime import (  # noqa: E402
    ReleaseLoader,
    ReleaseP3Loader,
    load_verified_release_manifest,
)
from usvqa.runtime.hashing import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a compiled stateless benchmark batch.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run after validating its persisted prediction prefix.",
    )
    parser.add_argument(
        "--p4-stop-after-w1",
        action="store_true",
        help="Run every Direct P4 W1 gate, persist the resumable barrier, and stop before W2/W3.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    run_config = load_run_config(REPO_ROOT, run_dir)
    release_root = run_config["benchmark"].get("release_root")
    if not release_root:
        raise ValueError("Active model runs require a self-contained release")
    release_path = REPO_ROOT / str(release_root)
    allowed_statuses = (str(run_config["benchmark"]["release_status"]),)
    protocols = list(run_config["selection"]["protocols"])
    dynamic_source_by_qa = None
    if protocols == ["P3"]:
        verified = load_verified_release_manifest(
            release_path, allowed_statuses=allowed_statuses
        )
        loader = ReleaseP3Loader(
            REPO_ROOT,
            release_path,
            language=str(run_config["prompt"]["language"]),
            include_gold=True,
            allowed_statuses=allowed_statuses,
            verified_manifest=verified,
        )
        dynamic_value = run_config["benchmark"].get("dynamic_qa_source")
        if not dynamic_value:
            raise ValueError("P3 S-chain run is missing its materialized QA source")
        dynamic_path = REPO_ROOT / str(dynamic_value)
        if sha256_file(dynamic_path) != run_config["benchmark"]["qa_source_digest"]:
            raise ValueError("Materialized P3 QA source digest differs from RunConfig")
        dynamic_records = load_materialized_p3_records(dynamic_path)
        dynamic_source_by_qa = {record.qa_id: record for record in dynamic_records}
    else:
        loader = ReleaseLoader(
            REPO_ROOT,
            release_path,
            language=str(run_config["prompt"]["language"]),
            include_gold=str(run_config["prompt"]["reasoning_mode"])
            == "gold_conditioned",
            allowed_statuses=allowed_statuses,
        )
    managed = run_config.get("schema_version") == "2.0"
    if managed:
        update_experiment_run_status(
            repo_root=REPO_ROOT, run_dir=run_dir, status="running"
        )
    mode = str(run_config["prompt"]["reasoning_mode"])
    base_path = run_dir / "compiled_inputs.base.jsonl"
    use_base = base_path.exists() and (mode != "direct" or protocols == ["P4"])
    if args.p4_stop_after_w1 and not (mode == "direct" and protocols == ["P4"]):
        raise ValueError(
            "--p4-stop-after-w1 is restricted to Direct runs containing only P4"
        )
    items = load_jsonl(base_path if use_base else run_dir / "compiled_inputs.jsonl")
    prompt_template = prompt_for_run_config(REPO_ROOT, run_config)
    adapter = create_adapter(run_config, repo_root=REPO_ROOT)
    source_by_qa = (
        dynamic_source_by_qa
        if dynamic_source_by_qa is not None
        else loader.records_by_qa_id(run_config["selection"]["datasets"])
    )
    if mode == "direct" and protocols == ["P4"]:
        predictions, materialized_items = run_p4_direct_gated_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=items,
            source_by_qa=source_by_qa,
            prompt_template=prompt_template,
            adapter=adapter,
            predictions_path=run_dir / "predictions.jsonl",
            failures_path=run_dir / "failures.jsonl",
            resume=args.resume,
            stop_after_w1=args.p4_stop_after_w1,
        )
        materialized_tmp = run_dir / "compiled_inputs.materialized.tmp.jsonl"
        write_jsonl(materialized_tmp, materialized_items)
        materialized_tmp.replace(run_dir / "compiled_inputs.jsonl")
    elif mode == "direct":
        predictions = run_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=items,
            prompt_template=prompt_template,
            adapter=adapter,
            predictions_path=run_dir / "predictions.jsonl",
            failures_path=run_dir / "failures.jsonl",
            resume=args.resume,
        )
    else:
        anchor_predictions = None
        if mode == "model_conditioned":
            metadata = run_config["direct_anchor"]
            anchor = load_direct_anchor(
                repo_root=REPO_ROOT,
                run_dir=REPO_ROOT / str(metadata["run_dir"]),
                protocol=protocols[0],
                model_profile_digest=str(run_config["model"]["profile_digest"]),
                selection_digest=str(run_config["selection"]["selection_digest"]),
                source_by_qa=source_by_qa,
                expected_identity=dict(run_config["benchmark"]["identity"]),
                expected_input_policy=dict(run_config["input_policy"]),
                expected_language=str(run_config["prompt"]["language"]),
                expected_metadata=metadata,
            )
            downstream_chains = {str(item["routing"]["chain_id"]) for item in items}
            anchor_items = [
                item
                for item in anchor.items
                if str(item["routing"]["chain_id"]) in downstream_chains
            ]
            anchor_predictions = anchor.predictions_by_item_id
        else:
            anchor_items = load_gold_anchor(
                repo_root=REPO_ROOT,
                run_dir=run_dir,
                source_by_qa=source_by_qa,
                protocol=protocols[0],
            )
        predictions, materialized_items = run_conditioned_batch(
            repo_root=REPO_ROOT,
            run_config=run_config,
            items=items,
            source_by_qa=source_by_qa,
            prompt_template=prompt_template,
            adapter=adapter,
            predictions_path=run_dir / "predictions.jsonl",
            failures_path=run_dir / "failures.jsonl",
            anchor_items=anchor_items,
            anchor_predictions_by_item_id=anchor_predictions,
            resume=args.resume,
        )
        materialized_tmp = run_dir / "compiled_inputs.materialized.tmp.jsonl"
        write_jsonl(materialized_tmp, materialized_items)
        materialized_tmp.replace(run_dir / "compiled_inputs.jsonl")
    print(f"predictions={len(predictions)}")
    print(f"failures={sum(row['parse_status'] != 'ok' for row in predictions)}")
    return 0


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
