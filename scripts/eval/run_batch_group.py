"""Run several compiled batches for one model while loading the adapter once."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_jsonl, load_run_config, prompt_for_run_config  # noqa: E402
from usvqa.eval.anchors import load_direct_anchor, load_gold_anchor  # noqa: E402
from usvqa.eval.runner import (  # noqa: E402
    retry_failed_direct_batch,
    run_batch,
    run_conditioned_batch,
    run_p4_direct_gated_batch,
)
from usvqa.models.registry import create_adapter  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.release.p3_materializer import load_materialized_p3_records  # noqa: E402
from usvqa.runtime.benchmark_loader import BenchmarkLoader  # noqa: E402
from usvqa.release.runtime import (  # noqa: E402
    ReleaseP3Loader,
    TestReleaseLoader,
    load_verified_release_manifest,
)
from usvqa.runtime.hashing import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument(
        "--retry-failed-direct-run-dir",
        type=Path,
        default=None,
        help="Repair a complete Direct run before executing the grouped runs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume each run from its validated persisted prediction prefix.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dirs = [path if path.is_absolute() else REPO_ROOT / path for path in args.run_dir]
    retry_dir = args.retry_failed_direct_run_dir
    if retry_dir is not None:
        retry_dir = retry_dir if retry_dir.is_absolute() else REPO_ROOT / retry_dir
    configs = [load_run_config(REPO_ROOT, run_dir) for run_dir in run_dirs]
    retry_config = load_run_config(REPO_ROOT, retry_dir) if retry_dir is not None else None
    model_identities = {
        (
            str(config["model"]["provider"]),
            str(config["model"]["name"]),
            config["model"]["requested_version"],
        )
        for config in configs
    }
    if retry_config is not None:
        model_identities.add(
            (
                str(retry_config["model"]["provider"]),
                str(retry_config["model"]["name"]),
                retry_config["model"]["requested_version"],
            )
        )
    if len(model_identities) != 1:
        raise ValueError("Grouped run directories must use the same model checkpoint")
    if len({str(config["run_id"]) for config in configs}) != len(configs):
        raise ValueError("Grouped run directories must have unique run IDs")

    adapter = create_adapter(retry_config or configs[0], repo_root=REPO_ROOT)
    if retry_dir is not None:
        assert retry_config is not None
        repaired = retry_failed_direct_batch(
            repo_root=REPO_ROOT,
            run_config=retry_config,
            items=load_jsonl(retry_dir / "compiled_inputs.jsonl"),
            prompt_template=prompt_for_run_config(REPO_ROOT, retry_config),
            adapter=adapter,
            predictions_path=retry_dir / "predictions.jsonl",
            failures_path=retry_dir / "failures.jsonl",
            failure_attempts_path=retry_dir / "failure_attempts.jsonl",
        )
        repair_failures = sum(
            row["status"] != "completed" or row["parse_status"] != "ok"
            for row in repaired
        )
        print(
            f"[repair] run_id={retry_config['run_id']} "
            f"predictions={len(repaired)} failures={repair_failures}",
            flush=True,
        )
    for index, (run_dir, run_config) in enumerate(zip(run_dirs, configs), 1):
        mode = str(run_config["prompt"]["reasoning_mode"])
        protocols = list(run_config["selection"]["protocols"])
        base_path = run_dir / "compiled_inputs.base.jsonl"
        is_p4 = run_config["selection"]["protocols"] == ["P4"]
        items = load_jsonl(base_path if base_path.exists() and (mode != "direct" or is_p4)
                           else run_dir / "compiled_inputs.jsonl")
        prompt_template = prompt_for_run_config(REPO_ROOT, run_config)
        print(
            f"[{index}/{len(run_dirs)}] run_id={run_config['run_id']} mode={mode}",
            flush=True,
        )
        loader = None
        source_by_qa = None
        if protocols == ["P3"]:
            release_root = run_config["benchmark"].get("release_root")
            if not release_root:
                raise ValueError("Grouped P3 execution requires a self-contained release")
            release_path = REPO_ROOT / str(release_root)
            allowed_statuses = (str(run_config["benchmark"]["release_status"]),)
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
            dynamic_path = REPO_ROOT / str(
                run_config["benchmark"].get("dynamic_qa_source", "")
            )
            if not dynamic_path.is_file():
                raise FileNotFoundError("Materialized P3 QA source is missing")
            if sha256_file(dynamic_path) != run_config["benchmark"]["qa_source_digest"]:
                raise ValueError("Materialized P3 QA source digest differs from RunConfig")
            dynamic_records = load_materialized_p3_records(dynamic_path)
            source_by_qa = {record.qa_id: record for record in dynamic_records}
        elif mode != "direct" or is_p4:
            release_root = run_config["benchmark"].get("release_root")
            loader = (
                TestReleaseLoader(
                    REPO_ROOT,
                    REPO_ROOT / str(release_root),
                    language=str(run_config["prompt"]["language"]),
                    include_gold=mode == "gold_conditioned",
                    allowed_statuses=(str(run_config["benchmark"]["release_status"]),),
                )
                if release_root
                else BenchmarkLoader(
                    REPO_ROOT,
                    str(run_config["benchmark"]["version"]),
                    str(run_config["prompt"]["language"]),
                )
            )
            source_by_qa = loader.records_by_qa_id(
                run_config["selection"]["datasets"]
            )
        if mode == "direct" and is_p4:
            assert loader is not None
            predictions, materialized_items = run_p4_direct_gated_batch(
                repo_root=REPO_ROOT, run_config=run_config, items=items,
                source_by_qa=source_by_qa,
                prompt_template=prompt_template, adapter=adapter,
                predictions_path=run_dir / "predictions.jsonl",
                failures_path=run_dir / "failures.jsonl", resume=args.resume,
            )
            write_jsonl(run_dir / "compiled_inputs.materialized.tmp.jsonl", materialized_items)
            (run_dir / "compiled_inputs.materialized.tmp.jsonl").replace(run_dir / "compiled_inputs.jsonl")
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
            assert loader is not None
            anchor_predictions = None
            if mode == "model_conditioned":
                metadata = run_config["direct_anchor"]
                anchor = load_direct_anchor(
                    repo_root=REPO_ROOT, run_dir=REPO_ROOT / metadata["run_dir"],
                    protocol=run_config["selection"]["protocols"][0],
                    model_profile_digest=run_config["model"]["profile_digest"],
                    selection_digest=run_config["selection"]["selection_digest"],
                    source_by_qa=source_by_qa,
                    expected_identity=dict(run_config["benchmark"]["identity"]),
                    expected_input_policy=dict(run_config["input_policy"]),
                    expected_language=str(run_config["prompt"]["language"]),
                    expected_metadata=metadata,
                )
                chains = {str(item["routing"]["chain_id"]) for item in items}
                anchor_items = [item for item in anchor.items
                                if str(item["routing"]["chain_id"]) in chains]
                anchor_predictions = anchor.predictions_by_item_id
            else:
                anchor_items = load_gold_anchor(
                    repo_root=REPO_ROOT,
                    run_dir=run_dir,
                    source_by_qa=source_by_qa,
                    protocol=run_config["selection"]["protocols"][0],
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
        failures = sum(row["parse_status"] != "ok" for row in predictions)
        print(
            f"[{index}/{len(run_dirs)}] predictions={len(predictions)} failures={failures}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
