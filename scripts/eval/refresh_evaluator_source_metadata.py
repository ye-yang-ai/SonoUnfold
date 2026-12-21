"""Refresh run source digests after a verified evaluator-only QA metadata change."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import (  # noqa: E402
    load_jsonl,
    load_run_config,
    prompt_for_run_config,
    write_run_config,
)
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.runtime.benchmark_loader import BenchmarkLoader  # noqa: E402
from usvqa.runtime.input_compiler import InputCompiler  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reports = [
        _refresh_run(_repo_path(path), reason=args.reason, apply=args.apply)
        for path in args.run_dir
    ]
    print(f"runs={len(reports)}")
    print(f"mode={'apply' if args.apply else 'dry-run'}")
    print(f"changed_source_records={sum(row['changed_source_records'] for row in reports)}")
    print(f"verified_unchanged_model_inputs={sum(row['verified_unchanged_model_inputs'] for row in reports)}")
    return 0


def _refresh_run(run_dir: Path, *, reason: str, apply: bool) -> dict[str, Any]:
    config = load_run_config(REPO_ROOT, run_dir)
    language = str(config["prompt"]["language"])
    if config["prompt"]["reasoning_mode"] != "direct":
        raise ValueError(
            "Evaluator source metadata refresh currently supports direct runs only"
        )
    loader = BenchmarkLoader(
        REPO_ROOT,
        str(config["benchmark"]["version"]),
        language,
    )
    prompt = prompt_for_run_config(REPO_ROOT, config)
    items = load_jsonl(run_dir / "compiled_inputs.jsonl")
    predictions = load_jsonl(run_dir / "predictions.jsonl")
    predictions_by_item = {str(row["item_id"]): row for row in predictions}
    if len(predictions_by_item) != len(predictions):
        raise ValueError(f"Duplicate predictions in {run_dir}")

    current_by_qa = loader.records_by_qa_id(config["selection"]["datasets"])
    ordered_records = []
    for item in items:
        qa_id = str(item["qa_id"])
        if qa_id not in current_by_qa:
            raise ValueError(f"Current QA source is missing {qa_id}")
        ordered_records.append(current_by_qa[qa_id])

    compiler = InputCompiler(
        repo_root=REPO_ROOT,
        run_config=config,
        prompt_template=prompt,
    )
    refreshed_items = compiler.compile_records(ordered_records)
    if len(refreshed_items) != len(items):
        raise ValueError(f"Compiled item count changed for {run_dir}")

    changed_source_records = 0
    for old, new in zip(items, refreshed_items, strict=True):
        if _without_source_digest(old) != _without_source_digest(new):
            raise ValueError(
                f"Model-visible or runtime input changed for {old['item_id']}; predictions cannot be reused"
            )
        if old["audit"]["source_record_digest"] != new["audit"]["source_record_digest"]:
            changed_source_records += 1
        prediction = predictions_by_item.get(str(old["item_id"]))
        if prediction is None:
            raise ValueError(f"Missing prediction for {old['item_id']}")
        if prediction["input_digest"] != old["audit"]["input_digest"]:
            raise ValueError(f"Existing prediction input digest is invalid for {old['item_id']}")
        if prediction["input_digest"] != new["audit"]["input_digest"]:
            raise ValueError(f"Refreshed input digest changed for {old['item_id']}")

    old_qa_digest = str(config["benchmark"]["qa_source_digest"])
    new_qa_digest = loader.qa_source_digest()
    report = {
        "schema_version": "evaluator_source_metadata_refresh.v1",
        "run_id": str(config["run_id"]),
        "reason": reason,
        "language": language,
        "old_qa_source_digest": old_qa_digest,
        "new_qa_source_digest": new_qa_digest,
        "changed_source_records": changed_source_records,
        "verified_unchanged_model_inputs": len(items),
        "model_visible_inputs_changed": False,
        "predictions_reused": True,
    }
    if apply:
        updated_config = copy.deepcopy(config)
        updated_config["benchmark"]["qa_source_digest"] = new_qa_digest
        write_jsonl(run_dir / "compiled_inputs.jsonl", refreshed_items)
        write_run_config(run_dir / "run_config.yaml", updated_config)
        report["applied_at"] = _now()
        (run_dir / "source_metadata_refresh.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        report["applied_at"] = None
    print(
        f"{config['run_id']}: changed_sources={changed_source_records}, "
        f"verified_inputs={len(items)}, qa_digest_changed={old_qa_digest != new_qa_digest}"
    )
    return report


def _without_source_digest(item: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(item)
    result["audit"].pop("source_record_digest")
    return result


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
