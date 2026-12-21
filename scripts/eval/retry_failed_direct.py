"""Retry only the failed records in a complete Direct benchmark run."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_jsonl, load_run_config, prompt_for_run_config  # noqa: E402
from usvqa.eval.runner import retry_failed_direct_batch  # noqa: E402
from usvqa.models.registry import create_adapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Override the adapter output limit for this supplement only.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    run_config = load_run_config(REPO_ROOT, run_dir)
    items = load_jsonl(run_dir / "compiled_inputs.jsonl")
    adapter_config = copy.deepcopy(run_config)
    overrides: dict[str, int] = {}
    if args.max_output_tokens is not None:
        if args.max_output_tokens < 1:
            raise ValueError("--max-output-tokens must be positive")
        adapter_config["model"]["max_output_tokens"] = args.max_output_tokens
        overrides["max_output_tokens"] = args.max_output_tokens
    failed_before = sum(
        row["status"] != "completed" or row["parse_status"] != "ok"
        for row in load_jsonl(run_dir / "predictions.jsonl")
    )
    invocation = {
        "schema_version": "direct_retry_invocation.v1",
        "started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_id": run_config["run_id"],
        "failed_before": failed_before,
        "overrides": overrides,
    }
    invocation_path = run_dir / "retry_invocations.jsonl"
    with invocation_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(invocation, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    adapter = create_adapter(adapter_config, repo_root=REPO_ROOT)
    predictions = retry_failed_direct_batch(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=items,
        prompt_template=prompt_for_run_config(REPO_ROOT, run_config),
        adapter=adapter,
        predictions_path=run_dir / "predictions.jsonl",
        failures_path=run_dir / "failures.jsonl",
        failure_attempts_path=run_dir / "failure_attempts.jsonl",
    )
    failures = sum(
        row["status"] != "completed" or row["parse_status"] != "ok"
        for row in predictions
    )
    print(f"predictions={len(predictions)}")
    print(f"failures={failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
