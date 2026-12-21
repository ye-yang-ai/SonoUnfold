"""Score an existing P3 gate run against evaluator-owned event timing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.p3_metrics import score_p3_gate_result  # noqa: E402
from usvqa.qa.jsonl import read_jsonl  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing gate_metrics.json after recomputing it.",
    )
    parser.add_argument(
        "--no-update-manifest",
        action="store_true",
        help="Do not add gate_metric_outcome to run_manifest.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    run_dir = run_dir.resolve()
    metric_path = run_dir / "gate_metrics.json"
    if metric_path.exists() and not args.force:
        raise FileExistsError(f"P3 metric already exists: {metric_path}")

    manifest_path = run_dir / "run_manifest.json"
    manifest = _read_json_object(manifest_path)
    results = read_jsonl(run_dir / "gate_results.jsonl")
    if len(results) != 1:
        raise ValueError(f"Expected exactly one P3 gate result in {run_dir}, found {len(results)}")
    result = results[0]
    validate_contract(REPO_ROOT, "p3_gate_result", result)

    loader = P3BenchmarkLoader(
        REPO_ROOT,
        str(manifest.get("benchmark_version", "1.2")),
        str(manifest.get("language", "zh")),
    )
    expected_source_digest = loader.source_digest()
    if manifest.get("p3_instance_source_digest") != expected_source_digest:
        raise ValueError(
            "Run and current P3 instance source digests differ; score against the original frozen source"
        )
    matches = [
        source
        for source in loader.iter_instances([str(result["dataset"])])
        if source.instance_id == result["p3_instance_id"]
    ]
    if len(matches) != 1:
        raise ValueError(f"Cannot resolve exactly one P3 instance for {result['p3_instance_id']}")

    metric = score_p3_gate_result(
        repo_root=REPO_ROOT,
        instance=matches[0].data,
        result=result,
    )
    _write_json(metric_path, metric)
    if not args.no_update_manifest:
        manifest["trigger_policy_id"] = matches[0].data["trigger_policy_id"]
        manifest["event_type"] = matches[0].data["event_type"]
        manifest["gate_metric_outcome"] = metric["outcome"]
        _write_json(manifest_path, manifest)

    print(f"outcome={metric['outcome']}")
    print(f"predicted_trigger_frame={metric['predicted_trigger_frame']}")
    print(f"gold_confirmation_frame={metric['gold_confirmation_frame']}")
    print(f"gold_window={metric['gold_window_start_frame']}:{metric['gold_window_end_frame']}")
    print(f"metric_path={metric_path}")
    return 0


def _read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
