"""Run a deterministic no-network P3 event-gate smoke test."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.p3_streaming import gate_item_id, run_p3_gate  # noqa: E402
from usvqa.eval.config import load_p3_gate_prompt  # noqa: E402
from usvqa.models.providers.mock import MockAdapter  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--dataset", action="append", required=True, dest="datasets")
    parser.add_argument("--split", action="append", choices=("train", "val", "test"), dest="splits")
    parser.add_argument("--video-id", action="append", dest="video_ids")
    parser.add_argument("--max-videos", type=int, default=1)
    parser.add_argument(
        "--mock-mode",
        choices=("always_no", "first_frame_yes", "trigger_frame", "invalid_first", "fail_first"),
        default="always_no",
    )
    parser.add_argument("--trigger-frame", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_videos < 1:
        raise ValueError("--max-videos must be at least 1")
    if args.mock_mode == "trigger_frame" and args.trigger_frame is None:
        raise ValueError("--trigger-frame is required for --mock-mode trigger_frame")
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    run_id = args.run_id or run_dir.name
    loader = P3BenchmarkLoader(REPO_ROOT)
    instances = loader.select_instances(
        datasets=args.datasets,
        splits=args.splits or ["test"],
        video_ids=args.video_ids,
        max_videos=args.max_videos,
    )
    if not instances:
        raise ValueError("P3 mock selection is empty")

    prompt = load_p3_gate_prompt(REPO_ROOT)
    answers: dict[str, str] = {}
    invalid: set[str] = set()
    failures: set[str] = set()
    for source in instances:
        start = int(source.data["stream"]["start_frame"])
        end = int(source.data["stream"]["evaluator_end_frame"])
        stride = int(source.data["stream"]["frame_stride"])
        target = start
        if args.mock_mode == "trigger_frame":
            target = int(args.trigger_frame)
            if target < start or target > end or (target - start) % stride:
                raise ValueError(f"Mock trigger frame is outside stream: {source.instance_id}:{target}")
        item_id = gate_item_id(source.instance_id, target)
        if args.mock_mode in {"first_frame_yes", "trigger_frame"}:
            answers[item_id] = "Yes"
        elif args.mock_mode == "invalid_first":
            invalid.add(item_id)
        elif args.mock_mode == "fail_first":
            failures.add(item_id)

    manifest = {
        "schema_version": "p3_gate_mock_manifest.v1",
        "run_id": run_id,
        "created_at": _now(),
        "benchmark_version": "1.2",
        "p3_instance_source_digest": loader.source_digest(),
        "prompt_template_id": prompt.template_id,
        "prompt_template_digest": prompt.digest,
        "media_policy": "full_prefix",
        "stream_cache_used": False,
        "mock_mode": args.mock_mode,
        "mock_trigger_frame": args.trigger_frame,
        "datasets": args.datasets,
        "splits": args.splits or ["test"],
        "instance_ids": [source.instance_id for source in instances],
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    results, traces = run_p3_gate(
        repo_root=REPO_ROOT,
        run_id=run_id,
        instances=instances,
        prompt_template=prompt,
        adapter=MockAdapter(
            model="mock-p3-gate",
            fail_item_ids=failures,
            invalid_item_ids=invalid,
            answers_by_item_id=answers,
        ),
        inputs_path=run_dir / "gate_inputs.jsonl",
        trace_path=run_dir / "gate_trace.jsonl",
        results_path=run_dir / "gate_results.jsonl",
        failures_path=run_dir / "gate_failures.jsonl",
    )
    print(f"instances={len(results)}")
    print(f"gate_steps={len(traces)}")
    print(f"failures={sum(result['status'] == 'failed' for result in results)}")
    print(f"run_dir={run_dir}")
    return 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
