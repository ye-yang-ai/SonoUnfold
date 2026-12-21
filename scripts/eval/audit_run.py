"""Audit schemas, digests, causal visibility, and run completeness."""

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

from usvqa.eval.audit import audit_run  # noqa: E402
from usvqa.eval.config import load_jsonl, load_run_config, prompt_for_run_config  # noqa: E402
from usvqa.runtime.benchmark_loader import BenchmarkLoader  # noqa: E402
from usvqa.release.runtime import TestReleaseLoader  # noqa: E402
from usvqa.release.p3_materializer import load_materialized_p3_records  # noqa: E402
from usvqa.runtime.hashing import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit one benchmark run without model calls.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository-like root containing the evaluator source snapshot.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    run_config = load_run_config(REPO_ROOT, run_dir)
    prediction_path = run_dir / "predictions.jsonl"
    metrics_path = run_dir / "metrics.json"
    audit_report_path = run_dir / "audit_report.json"
    audit_report_path.unlink(missing_ok=True)
    scoring_inputs_path = run_dir / "scoring_inputs.jsonl"
    scoring_predictions_path = run_dir / "scoring_predictions.jsonl"
    release_root = run_config["benchmark"].get("release_root")
    dynamic_source_by_qa = None
    loader = (
        TestReleaseLoader(
            REPO_ROOT,
            REPO_ROOT / str(release_root),
            language=str(run_config["prompt"]["language"]),
            include_gold=str(run_config["prompt"]["reasoning_mode"]) == "gold_conditioned",
            allowed_statuses=(str(run_config["benchmark"]["release_status"]),),
        )
        if release_root
        else BenchmarkLoader(
            args.source_root.resolve(),
            str(run_config["benchmark"]["version"]),
            str(run_config["prompt"]["language"]),
        )
    )
    if (
        release_root
        and run_config["selection"]["protocols"] == ["P3"]
        and run_config["benchmark"].get("dynamic_qa_source")
    ):
        dynamic_path = REPO_ROOT / str(run_config["benchmark"]["dynamic_qa_source"])
        if not dynamic_path.is_file():
            raise FileNotFoundError("Materialized P3 QA source is missing")
        if sha256_file(dynamic_path) != run_config["benchmark"]["qa_source_digest"]:
            raise ValueError("Materialized P3 QA source digest differs from RunConfig")
        dynamic_records = load_materialized_p3_records(dynamic_path)
        dynamic_source_by_qa = {record.qa_id: record for record in dynamic_records}
    errors = audit_run(
        repo_root=REPO_ROOT,
        run_config=run_config,
        items=load_jsonl(scoring_inputs_path if scoring_inputs_path.exists() else run_dir / "compiled_inputs.jsonl"),
        predictions=load_jsonl(scoring_predictions_path if scoring_predictions_path.exists() else prediction_path)
        if (scoring_predictions_path.exists() or prediction_path.exists()) else None,
        metrics=json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None,
        loader=loader,
        prompt_template=prompt_for_run_config(REPO_ROOT, run_config),
        source_by_qa=dynamic_source_by_qa,
    )
    if run_config.get("schema_version") == "2.0":
        if not prediction_path.is_file():
            errors.append("managed run is missing predictions.jsonl")
        if not metrics_path.is_file():
            errors.append("managed run is missing metrics.json")
    if not errors:
        artifacts = {}
        for name in (
            "run_manifest.json", "run_config.yaml", "compiled_inputs.jsonl", "predictions.jsonl",
            "metrics.json", "scoring_inputs.jsonl", "scoring_predictions.jsonl",
            "p4_gate_exclusions.jsonl", "conditioned_context_audit.jsonl",
            "anchor_inputs.jsonl", "p3_gate_outcomes.jsonl",
        ):
            path = run_dir / name
            if path.is_file():
                artifacts[name] = sha256_file(path)
        _write_json(
            audit_report_path,
            {
                "schema_version": "uteval.audit_report.v1",
                "run_id": str(run_config["run_id"]),
                "status": "passed",
                "audited_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "artifact_digests": artifacts,
            },
        )
    print(f"errors={len(errors)}")
    for error in errors[:50]:
        print(error)
    return 1 if errors else 0


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
