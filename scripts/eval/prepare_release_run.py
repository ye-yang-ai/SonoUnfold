"""Compile one manifest-owned P1, P2, or P4 release run."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import build_release_run_config, write_run_config  # noqa: E402
from usvqa.eval.anchors import gold_anchor_metadata, load_direct_anchor  # noqa: E402
from usvqa.eval.config_layout import load_model_profile, load_suite_config  # noqa: E402
from usvqa.eval.experiment import register_prepared_run  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.release.runtime import ReleaseInputCompiler, ReleaseLoader  # noqa: E402
from usvqa.runtime.benchmark_loader import is_chain_anchor_record  # noqa: E402
from usvqa.runtime.hashing import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--protocol", choices=("P1", "P2", "P4"), required=True)
    parser.add_argument(
        "--reasoning-mode",
        choices=("direct", "model_conditioned", "gold_conditioned"),
        required=True,
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument(
        "--direct-anchor-run-dir",
        type=Path,
        help="Completed Direct run whose chain roots seed Model-conditioned execution.",
    )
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
    _, model_profile, _ = load_model_profile(REPO_ROOT, model_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if args.reasoning_mode == "model_conditioned" and args.direct_anchor_run_dir is None:
        raise ValueError("Model-conditioned preparation requires --direct-anchor-run-dir")
    if args.reasoning_mode != "model_conditioned" and args.direct_anchor_run_dir is not None:
        raise ValueError("A Direct anchor may be supplied only for Model-conditioned runs")
    allowed_statuses = tuple(suite["release_policy"]["allowed_statuses"])
    loader = ReleaseLoader(
        REPO_ROOT,
        release_root,
        language="en",
        include_gold=args.reasoning_mode == "gold_conditioned",
        allowed_statuses=allowed_statuses,
    )
    source_by_qa = loader.records_by_qa_id(selection["datasets"])
    anchor = None
    if args.direct_anchor_run_dir is not None:
        anchor = load_direct_anchor(
            repo_root=REPO_ROOT,
            run_dir=_repo_path(args.direct_anchor_run_dir),
            protocol=args.protocol,
            model_profile_digest=sha256_file(model_path),
            selection_digest=str(selection["selection_digest"]),
            source_by_qa=source_by_qa,
            expected_identity=_expected_identity(loader.manifest, selection),
            expected_input_policy=dict(suite["runtime"]["input_policy"]),
            expected_language="en",
        )
    experiment_root = REPO_ROOT / str(suite["output"]["root"]) / args.experiment_id
    run_dir = (
        experiment_root
        / "runs"
        / str(model_profile["model_id"])
        / args.protocol
        / args.reasoning_mode
        / f"attempt-{args.attempt:02d}"
    )
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_id = (
        f"{args.experiment_id}__{model_profile['model_id']}__"
        f"{args.protocol.lower()}__{args.reasoning_mode}__a{args.attempt:02d}"
    )
    run_config, _, prompt, qa_ids = build_release_run_config(
        repo_root=REPO_ROOT,
        run_id=run_id,
        output_dir=run_dir,
        suite_path=suite_path,
        release_loader=loader,
        selection_manifest_path=selection_path,
        model_config_path=model_path,
        protocol=args.protocol,
        reasoning_mode=args.reasoning_mode,
        direct_anchor=anchor.metadata if anchor is not None else None,
        eligible_chain_ids=(
            set(anchor.eligible_chain_ids)
            if anchor is not None and args.protocol == "P4"
            else None
        ),
    )
    selected = set(qa_ids)
    records = [
        row
        for row in loader.select_records(
            datasets=run_config["selection"]["datasets"],
            splits=["test"],
            protocols=[args.protocol],
            stages=run_config["selection"]["stages"],
            response_types=run_config["selection"]["response_types"],
        )
        if row.qa_id in selected
    ]
    if [row.qa_id for row in records] != qa_ids:
        raise ValueError("Compiled release records differ from frozen selection order")
    compiler = ReleaseInputCompiler(
        repo_root=REPO_ROOT,
        release_root=release_root,
        run_config=run_config,
        prompt_template=prompt,
        verified_manifest=loader.manifest,
    )
    items = compiler.compile_records(records)
    anchor_items = []
    if args.reasoning_mode == "gold_conditioned":
        downstream_chains = {str(row.data["chain_id"]) for row in records}
        all_selected = set(str(value) for value in selection["qa_ids"])
        anchor_records = [
            row
            for row in loader.select_records(
                datasets=run_config["selection"]["datasets"],
                splits=["test"],
                protocols=[args.protocol],
                stages=run_config["selection"]["stages"],
                response_types=run_config["selection"]["response_types"],
            )
            if row.qa_id in all_selected
            and is_chain_anchor_record(row.data)
            and str(row.data["chain_id"]) in downstream_chains
        ]
        anchor_items = compiler.compile_records(anchor_records)
    run_dir.mkdir(parents=True)
    write_run_config(run_dir / "run_config.yaml", run_config)
    write_jsonl(run_dir / "compiled_inputs.jsonl", items)
    if args.reasoning_mode != "direct" or args.protocol == "P4":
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
            "protocol": args.protocol,
            "reasoning_mode": args.reasoning_mode,
            "model_profile": run_config["model"]["profile_path"],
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
        protocol=args.protocol,
        reasoning_mode=args.reasoning_mode,
    )
    print(f"run_id={run_id}")
    print(f"items={len(items)}")
    print(f"run_dir={run_dir.relative_to(REPO_ROOT).as_posix()}")
    return 0


def _repo_path(path: Path) -> Path:
    resolved = (path if path.is_absolute() else REPO_ROOT / path).resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"Path must stay below the repository: {resolved}")
    return resolved


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _expected_identity(release: dict, selection: dict) -> dict:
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
