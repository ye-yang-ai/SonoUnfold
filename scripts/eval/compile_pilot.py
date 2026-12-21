"""Compile a no-gold pilot manifest into frozen EvalItem records."""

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

from usvqa.eval.config import build_run_config, load_yaml_object, write_run_config  # noqa: E402
from usvqa.closed.selection import ordered_selection_qa_ids  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.runtime.benchmark_loader import BenchmarkLoader  # noqa: E402
from usvqa.release.runtime import TestReleaseInputCompiler, TestReleaseLoader  # noqa: E402
from usvqa.runtime.input_compiler import InputCompiler  # noqa: E402
from usvqa.runtime.hashing import canonical_digest  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile a UTEval 1.5 pilot or self-contained test release.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval/legacy/pilots/usvqa_v1_4_test_release.yaml"),
    )
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help="Bind compilation to a closed reusable selection manifest.",
    )
    parser.add_argument(
        "--protocol",
        action="append",
        choices=("P1", "P2", "P3", "P4"),
        dest="protocols",
        help="Limit a bound selection to a protocol; repeat to select several.",
    )
    parser.add_argument(
        "--selection-scope",
        choices=("candidate", "full"),
        default="candidate",
        help="Compile the candidate prefix or its candidate-first full extension.",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--prompt-config", type=Path, default=None)
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Override the pilot video limit for a small compile smoke test.",
    )
    parser.add_argument(
        "--release-root",
        type=Path,
        default=None,
        help="Use a self-contained test release instead of internal benchmark manifests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_id = args.run_id or f"iugc-test-smoke-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    output_dir = args.output_dir or Path("outputs") / "runs" / run_id
    output_dir = output_dir if output_dir.is_absolute() else REPO_ROOT / output_dir
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    if output_dir.exists():
        raise FileExistsError(f"Run directory already exists: {output_dir}")
    pilot = load_yaml_object(config_path)
    prompt_config_path = args.prompt_config or Path(str(pilot["prompt_config"]))
    prompt_config_path = (
        prompt_config_path
        if prompt_config_path.is_absolute()
        else REPO_ROOT / prompt_config_path
    )
    prompt_config = load_yaml_object(prompt_config_path)
    configured_release = args.release_root or pilot.get("release_root")
    release_root = None
    if configured_release is not None:
        release_root = Path(configured_release)
        release_root = release_root if release_root.is_absolute() else REPO_ROOT / release_root
        loader = TestReleaseLoader(
            REPO_ROOT,
            release_root,
            language=str(prompt_config["language"]),
            include_gold=str(prompt_config.get("reasoning_mode")) == "gold_conditioned",
        )
        release_root = loader.release_root
    else:
        loader = BenchmarkLoader(
            REPO_ROOT,
            benchmark_version=str(pilot.get("benchmark_version", "1.5")),
            language=str(prompt_config["language"]),
        )
    run_config, pilot, prompt_template = build_run_config(
        repo_root=REPO_ROOT,
        run_id=run_id,
        output_dir=output_dir,
        pilot_path=config_path,
        loader=loader,
        model_config_path=args.model_config,
        prompt_config_path=args.prompt_config,
        release_root=release_root,
    )
    selection = pilot["selection"]
    selected_qa_ids: list[str] | None = None
    if args.selection_manifest is not None:
        if release_root is None:
            raise ValueError("A reusable selection manifest requires a self-contained release")
        manifest_path = (
            args.selection_manifest
            if args.selection_manifest.is_absolute()
            else REPO_ROOT / args.selection_manifest
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Selection manifest must be a JSON object")
        release_manifest = json.loads((release_root / "release.json").read_text(encoding="utf-8"))
        if manifest.get("release_fingerprint") != release_manifest.get("release_fingerprint"):
            raise ValueError("Selection manifest release fingerprint differs from the release")
        protocols = list(args.protocols or selection["protocols"])
        if len(protocols) != 1:
            raise ValueError(
                "Reusable candidate/full compilation requires exactly one protocol "
                "so the candidate remains a strict resume prefix"
            )
        unsupported = set(protocols) - set(selection["protocols"])
        if unsupported:
            raise ValueError(f"Pilot does not permit selected protocols: {sorted(unsupported)}")
        selected_qa_ids = ordered_selection_qa_ids(
            manifest, protocols=protocols, scope=args.selection_scope
        )
        run_config["selection"].update(
            {
                "protocols": protocols,
                "selection_manifest": manifest_path.relative_to(REPO_ROOT).as_posix(),
                "selection_digest": str(manifest["selection_digest"]),
                "qa_ids_digest": canonical_digest(selected_qa_ids),
                "selection_scope": args.selection_scope,
            }
        )
        validate_contract(REPO_ROOT, "run_config", run_config)
    max_videos = args.max_videos if args.max_videos is not None else selection.get("max_videos")
    records = loader.select_records(
        datasets=selection["datasets"],
        splits=selection["splits"],
        protocols=run_config["selection"]["protocols"],
        stages=selection["stages"],
        video_ids=selection.get("video_ids"),
        max_videos=max_videos,
        response_types=selection.get(
            "response_types", ("single_choice", "numeric_interval")
        ),
    )
    if selected_qa_ids is not None:
        by_qa_id = {record.qa_id: record for record in records}
        missing = [qa_id for qa_id in selected_qa_ids if qa_id not in by_qa_id]
        if missing:
            raise ValueError(f"Selection QA IDs are unavailable under pilot filters: {missing[:5]}")
        records = [by_qa_id[qa_id] for qa_id in selected_qa_ids]
    if not records:
        raise ValueError("Pilot selection produced no QA records")
    compiler = (
        TestReleaseInputCompiler(
            repo_root=REPO_ROOT,
            release_root=release_root,
            run_config=run_config,
            prompt_template=prompt_template,
        )
        if release_root is not None
        else InputCompiler(repo_root=REPO_ROOT, run_config=run_config, prompt_template=prompt_template)
    )
    items = compiler.compile_records(records)
    output_dir.mkdir(parents=True)
    write_run_config(output_dir / "run_config.yaml", run_config)
    write_jsonl(output_dir / "compiled_inputs.jsonl", items)
    if run_config["prompt"]["reasoning_mode"] != "direct":
        write_jsonl(output_dir / "compiled_inputs.base.jsonl", items)
    print(f"run_id={run_id}")
    print(f"records={len(items)}")
    print(f"output_dir={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
