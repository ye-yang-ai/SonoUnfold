"""Run IUGC P3 Direct and CoT at the model's first-Yes frame."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.maternal_fetal_iugc2024.p3_runtime import (  # noqa: E402
    DEFAULT_MODEL_CONFIG,
    resolve_iugc_p3_query_frame,
    run_iugc_p3_s_chain_modes,
)
from usvqa.eval.config import load_yaml_object  # noqa: E402
from usvqa.models.providers.local_transformers import LocalTransformersAdapter  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader  # noqa: E402


ALL_MODES = ("direct", "model_conditioned", "gold_conditioned")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-run-dir", type=Path, required=True)
    parser.add_argument(
        "--execution-track",
        choices=("model_triggered",),
        default="model_triggered",
    )
    parser.add_argument("--reasoning-mode", action="append", choices=ALL_MODES, dest="modes")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gate_run_dir = (
        args.gate_run_dir if args.gate_run_dir.is_absolute() else REPO_ROOT / args.gate_run_dir
    ).resolve()
    manifest = _read_object(gate_run_dir / "run_manifest.json")
    gate_result = _read_single_jsonl(gate_run_dir / "gate_results.jsonl")
    video_id = str(manifest["video_id"])
    language = str(manifest.get("language", "zh"))
    loader = P3BenchmarkLoader(REPO_ROOT, language=language)
    instances = loader.select_instances(
        datasets=["maternal_fetal_iugc2024"],
        splits=[str(manifest["split"])],
        video_ids=[video_id],
    )
    if len(instances) != 1:
        raise ValueError(f"Expected one IUGC P3 instance for {video_id}, found {len(instances)}")
    source = instances[0]
    query_frame = resolve_iugc_p3_query_frame(
        source,
        execution_track=args.execution_track,
        gate_result=gate_result,
    )
    output_root = args.output_root or gate_run_dir / "s_chain" / args.execution_track
    output_root = output_root if output_root.is_absolute() else REPO_ROOT / output_root
    if output_root.exists():
        raise FileExistsError(f"P3 S-chain output already exists: {output_root}")
    if query_frame is None:
        output_root.mkdir(parents=True)
        (output_root / "run_summary.json").write_text(
            json.dumps(
                {
                    "format_version": "iugc_p3_s_chain_modes.v1",
                    "p3_instance_id": source.instance_id,
                    "execution_track": args.execution_track,
                    "query_frame": None,
                    "status": "skipped_no_model_trigger",
                    "modes": {},
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("status=skipped_no_model_trigger")
        print(f"output_root={output_root}")
        return 0

    model_path = args.model_config if args.model_config.is_absolute() else REPO_ROOT / args.model_config
    model_config = load_yaml_object(model_path)
    if (
        manifest.get("provider") != model_config.get("provider")
        or manifest.get("model") != model_config.get("name")
    ):
        raise ValueError("S-chain model config differs from the gate run model")
    print("Loading the local model for P3 S-chain modes.", flush=True)
    adapter = LocalTransformersAdapter(repo_root=REPO_ROOT, model_config=model_config)
    summary = run_iugc_p3_s_chain_modes(
        repo_root=REPO_ROOT,
        output_root=output_root,
        source=source,
        execution_track=args.execution_track,
        query_frame=query_frame,
        adapter=adapter,
        model_config_path=model_path,
        reasoning_modes=tuple(args.modes or ALL_MODES),
        run_id_prefix=str(manifest["run_id"]),
        language=language,
    )
    print(f"query_frame={query_frame}")
    print(f"materialized_count={summary['materialized_count']}")
    for mode, result in summary["modes"].items():
        print(
            f"{mode}: predictions={result['prediction_count']} "
            f"failures={result['failure_count']}"
        )
    print(f"output_root={output_root}")
    return 0


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_single_jsonl(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError(f"Expected exactly one JSONL object: {path}")
    return rows[0]


if __name__ == "__main__":
    raise SystemExit(main())
