"""Prepare and run a frozen P3 suite for registered local models."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import load_yaml_object  # noqa: E402
from usvqa.runtime.p3_loader import P3BenchmarkLoader  # noqa: E402


DEFAULT_SUITE = Path("configs/eval/legacy/pilots/p3_full_928_local_models.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-config", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--phase", choices=("all", "gate", "s-chain"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--write-selection", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    suite_path = _repo_path(args.suite_config)
    suite = load_yaml_object(suite_path)
    _validate_suite(suite)
    models = _load_models(suite, args.models)
    selection_path, rows = _selection(suite, persist=not args.dry_run or args.write_selection)
    print(
        f"selected_instances={len(rows)} models={len(models)} phase={args.phase} "
        f"dataset_counts={dict(sorted(Counter(row['dataset'] for row in rows).items()))} "
        f"split_counts={dict(sorted(Counter(row['split'] for row in rows).items()))}",
        flush=True,
    )
    for index, model in enumerate(models, 1):
        prefix = str(suite["run_prefix_template"]).format(slug=model["slug"])
        print(
            f"[{index}/{len(models)}] model={model['slug']} gpu_count={model['gpu_count']} "
            f"checkpoint={model['checkpoint_path']} run_prefix={prefix}",
            flush=True,
        )
        if args.dry_run:
            continue
        _validate_gpu_count(int(model["gpu_count"]))
        environment = dict(os.environ)
        environment.update(
            {
                str(model["credential_env_var"]): str(_repo_path(Path(str(model["checkpoint_path"])))),
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1",
            }
        )
        if args.phase in {"all", "gate"}:
            _run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/eval/run_p3_full_gate_batch.py"),
                    "--selection-path",
                    str(selection_path),
                    "--model-config",
                    str(_repo_path(Path(str(model["model_config"])))),
                    "--run-prefix",
                    prefix,
                    "--report-path",
                    str(_repo_path(Path(str(suite["report_root"]))) / f"{prefix}.gate.json"),
                    "--resume",
                ],
                environment,
            )
        if args.phase in {"all", "s-chain"}:
            s_chain_script = REPO_ROOT / "scripts/eval/run_p3_full_s_chain_batch.py"
            if not s_chain_script.is_file():
                raise FileNotFoundError(
                    "The cross-dataset S-chain runner is not installed yet; run the gate phase only"
                )
            _run(
                [
                    sys.executable,
                    str(s_chain_script),
                    "--selection-path",
                    str(selection_path),
                    "--gate-run-prefix",
                    prefix,
                    "--model-config",
                    str(_repo_path(Path(str(model["model_config"])))),
                    "--expected-count",
                    str(suite["expected_count"]),
                    "--resume",
                ],
                environment,
            )
    return 0


def _validate_suite(suite: dict[str, Any]) -> None:
    if suite.get("schema_version") != "p3_full_local_suite.v1":
        raise ValueError("Unsupported full P3 suite schema")
    required = {
        "benchmark_version",
        "language",
        "datasets",
        "splits",
        "expected_count",
        "selection_path",
        "report_root",
        "gate_prompts",
        "execution_tracks",
        "reasoning_modes",
        "model_registry",
        "run_prefix_template",
    }
    missing = sorted(required - suite.keys())
    if missing:
        raise ValueError(f"Full P3 suite is missing fields: {missing}")
    if int(suite["expected_count"]) <= 0:
        raise ValueError("P3 suite expected_count must be positive")
    if suite["execution_tracks"] != ["model_triggered", "gold_triggered"]:
        raise ValueError("Full P3 suite must contain both execution tracks")


def _load_models(suite: dict[str, Any], requested: list[str] | None) -> list[dict[str, Any]]:
    registry = load_yaml_object(_repo_path(Path(str(suite["model_registry"]))))
    models = registry.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("P3 model registry has no models")
    if requested:
        requested = list(dict.fromkeys(requested))
        by_slug = {str(model["slug"]): model for model in models}
        unknown = [slug for slug in requested if slug not in by_slug]
        if unknown:
            raise ValueError(f"Unknown P3 models: {unknown}")
        models = [by_slug[slug] for slug in requested]
    for model in models:
        if not _repo_path(Path(str(model["model_config"]))).is_file():
            raise FileNotFoundError(model["model_config"])
        if not _repo_path(Path(str(model["checkpoint_path"]))).is_dir():
            raise FileNotFoundError(model["checkpoint_path"])
    return models


def _selection(
    suite: dict[str, Any], *, persist: bool
) -> tuple[Path, list[dict[str, Any]]]:
    loader = P3BenchmarkLoader(
        REPO_ROOT,
        benchmark_version=str(suite["benchmark_version"]),
        language=str(suite["language"]),
    )
    dataset_set = set(map(str, suite["datasets"]))
    split_set = set(map(str, suite["splits"]))
    prompt_by_policy = {str(key): str(value) for key, value in suite["gate_prompts"].items()}
    sources = [
        source
        for source in loader.iter_instances(dataset_set)
        if source.split in split_set
    ]
    sources.sort(key=lambda source: (source.dataset, source.video_id, source.instance_id))
    if len(sources) != int(suite["expected_count"]):
        raise ValueError(f"Full P3 registry count drifted: {len(sources)} != {suite['expected_count']}")
    unknown = sorted({str(source.data["trigger_policy_id"]) for source in sources} - set(prompt_by_policy))
    if unknown:
        raise ValueError(f"P3 gate prompts are missing policies: {unknown}")
    rows = [
        {
            "dataset": source.dataset,
            "split": source.split,
            "video_id": source.video_id,
            "p3_instance_id": source.instance_id,
            "trigger_policy_id": str(source.data["trigger_policy_id"]),
            "event_type": str(source.data["event_type"]),
            "prompt_config": prompt_by_policy[str(source.data["trigger_policy_id"])],
        }
        for source in sources
    ]
    document = {
        "schema_version": "p3_full_selection.v1",
        "benchmark_version": str(suite["benchmark_version"]),
        "language": str(suite["language"]),
        "datasets": sorted(dataset_set),
        "splits": sorted(split_set),
        "selection_policy": "all_formal_p3_registry_instances",
        "p3_instance_source_digest": loader.source_digest(),
        "instance_count": len(rows),
        "instances": rows,
    }
    path = _repo_path(Path(str(suite["selection_path"])))
    if path.exists():
        if _read_object(path) != document:
            raise ValueError(f"Frozen full P3 selection has drifted: {path}")
    elif persist:
        _write_json(path, document)
    return path, rows


def _validate_gpu_count(required: int) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        raise ValueError("CUDA_VISIBLE_DEVICES must be set explicitly")
    devices = [value.strip() for value in visible.split(",") if value.strip()]
    if len(devices) != required:
        raise ValueError(f"Model requires {required} visible GPU(s), got {devices}")


def _run(command: list[str], environment: dict[str, str]) -> None:
    print(f"command={' '.join(command)}", flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)


def _repo_path(path: Path) -> Path:
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
