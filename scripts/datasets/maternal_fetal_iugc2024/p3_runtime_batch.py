"""Run several IUGC P3 streams while loading one local model only once."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.maternal_fetal_iugc2024.p3_runtime import (  # noqa: E402
    DEFAULT_GATE_PROMPT_CONFIG,
    DEFAULT_MODEL_CONFIG,
    run_iugc_p3_runtime,
)
from usvqa.eval.config import load_yaml_object  # noqa: E402
from usvqa.models.providers.local_transformers import LocalTransformersAdapter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--video-id", action="append", dest="video_ids")
    parser.add_argument(
        "--selection-path",
        type=Path,
        help="JSON selection containing an instances list with video_id fields.",
    )
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--prompt-config", type=Path, default=DEFAULT_GATE_PROMPT_CONFIG)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_ids = list(args.video_ids or [])
    if args.selection_path is not None:
        video_ids.extend(_selection_video_ids(args.selection_path))
    if not video_ids:
        raise ValueError("At least one --video-id or --selection-path is required")
    if len(video_ids) != len(set(video_ids)):
        raise ValueError("--video-id values must be unique")
    run_root = args.run_root if args.run_root.is_absolute() else REPO_ROOT / args.run_root
    planned = [
        (video_id, f"{args.run_prefix}-{_video_slug(video_id)}")
        for video_id in video_ids
    ]
    existing = [run_root / run_id for _, run_id in planned if (run_root / run_id).exists()]
    if existing and not args.resume:
        raise FileExistsError(f"Planned run directories already exist: {existing}")

    model_path = (
        args.model_config
        if args.model_config.is_absolute()
        else REPO_ROOT / args.model_config
    ).resolve()
    model_config = load_yaml_object(model_path)
    if model_config.get("provider") != "local_transformers":
        raise ValueError("IUGC P3 batch runtime requires a local_transformers model config")
    completed: set[Path] = set()
    for video_id, run_id in planned:
        run_dir = run_root / run_id
        if not run_dir.exists():
            continue
        _validate_completed_run(
            run_dir,
            video_id=video_id,
            model_config=model_config,
        )
        completed.add(run_dir)
    pending = [plan for plan in planned if run_root / plan[1] not in completed]
    print(
        f"selected_videos={len(planned)} completed_videos={len(completed)} "
        f"pending_videos={len(pending)}",
        flush=True,
    )
    if not pending:
        return 0
    print("Loading the local model once for the complete video batch.", flush=True)
    adapter = LocalTransformersAdapter(repo_root=REPO_ROOT, model_config=model_config)

    for index, (video_id, run_id) in enumerate(pending, 1):
        run_dir = run_root / run_id
        print(f"[{index}/{len(pending)}] video_id={video_id}", flush=True)
        _, result, traces = run_iugc_p3_runtime(
            repo_root=REPO_ROOT,
            run_dir=run_dir,
            run_id=run_id,
            split=args.split,
            video_id=video_id,
            model_config_path=model_path,
            prompt_config_path=args.prompt_config,
            adapter=adapter,
        )
        print(
            f"[{index}/{len(pending)}] gate_steps={len(traces)} "
            f"predicted_trigger_frame={result['predicted_trigger_frame']} "
            f"stop_reason={result['stop_reason']}",
            flush=True,
        )
    print(f"completed_videos={len(planned)}")
    return 0


def _video_slug(video_id: str) -> str:
    return video_id.rsplit("__", 1)[-1].replace("_", "-")


def _selection_video_ids(path: Path) -> list[str]:
    selection_path = path if path.is_absolute() else REPO_ROOT / path
    document = json.loads(selection_path.read_text(encoding="utf-8"))
    rows = document.get("instances") if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"P3 selection has no instances: {selection_path}")
    video_ids = [str(row["video_id"]) for row in rows]
    if len(video_ids) != len(set(video_ids)):
        raise ValueError(f"P3 selection contains duplicate video IDs: {selection_path}")
    return video_ids


def _validate_completed_run(
    run_dir: Path,
    *,
    video_id: str,
    model_config: dict[str, Any],
) -> None:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    result_rows = [
        json.loads(line)
        for line in (run_dir / "gate_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if manifest.get("status") != "completed" or len(result_rows) != 1:
        raise ValueError(f"Existing gate run is incomplete: {run_dir}")
    if manifest.get("video_id") != video_id:
        raise ValueError(f"Existing gate run belongs to another video: {run_dir}")
    if (
        manifest.get("provider") != model_config.get("provider")
        or manifest.get("model") != model_config.get("name")
    ):
        raise ValueError(f"Existing gate run uses another model: {run_dir}")
    if result_rows[0].get("p3_instance_id") != manifest.get("p3_instance_id"):
        raise ValueError(f"Existing gate result does not match its manifest: {run_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
