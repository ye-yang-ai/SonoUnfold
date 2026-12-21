"""Run one IUGC P3 streaming gate with a local Transformers checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.maternal_fetal_iugc2024.p3_runtime import (  # noqa: E402
    DEFAULT_GATE_PROMPT_CONFIG,
    DEFAULT_MODEL_CONFIG,
    run_iugc_p3_runtime,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--video-id")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--prompt-config", type=Path, default=DEFAULT_GATE_PROMPT_CONFIG)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else REPO_ROOT / args.run_dir
    run_id = args.run_id or run_dir.name
    print("Loading the local model; this can take about a minute.", flush=True)
    source, result, traces = run_iugc_p3_runtime(
        repo_root=REPO_ROOT,
        run_dir=run_dir,
        run_id=run_id,
        split=args.split,
        video_id=args.video_id,
        model_config_path=args.model_config,
        prompt_config_path=args.prompt_config,
    )
    print(f"video_id={source.video_id}")
    print(f"gate_steps={len(traces)}")
    print(f"predicted_trigger_frame={result['predicted_trigger_frame']}")
    print(f"stop_reason={result['stop_reason']}")
    print(f"run_dir={run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
