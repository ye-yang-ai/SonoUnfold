#!/usr/bin/env python3
"""Build the frozen video-disjoint public/holdout test partition."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.test_partition import build_test_partition, write_test_partition  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the access-controlled partition config.",
    )
    args = parser.parse_args()
    config_path = _resolve_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Partition config must be a YAML object")
    validate_contract(REPO_ROOT, "test_partition_config", config)
    release_root = _resolve_path(Path(str(config["release_root"])))
    output_root = _resolve_path(Path(str(config["output_root"])))
    artifacts = build_test_partition(
        repo_root=REPO_ROOT,
        release_root=release_root,
        config=config,
    )
    write_test_partition(output_root, artifacts)
    audit = artifacts["audit"]
    print(f"partition={_display_path(output_root)}")
    print(f"partition_digest={artifacts['partition']['partition_digest']}")
    print(f"counts={audit['counts']}")
    return 0


def _resolve_path(path: Path) -> Path:
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
