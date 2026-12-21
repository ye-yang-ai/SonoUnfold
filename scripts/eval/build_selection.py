"""Build one immutable test.en selection from a verified UTEval release."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config_layout import load_suite_config  # noqa: E402
from usvqa.eval.selection import (  # noqa: E402
    build_selection_manifest,
    write_selection_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    suite_path = _repo_path(args.suite)
    release_root = _repo_path(args.release_root)
    suite = load_suite_config(REPO_ROOT, suite_path)
    manifest = build_selection_manifest(
        repo_root=REPO_ROOT,
        release_root=release_root,
        suite=suite,
    )
    output = args.output
    if output is None:
        output = (
            Path("data/selections")
            / str(suite["suite_id"])
            / "en_test"
            / str(manifest["selection_digest"])
            / "selection.json"
        )
    output = _repo_path(output)
    if not output.is_relative_to(REPO_ROOT / "data/selections"):
        raise ValueError("Frozen selection must be written below data/selections")
    write_selection_manifest(output, manifest)
    print(f"selection={output.relative_to(REPO_ROOT).as_posix()}")
    print(f"selection_digest={manifest['selection_digest']}")
    print(f"counts={manifest['counts']}")
    return 0


def _repo_path(path: Path) -> Path:
    resolved = (path if path.is_absolute() else REPO_ROOT / path).resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"Path must stay below the repository: {resolved}")
    return resolved


if __name__ == "__main__":
    raise SystemExit(main())
