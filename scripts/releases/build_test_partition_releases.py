#!/usr/bin/env python3
"""Build test-public and, with an external manifest, private holdout packages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.release.subset_builder import (  # noqa: E402
    audit_test_subset_release_pair,
    build_test_subset_release,
    plan_test_subset_release,
)


ROLE_OUTPUTS = {
    "public": "uteval_v1.5_test_public",
    "holdout": "uteval_v1.5_test_holdout_private",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent-root",
        type=Path,
        default=Path("data/releases/uteval_v1.5_test"),
    )
    parser.add_argument(
        "--public-selection",
        type=Path,
        default=Path(
            "data/selections/test_public_holdout_v1/public.selection.json"
        ),
    )
    parser.add_argument(
        "--holdout-selection",
        type=Path,
        help="Access-controlled holdout selection outside the public repository.",
    )
    parser.add_argument(
        "--role", choices=("both", "public", "holdout"), default="public"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    parent_root = _resolve_path(args.parent_root)
    if args.audit_only:
        audit = audit_test_subset_release_pair(
            parent_root=parent_root,
            public_root=REPO_ROOT / "data/releases/uteval_v1.5_test_public",
            holdout_root=REPO_ROOT / "data/releases/uteval_v1.5_test_holdout_private",
        )
        print(json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    roles = ("public", "holdout") if args.role == "both" else (args.role,)
    selection_paths = {"public": _resolve_path(args.public_selection)}
    if args.holdout_selection is not None:
        selection_paths["holdout"] = _resolve_path(args.holdout_selection)
    if "holdout" in roles and "holdout" not in selection_paths:
        raise ValueError(
            "--holdout-selection is required for --role holdout or --role both"
        )
    results = []
    for role in roles:
        selection_path = selection_paths[role]
        output_name = ROLE_OUTPUTS[role]
        output_root = REPO_ROOT / "data/releases" / output_name
        if args.dry_run:
            result = plan_test_subset_release(
                parent_root=parent_root,
                selection_path=selection_path,
                role=role,
            )
            result["output_root"] = str(output_root)
        else:
            manifest = build_test_subset_release(
                repo_root=REPO_ROOT,
                parent_root=parent_root,
                selection_path=selection_path,
                output_root=output_root,
                role=role,
                replace=args.replace,
            )
            result = {
                "role": role,
                "output_root": str(output_root),
                "release_id": manifest["release_id"],
                "counts": manifest["counts"],
                "release_fingerprint": manifest["release_fingerprint"],
                "data_release_digest": manifest["data_release_digest"],
            }
        results.append(result)
    output: dict[str, object] = {"releases": results}
    if roles == ("public", "holdout") and not args.dry_run:
        output["pair_audit"] = audit_test_subset_release_pair(
            parent_root=parent_root,
            public_root=REPO_ROOT / "data/releases/uteval_v1.5_test_public",
            holdout_root=REPO_ROOT / "data/releases/uteval_v1.5_test_holdout_private",
        )
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def _resolve_path(value: Path) -> Path:
    return (value if value.is_absolute() else REPO_ROOT / value).resolve()


if __name__ == "__main__":
    raise SystemExit(main())
