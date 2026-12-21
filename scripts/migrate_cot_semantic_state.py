#!/usr/bin/env python3
"""Upgrade generated v1.4 QA rows to the semantic-state CoT contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.qa.chains import assign_stage_bundle_dependencies  # noqa: E402


QA_NAMES = ("qa.", "p1_p2_p4_qa.", "p3_qa.")


def _projection_registry(root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted((root / "configs/datasets").glob("*/qa_templates.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        dataset = str(document["dataset"])
        for template in document["templates"]:
            cot = template.get("cot") or {}
            if bool(cot.get("propagate_answer", False)):
                result[(dataset, str(template["template_id"]))] = cot["state_projection"]
    return result


def _paths(root: Path) -> list[Path]:
    release = root / "data/annotations/benchmark_v1.4"
    return sorted(
        path
        for path in release.rglob("*.jsonl")
        if "_build_artifacts" not in path.parts
        and path.name.startswith(QA_NAMES)
        and path.stat().st_size > 0
    )


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _render(rows: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    )


def migrate(
    path: Path,
    *,
    root: Path,
    registry: dict[tuple[str, str], dict[str, Any]],
    write: bool,
) -> bool:
    rows = _read(path)
    original = _render(rows)
    rows = [
        row
        for row in rows
        if not (
            row.get("protocol") == "P1"
            and ((row.get("cot") or {}).get("stage") or row.get("skill")) == "S5"
        )
    ]
    for row in rows:
        cot = dict(row.get("cot") or {})
        if not bool(cot.get("propagate_answer", False)):
            continue
        dataset = str(row.get("dataset_id") or path.parent.name)
        key = (dataset, str(row["template_id"]))
        if key not in registry:
            key = (dataset, str(cot.get("output_key")))
        try:
            projection = registry[key]
        except KeyError as error:
            raise ValueError(f"No semantic projection for {key}: {path}") from error
        cot["state_projection"] = projection
        row["cot"] = cot
    assign_stage_bundle_dependencies(rows)
    updated = _render(rows)
    changed = updated != original
    if changed and write:
        temporary = path.with_suffix(path.suffix + ".semantic-state.tmp")
        temporary.write_text(updated, encoding="utf-8")
        temporary.replace(path)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    registry = _projection_registry(root)
    paths = _paths(root)
    changed = [
        path for path in paths if migrate(path, root=root, registry=registry, write=args.write)
    ]
    print(
        json.dumps(
            {
                "projection_count": len(registry),
                "files_checked": len(paths),
                "files_changed": len(changed),
                "write": args.write,
            },
            ensure_ascii=False,
        )
    )
    if changed and not args.write:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
