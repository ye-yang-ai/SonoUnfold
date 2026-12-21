"""Keep every dataset QA template registry in canonical P/S/W order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs" / "datasets"
PROTOCOL_RANK = {f"P{index}": index for index in range(1, 5)}
SKILL_RANK = {f"S{index}": index for index in range(1, 6)}
FORECAST_RANK = {f"W{index}": index for index in range(1, 4)}


def template_sort_key(template: dict[str, Any]) -> tuple[int, int]:
    protocol = str(template.get("protocol", ""))
    protocol_rank = PROTOCOL_RANK.get(protocol, 99)
    if protocol == "P4":
        stage_rank = FORECAST_RANK.get(str(template.get("forecast_step", "")), 99)
    else:
        stage_rank = SKILL_RANK.get(str(template.get("skill", "")), 99)
    return protocol_rank, stage_rank


def ordered_templates(document: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(document.get("templates", []), key=template_sort_key)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report out-of-order registries without modifying them.",
    )
    args = parser.parse_args()

    changed: list[Path] = []
    for path in sorted(CONFIG_ROOT.glob("*/qa_templates.json")):
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        original = document.get("templates", [])
        ordered = ordered_templates(document)
        if original == ordered:
            print(f"ordered  {path.relative_to(ROOT)}")
            continue

        changed.append(path)
        if args.check:
            print(f"UNORDERED {path.relative_to(ROOT)}")
            continue

        document["templates"] = ordered
        path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"sorted   {path.relative_to(ROOT)}")

    if args.check and changed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
