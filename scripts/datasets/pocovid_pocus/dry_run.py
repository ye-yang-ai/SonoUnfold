"""Run the POCOVID POCUS migration preflight without creating canonical pixels."""

from __future__ import annotations

import json
import sys

from common import DEFAULT_REPO_ROOT, PipelineError
from migrate import run_dry_run


def main() -> int:
    try:
        result = run_dry_run(DEFAULT_REPO_ROOT)
    except PipelineError as exc:
        print(f"POCOVID POCUS dry run failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
