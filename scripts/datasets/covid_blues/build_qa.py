"""Generate compact rule-derived P1 QA for COVID-BLUeS."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.datasets.covid_blues.qa import DEFAULT_PROFILE_ID, build_covid_blues_qa  # noqa: E402
from usvqa.datasets.lung_p1.cli import run_cli  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(
        run_cli(
            builder=build_covid_blues_qa,
            dataset_id="covid_blues",
            default_profile_id=DEFAULT_PROFILE_ID,
            repo_root_default=REPO_ROOT,
        )
    )
