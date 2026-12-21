from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_validate_evidence():
    script_dir = REPO_ROOT / "scripts/datasets/covidx_us"
    spec = importlib.util.spec_from_file_location("covidx_us_validate_evidence", script_dir / "validate_evidence.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    previous_common = sys.modules.pop("common", None)
    sys.path.insert(0, str(script_dir))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(script_dir))
        sys.modules.pop("common", None)
        if previous_common is not None:
            sys.modules["common"] = previous_common
    return module


def test_v1_5_cardiac_row_is_excluded() -> None:
    module = _load_validate_evidence()
    workbook = REPO_ROOT / module.EXCEL_SOURCE
    source_ids, excluded_ids = module._excel_selection(workbook)

    assert len(source_ids) == 173
    assert excluded_ids == {"84_butterfly_covid"}
    assert source_ids - excluded_ids
