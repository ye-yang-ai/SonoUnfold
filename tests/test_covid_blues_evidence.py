from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT_ROOT = Path(__file__).parents[1] / "scripts" / "datasets" / "covid_blues"
sys.path.insert(0, str(SCRIPT_ROOT))
COMMON_SPEC = importlib.util.spec_from_file_location("covid_blues_common_evidence", SCRIPT_ROOT / "common.py")
assert COMMON_SPEC and COMMON_SPEC.loader
COMMON = importlib.util.module_from_spec(COMMON_SPEC)
COMMON_SPEC.loader.exec_module(COMMON)

EVIDENCE_SPEC = importlib.util.spec_from_file_location("covid_blues_build_evidence", SCRIPT_ROOT / "build_evidence.py")
assert EVIDENCE_SPEC and EVIDENCE_SPEC.loader
EVIDENCE = importlib.util.module_from_spec(EVIDENCE_SPEC)
sys.path.insert(0, str(SCRIPT_ROOT))
try:
    EVIDENCE_SPEC.loader.exec_module(EVIDENCE)
finally:
    sys.path.remove(str(SCRIPT_ROOT))
    sys.modules.pop("common", None)


def test_clinical_values_drop_empty_and_sentinel_without_decoding_raw_values() -> None:
    values, empty, sentinels = EVIDENCE._clinical_values(
        {
            "patient_id": "62",
            "pat_sex": "0.0",
            "CRP": "-99",
            "Blood_type": "",
            "_record_index": "1",
        }
    )
    assert values == {"patient_id": "62", "pat_sex": "0.0"}
    assert empty == 1
    assert sentinels == 1


def test_numeric_preserves_integer_and_non_numeric_source_values() -> None:
    assert EVIDENCE._numeric("2.0") == 2
    assert EVIDENCE._numeric("2.5") == 2.5
    assert EVIDENCE._numeric("unknown") == "unknown"
