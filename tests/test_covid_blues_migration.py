from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT_ROOT = Path(__file__).parents[1] / "scripts" / "datasets" / "covid_blues"
SPEC = importlib.util.spec_from_file_location("covid_blues_common", SCRIPT_ROOT / "common.py")
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_slug_preserves_repeat_suffix_and_normalizes_case() -> None:
    assert MODULE.slug("patient_15_L2_2") == "patient_15_l2_2"
    assert MODULE.slug("Patient 1 R1") == "patient_1_r1"


def test_canonical_source_constants() -> None:
    assert MODULE.DATASET_ID == "covid_blues"
    assert MODULE.SOURCE_ROOT.as_posix() == "Ultrasound video dataset/COVID-BLUES"
