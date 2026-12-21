from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts/datasets/thyroid_cine_clip/build_area_gold.py"
SPEC = importlib.util.spec_from_file_location("thyroid_area_gold", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_phase_gold_uses_maximum_frame_and_skips_cross_phase_near_ties() -> None:
    assert MODULE.phase_gold([20, 10, 50, 80, 30, 10]) == ("B", None, 3)
    assert MODULE.phase_gold([100, 5, 97, 3, 2, 1]) == (None, "cross_phase_peak_margin_under_5pct", 0)
    assert MODULE.phase_gold([0, 0, 0]) == (None, "missing_or_empty_mask", None)


def test_comparison_gold_uses_disjoint_labels_and_ambiguity_bands() -> None:
    assert MODULE.comparison_gold(125, 100) == ("A", None)
    assert MODULE.comparison_gold(75, 100) == ("C", None)
    assert MODULE.comparison_gold(100, 100) == ("B", None)
    assert MODULE.comparison_gold(120, 100) == (None, "area_ratio_in_ambiguity_band")
    assert MODULE.comparison_gold(0, 100) == (None, "missing_or_empty_mask")
