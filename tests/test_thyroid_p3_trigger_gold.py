from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts/datasets/thyroid_cine_clip/build_p3_trigger_gold.py"
SPEC = importlib.util.spec_from_file_location("thyroid_p3_trigger_gold", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_build_creates_one_high_area_onset_instance_per_video() -> None:
    rows = MODULE.build(Path(__file__).parents[1])
    assert len(rows) == 192
    assert len({row["video_id"] for row in rows}) == 192
    assert all(row["trigger_policy_id"] == MODULE.POLICY_ID for row in rows)
    assert all(row["gold_event"]["gold_before_confirmation"] == "No" for row in rows)
    assert all(row["gold_event"]["gold_at_confirmation"] == "Yes" for row in rows)

    annot_1 = next(row for row in rows if row["video_id"] == "thyroid_cine_clip__annot_1")
    assert annot_1["gold_event"]["confirmation_frame"] <= 24
    assert annot_1["gold_event"]["valid_detection_window"]["start_frame"] == annot_1["gold_event"]["confirmation_frame"]
    assert annot_1["gold_derivation"]["threshold_numerator"] == 9
    assert annot_1["gold_derivation"]["threshold_denominator"] == 10


def test_gate_asks_for_current_high_information_interval() -> None:
    import json

    root = Path(__file__).parents[1]
    registry = json.loads(
        (root / "configs/benchmark_v1.4/trigger_policies_v2.json").read_text(encoding="utf-8")
    )
    policy = next(
        row for row in registry["p3_dataset_policies"]["thyroid_cine_clip"]
        if row["policy_id"] == MODULE.POLICY_ID
    )
    assert "当前最新帧" in policy["event_gate"]["question"]["zh"]
    assert policy["selection_rule"]["area_ratio_numerator"] == 9
    assert policy["selection_rule"]["area_ratio_denominator"] == 10
