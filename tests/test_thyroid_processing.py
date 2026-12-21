from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "datasets" / "thyroid_cine_clip" / "process.py"
SPEC = importlib.util.spec_from_file_location("thyroid_process", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_parse_name_and_normalize_label() -> None:
    assert MODULE.parse_name("000123_annot-129__frame-7.png") == {
        "export_index": 123,
        "annot_id": "129",
        "source_frame_index": 7,
    }
    fields = MODULE.normalize_label("RT TRANS THYROID SUP-INF")
    assert fields["side"] == "right"
    assert fields["plane"] == "transverse"
    assert fields["sweep_direction"] == "superior_to_inferior"
    fused = MODULE.normalize_label("PREBXRIGHTTHYROIDMIDTRANS")
    assert fused["side"] == "right"
    assert fused["plane"] == "transverse"
    assert fused["region"] == "middle"
    assert MODULE.normalize_label("RIGHT THYROID LONG MEDZLAT")["sweep_direction"] == "medial_to_lateral"


def test_detect_text_bbox_and_clean_image(tmp_path: Path) -> None:
    image = np.zeros((802, 1054, 3), dtype=np.uint8)
    cv2.putText(image, "RT TRANS THYROID", (360, 735), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    source = tmp_path / "source.png"
    clean = tmp_path / "clean.png"
    cv2.imwrite(str(source), image)
    bbox = MODULE.detect_text_bbox(source)
    assert bbox is not None
    MODULE.clean_image(source, clean, bbox)
    result = cv2.imread(str(clean), cv2.IMREAD_GRAYSCALE)
    assert result is not None
    assert result.shape == (802, 1054)
    left, top, right, bottom = bbox
    assert int(result[top:bottom, left:right].max()) == 0


def test_multiline_label_expands_bbox() -> None:
    bbox = (200, 600, 600, 640)
    assert MODULE.expand_bbox_for_multiline_label(bbox, "PRE BX RIGHT THYROID MID TRANS")[1] == 560
    assert MODULE.expand_bbox_for_multiline_label(bbox, "RIGHT THYROID TRANS INF R4")[3] == 695
