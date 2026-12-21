from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_ROOT = Path(__file__).parents[1] / "scripts" / "datasets" / "pocovid_pocus"
sys.path.insert(0, str(SCRIPT_ROOT))

from common import resolve_pulselab_media_path, slug  # noqa: E402
from migrate import _fraction  # noqa: E402


def test_slug_and_fraction_are_stable() -> None:
    assert slug("Cov-Atlas-+(43)") == "cov_atlas_43"
    assert slug("Vir_or_Pneu prospective file4") == "vir_or_pneu_prospective_file4"
    assert _fraction("30000/1001") == 30000 / 1001
    assert _fraction("0/0") is None


def test_resolve_video_pulselab_record() -> None:
    row = {
        "original_media_path": "pocus_videos/convex/Cov_Example.mp4",
        "frame_index": "42",
        "pulse_prefix": "Cov_001",
        "mat_path": "pulselab/Cov_001.mp4_fr42.mat",
    }
    assert resolve_pulselab_media_path(row, {}) == (
        "pocus_videos/convex/Cov_Example.mp4",
        42,
        "Cov_001",
    )


def test_repair_static_pulselab_record_from_prefix_table() -> None:
    row = {
        "original_media_path": "",
        "frame_index": "-1",
        "pulse_prefix": "",
        "mat_path": "PulseLab-COVID19/B-line/Cov_364.mat",
    }
    prefix_rows = {
        "Cov_364": {
            "original_media_path": "pocus_images/convex/Cov_Oliviera_2020_Fig5A.jpg"
        }
    }
    assert resolve_pulselab_media_path(row, prefix_rows) == (
        "pocus_images/convex/Cov_Oliviera_2020_Fig5A.jpg",
        0,
        "Cov_364",
    )
