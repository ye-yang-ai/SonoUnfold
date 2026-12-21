from pathlib import Path

import pytest

from usvqa.qa.staging import require_staging_asset_root


def test_staging_asset_root_requires_explicit_path_below_outputs(tmp_path):
    assert require_staging_asset_root(tmp_path, Path("outputs/test/assets")) == Path("outputs/test/assets")
    for candidate in (None, Path("data/annotations/benchmark/assets"), Path("outputs"), Path("../outside")):
        with pytest.raises(ValueError):
            require_staging_asset_root(tmp_path, candidate)
    assert list(tmp_path.iterdir()) == []


def test_qa_generators_reject_missing_asset_root_before_accessing_data(tmp_path):
    from usvqa.datasets.brachial_plexus_us.qa import build_brachial_qa
    from usvqa.datasets.busv_breastvid.qa import build_busv_qa
    from usvqa.datasets.thyroid_cine_clip.qa import build_thyroid_qa
    from usvqa.datasets.maternal_fetal_iugc2024.qa import build_iugc_qa
    for builder in (build_brachial_qa, build_busv_qa, build_thyroid_qa, build_iugc_qa):
        with pytest.raises(ValueError, match="explicit isolated asset_root"):
            builder(tmp_path)
    assert list(tmp_path.iterdir()) == []
