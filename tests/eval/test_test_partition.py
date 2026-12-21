from __future__ import annotations

from collections import Counter

from usvqa.eval.test_partition import (
    DATASET_ORDER,
    _rank_bins,
    _select_public_samples,
    finite_population_sample_size,
    proportional_subgroup_target,
)


def test_finite_population_targets_match_frozen_test_inventory() -> None:
    populations = dict(zip(DATASET_ORDER, (42, 45, 42, 18, 340, 21, 27), strict=True))
    assert {
        dataset_id: finite_population_sample_size(
            population, z_value=1.96, margin=0.10
        )
        for dataset_id, population in populations.items()
    } == {
        "brachial_plexus_us": 30,
        "busv_breastvid": 31,
        "covid_blues": 30,
        "covidx_us": 16,
        "maternal_fetal_iugc2024": 76,
        "pocovid_pocus": 18,
        "thyroid_cine_clip": 22,
    }


def test_rank_bins_do_not_split_tied_values() -> None:
    values = {"a": 0.1, "b": 0.2, "c": 0.2, "d": 0.2, "e": 0.9}
    datasets = {sample_id: "dataset" for sample_id in values}

    ranked = _rank_bins(values, datasets, bins=4)

    assert ranked["b"] == ranked["c"] == ranked["d"]
    assert ranked["a"] < ranked["b"] < ranked["e"]


def test_nested_protocol_target_preserves_dataset_prevalence() -> None:
    assert proportional_subgroup_target(
        226, population=340, sample_target=76, holdout_reserve=2
    ) == 51
    assert proportional_subgroup_target(
        6, population=42, sample_target=30, holdout_reserve=2
    ) == 4


def test_balanced_selector_keeps_dataset_quotas_and_hard_coverage() -> None:
    inventory = []
    for dataset_id in DATASET_ORDER:
        for index in range(3):
            hard = {f"{dataset_id}:common"}
            if index < 2:
                hard.add(f"{dataset_id}:rare:{index}")
            inventory.append(
                {
                    "sample_id": f"{dataset_id}:{index}",
                    "dataset_id": dataset_id,
                    "protocols": ("P1",),
                    "hard_features": hard,
                    "soft_features": Counter({f"bin:{index}": 1}),
                }
            )

    selected = _select_public_samples(
        inventory=inventory,
        targets={dataset_id: 2 for dataset_id in DATASET_ORDER},
        protocol_targets={dataset_id: {"P1": 2} for dataset_id in DATASET_ORDER},
        seed="fixed-seed",
    )

    assert len(selected) == 2 * len(DATASET_ORDER)
    selected_set = set(selected)
    for dataset_id in DATASET_ORDER:
        chosen = [
            sample
            for sample in inventory
            if sample["dataset_id"] == dataset_id
            and sample["sample_id"] in selected_set
        ]
        assert len(chosen) == 2
        covered = set().union(*(sample["hard_features"] for sample in chosen))
        full = set().union(
            *(sample["hard_features"] for sample in inventory if sample["dataset_id"] == dataset_id)
        )
        assert covered == full
