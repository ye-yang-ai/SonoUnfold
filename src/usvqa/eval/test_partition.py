"""Design a deterministic, video-disjoint public/holdout test partition."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from usvqa.runtime.hashing import canonical_digest
from usvqa.runtime.schemas import validate_contract


PARTITION_POLICY = "deterministic_balanced_video_partition_v1"
PARTITION_SCHEMA_VERSION = "uteval.test_partition.v1"
DATASET_ORDER = (
    "brachial_plexus_us",
    "busv_breastvid",
    "covid_blues",
    "covidx_us",
    "maternal_fetal_iugc2024",
    "pocovid_pocus",
    "thyroid_cine_clip",
)
PROTOCOL_ORDER = ("P1", "P2", "P3", "P4")
STAGE_ORDER = ("S1", "S2", "S3", "S4", "S5", "W1", "W2", "W3")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(value)
    return rows


def finite_population_sample_size(
    population: int, *, z_value: float, margin: float
) -> int:
    """Return the conservative p=0.5 finite-population sample size."""
    if population < 1:
        raise ValueError("Population must be positive")
    if z_value <= 0 or not 0 < margin < 1:
        raise ValueError("z_value and margin must be positive")
    numerator = population * z_value * z_value * 0.25
    denominator = margin * margin * (population - 1) + z_value * z_value * 0.25
    return min(population, math.ceil(numerator / denominator))


def proportional_subgroup_target(
    subgroup_population: int,
    *,
    population: int,
    sample_target: int,
    holdout_reserve: int,
) -> int:
    """Allocate a nested subgroup in proportion to its dataset prevalence."""
    if not 0 < subgroup_population <= population:
        raise ValueError("subgroup_population must be within the population")
    if not 0 < sample_target <= population or holdout_reserve < 0:
        raise ValueError("sample_target and holdout_reserve are invalid")
    rounded = math.floor(sample_target * subgroup_population / population + 0.5)
    return min(max(1, rounded), max(1, subgroup_population - holdout_reserve))


def build_test_partition(
    *, repo_root: Path, release_root: Path, config: dict[str, Any]
) -> dict[str, Any]:
    release = json.loads((release_root / "release.json").read_text(encoding="utf-8"))
    if release.get("split") != "test" or release.get("release_status") != "final":
        raise ValueError("Public/holdout partition requires the final test release")
    if config.get("language") != "en":
        raise ValueError("Active partition design is English-only")

    questions = read_jsonl(release_root / "questions/test.en.jsonl")
    answers = {
        str(row["qa_id"]): str(row["answer"])
        for row in read_jsonl(release_root / "gold/answers.en.jsonl")
    }
    p3_rows = read_jsonl(release_root / "protocols/p3.en.jsonl")
    p3_events = {
        str(row["p3_id"]): row
        for row in read_jsonl(release_root / "gold/p3_events.jsonl")
    }
    videos = read_jsonl(release_root / "manifests/videos.jsonl")
    inventory = _build_inventory(questions, answers, p3_rows, p3_events, videos)

    z_value = float(config["z_value"])
    margin = float(config["worst_case_margin"])
    targets = {
        dataset_id: finite_population_sample_size(
            len([sample for sample in inventory if sample["dataset_id"] == dataset_id]),
            z_value=z_value,
            margin=margin,
        )
        for dataset_id in DATASET_ORDER
    }
    reserve = int(config["minimum_holdout_per_protocol_stratum"])
    protocol_populations = Counter(
        (str(sample["dataset_id"]), protocol)
        for sample in inventory
        for protocol in sample["protocols"]
    )
    protocol_targets = {
        dataset_id: {
            protocol: proportional_subgroup_target(
                protocol_populations[(dataset_id, protocol)],
                population=sum(
                    sample["dataset_id"] == dataset_id for sample in inventory
                ),
                sample_target=targets[dataset_id],
                holdout_reserve=reserve,
            )
            for protocol in PROTOCOL_ORDER
            if protocol_populations[(dataset_id, protocol)]
        }
        for dataset_id in DATASET_ORDER
    }
    selected = _select_public_samples(
        inventory=inventory,
        targets=targets,
        protocol_targets=protocol_targets,
        seed=str(config["selection_seed"]),
    )
    public_ids = set(selected)
    all_ids = {str(sample["sample_id"]) for sample in inventory}
    holdout_ids = all_ids - public_ids
    if public_ids & holdout_ids or public_ids | holdout_ids != all_ids:
        raise AssertionError("Partition is not a disjoint cover of test samples")

    method = {
        "algorithm": PARTITION_POLICY,
        "sampling_unit": "canonical_video_sample_id",
        "confidence_level": float(config["confidence_level"]),
        "z_value": z_value,
        "worst_case_margin": margin,
        "finite_population_correction": True,
        "selection_seed": str(config["selection_seed"]),
        "dataset_sample_targets": targets,
        "dataset_protocol_targets": protocol_targets,
        "protocol_allocation": "proportional_within_dataset",
        "minimum_holdout_per_protocol_stratum": reserve,
        "hard_coverage": [
            "protocol_availability",
            "dataset_stage_template",
            "template_answer",
            "projection_answer",
            "choice_count",
            "chain_shape",
            "p3_event_type",
            "p3_s_chain_template",
        ],
        "balance_dimensions": [
            "hard_coverage_frequencies",
            "video_length_quintile",
            "p3_onset_quintile",
            "p3_stream_length_quintile",
            "p3_window_width_tertile",
            "p4_history_length_quintile",
            "p4_query_frame_quintile",
        ],
    }
    identity = {
        "release_id": str(release["release_id"]),
        "release_fingerprint": str(release["release_fingerprint"]),
        "data_release_digest": str(release["data_release_digest"]),
        "release_status": str(release["release_status"]),
        "split": "test",
        "language": "en",
    }
    membership = [
        {
            "sample_id": str(sample["sample_id"]),
            "dataset_id": str(sample["dataset_id"]),
            "role": "public" if str(sample["sample_id"]) in public_ids else "holdout",
            "protocols": list(sample["protocols"]),
        }
        for sample in inventory
    ]
    partition_payload = {
        "schema_version": PARTITION_SCHEMA_VERSION,
        **identity,
        "method": method,
        "membership": membership,
    }
    partition_digest = canonical_digest(partition_payload)
    public_selection = _selection_manifest(
        release=release,
        questions=questions,
        p3_rows=p3_rows,
        sample_ids=public_ids,
        role="public",
        method=method,
        partition_digest=partition_digest,
    )
    holdout_selection = _selection_manifest(
        release=release,
        questions=questions,
        p3_rows=p3_rows,
        sample_ids=holdout_ids,
        role="holdout",
        method=method,
        partition_digest=partition_digest,
    )
    audit = _build_audit(
        inventory=inventory,
        public_ids=public_ids,
        holdout_ids=holdout_ids,
        targets=targets,
        protocol_targets=protocol_targets,
        questions=questions,
        p3_rows=p3_rows,
    )
    partition = {
        **partition_payload,
        "partition_digest": partition_digest,
        "public_selection_digest": public_selection["selection_digest"],
        "holdout_selection_digest": holdout_selection["selection_digest"],
        "counts": audit["counts"],
    }
    validate_contract(repo_root, "test_partition_manifest", partition)
    validate_contract(repo_root, "selection_manifest", public_selection)
    validate_contract(repo_root, "selection_manifest", holdout_selection)
    return {
        "partition": partition,
        "public_selection": public_selection,
        "holdout_selection": holdout_selection,
        "audit": audit,
        "report": _report(partition, audit),
    }


def write_test_partition(output_root: Path, artifacts: dict[str, Any]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "partition.json", artifacts["partition"])
    _write_json(output_root / "public.selection.json", artifacts["public_selection"])
    _write_json(output_root / "holdout.selection.json", artifacts["holdout_selection"])
    _write_json(output_root / "audit.json", artifacts["audit"])
    (output_root / "README.md").write_text(
        str(artifacts["report"]), encoding="utf-8", newline="\n"
    )


def _build_inventory(
    questions: list[dict[str, Any]],
    answers: dict[str, str],
    p3_rows: list[dict[str, Any]],
    p3_events: dict[str, dict[str, Any]],
    videos: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    questions_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    chains: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in questions:
        questions_by_sample[str(row["sample_id"])].append(row)
        chains[str(row["chain_id"])].append(row)
    p3_by_sample = {str(row["sample_id"]): row for row in p3_rows}
    if len(p3_by_sample) != len(p3_rows):
        raise ValueError("P3 release contains multiple instances for one sample")
    frames_by_sample: dict[str, int] = defaultdict(int)
    for row in videos:
        sample_id = str(row["sample_id"])
        frames_by_sample[sample_id] = max(frames_by_sample[sample_id], int(row["num_frames"]))

    sample_ids = sorted(set(questions_by_sample) | set(p3_by_sample))
    dataset_by_sample: dict[str, str] = {}
    for sample_id in sample_ids:
        datasets = {
            str(row["dataset_id"]) for row in questions_by_sample.get(sample_id, [])
        }
        if sample_id in p3_by_sample:
            datasets.add(str(p3_by_sample[sample_id]["dataset_id"]))
        if len(datasets) != 1:
            raise ValueError(f"Sample has ambiguous dataset identity: {sample_id}")
        dataset_by_sample[sample_id] = datasets.pop()

    video_bins = _rank_bins(
        {sample_id: float(frames_by_sample[sample_id]) for sample_id in sample_ids},
        dataset_by_sample,
        bins=5,
    )
    p3_onset_values: dict[str, float] = {}
    p3_stream_values: dict[str, float] = {}
    p3_window_values: dict[str, float] = {}
    for sample_id, row in p3_by_sample.items():
        event = p3_events[str(row["p3_id"])]
        end = int(row["stream"]["evaluator_end_frame"])
        p3_onset_values[sample_id] = int(event["confirmation_frame"]) / max(1, end)
        p3_stream_values[sample_id] = float(end - int(row["stream"]["start_frame"]) + 1)
        window = event["valid_detection_window"]
        p3_window_values[sample_id] = float(int(window["end_frame"]) - int(window["start_frame"]) + 1)
    p3_onset_bins = _rank_bins(p3_onset_values, dataset_by_sample, bins=5)
    p3_stream_bins = _rank_bins(p3_stream_values, dataset_by_sample, bins=5)
    p3_window_bins = _rank_bins(p3_window_values, dataset_by_sample, bins=3)

    p4_history_values: dict[str, float] = {}
    p4_query_values: dict[str, float] = {}
    for sample_id, rows in questions_by_sample.items():
        p4 = next((row for row in rows if row["protocol"] == "P4"), None)
        if p4 is not None:
            p4_history_values[sample_id] = float(len(p4["input"]["frame_indices"]))
            p4_query_values[sample_id] = float(p4["input"]["query_frame"])
    p4_history_bins = _rank_bins(p4_history_values, dataset_by_sample, bins=5)
    p4_query_bins = _rank_bins(p4_query_values, dataset_by_sample, bins=5)

    chain_shape: dict[str, tuple[tuple[str, str, str], ...]] = {}
    for chain_id, rows in chains.items():
        ordered = sorted(rows, key=lambda row: (int(row["step"]), str(row["qa_id"])))
        chain_shape[chain_id] = tuple(
            (str(row["stage"]), str(row["template_id"]), str(row["response_type"]))
            for row in ordered
        )

    inventory: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        dataset_id = dataset_by_sample[sample_id]
        rows = questions_by_sample.get(sample_id, [])
        protocols = {str(row["protocol"]) for row in rows}
        if sample_id in p3_by_sample:
            protocols.add("P3")
        hard: set[str] = {
            f"availability:{dataset_id}:{'+'.join(sorted(protocols))}",
        }
        soft: Counter[str] = Counter({f"video_length_q{video_bins[sample_id]}": 1})
        for row in rows:
            protocol = str(row["protocol"])
            template = str(row["template_id"])
            stage = str(row["stage"])
            answer = answers[str(row["qa_id"])]
            projection = str((row.get("state_projection") or {}).get("projection_id", "none"))
            choice_count = len(row.get("choices") or {})
            features = (
                f"dst:{protocol}:{dataset_id}:{stage}:{template}",
                f"template_answer:{protocol}:{template}:{answer}",
                f"projection_answer:{protocol}:{projection}:{answer}",
                f"choice_count:{protocol}:{template}:{choice_count}",
            )
            hard.update(features)
            soft.update(features)
        for chain_id in sorted({str(row["chain_id"]) for row in rows}):
            protocol = str(chains[chain_id][0]["protocol"])
            shape_digest = canonical_digest(chain_shape[chain_id])[:16]
            feature = f"chain_shape:{protocol}:{dataset_id}:{shape_digest}"
            hard.add(feature)
            soft[feature] += 1
        p3 = p3_by_sample.get(sample_id)
        if p3 is not None:
            event_feature = f"p3_event:{dataset_id}:{p3['event_type']}"
            policy_feature = f"p3_policy:{dataset_id}:{p3['trigger_policy_type']}"
            hard.update((event_feature, policy_feature))
            soft.update((event_feature, policy_feature))
            for template in p3["s_chain_template_ids"]:
                feature = f"p3_template:{dataset_id}:{template}"
                hard.add(feature)
                soft[feature] += 1
            soft[f"p3_onset_q{p3_onset_bins[sample_id]}"] += 1
            soft[f"p3_stream_q{p3_stream_bins[sample_id]}"] += 1
            soft[f"p3_window_t{p3_window_bins[sample_id]}"] += 1
        if sample_id in p4_history_bins:
            soft[f"p4_history_q{p4_history_bins[sample_id]}"] += 1
            soft[f"p4_query_q{p4_query_bins[sample_id]}"] += 1
        inventory.append(
            {
                "sample_id": sample_id,
                "dataset_id": dataset_id,
                "protocols": tuple(protocol for protocol in PROTOCOL_ORDER if protocol in protocols),
                "hard_features": hard,
                "soft_features": soft,
                "video_frames": frames_by_sample[sample_id],
                "p3_onset_fraction": p3_onset_values.get(sample_id),
                "p3_stream_length": p3_stream_values.get(sample_id),
                "p3_window_width": p3_window_values.get(sample_id),
                "p4_history_length": p4_history_values.get(sample_id),
                "p4_query_frame": p4_query_values.get(sample_id),
            }
        )
    inventory.sort(key=lambda sample: str(sample["sample_id"]))
    return inventory


def _rank_bins(
    values: dict[str, float], dataset_by_sample: dict[str, str], *, bins: int
) -> dict[str, int]:
    result: dict[str, int] = {}
    grouped: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for sample_id, value in values.items():
        grouped[dataset_by_sample[sample_id]].append((sample_id, value))
    for group in grouped.values():
        ordered = sorted(group, key=lambda item: (item[1], item[0]))
        start = 0
        while start < len(ordered):
            end = start + 1
            while end < len(ordered) and ordered[end][1] == ordered[start][1]:
                end += 1
            midpoint = (start + end - 1) / 2
            bin_id = min(bins, int(midpoint * bins / len(ordered)) + 1)
            for sample_id, _value in ordered[start:end]:
                result[sample_id] = bin_id
            start = end
    return result


def _select_public_samples(
    *,
    inventory: list[dict[str, Any]],
    targets: dict[str, int],
    protocol_targets: dict[str, dict[str, int]],
    seed: str,
) -> list[str]:
    selected: set[str] = set()
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in inventory:
        by_dataset[str(sample["dataset_id"])].append(sample)
    for dataset_id in DATASET_ORDER:
        population = by_dataset[dataset_id]
        target = targets[dataset_id]
        hard_universe = set().union(*(sample["hard_features"] for sample in population))
        support = Counter(
            feature for sample in population for feature in sample["hard_features"]
        )
        hard_counts: Counter[str] = Counter()
        uncovered = set(hard_universe)
        required_protocols = protocol_targets[dataset_id]
        protocol_counts: Counter[str] = Counter()
        chosen: list[dict[str, Any]] = []
        remaining = list(population)
        while uncovered:
            eligible = [
                sample
                for sample in remaining
                if sample["hard_features"] & uncovered
                and _preserves_holdout_coverage(
                    hard_counts, sample["hard_features"], support
                )
            ]
            if not eligible:
                eligible = [
                    sample
                    for sample in remaining
                    if sample["hard_features"] & uncovered
                ]
            ranked = sorted(
                eligible,
                key=lambda sample: (
                    -sum(
                        1.0 / support[feature]
                        for feature in sample["hard_features"] & uncovered
                    ),
                    -sum(
                        protocol_counts[protocol] < required_protocols.get(protocol, 0)
                        for protocol in sample["protocols"]
                    ),
                    _stable_token(seed, dataset_id, str(sample["sample_id"])),
                ),
            )
            candidate = ranked[0]
            gain = candidate["hard_features"] & uncovered
            if not gain:
                raise AssertionError(f"Cannot cover all hard features for {dataset_id}")
            chosen.append(candidate)
            remaining.remove(candidate)
            hard_counts.update(candidate["hard_features"])
            protocol_counts.update(candidate["protocols"])
            uncovered -= gain
        if len(chosen) > target:
            raise ValueError(
                f"Coverage core for {dataset_id} needs {len(chosen)} samples, above target {target}"
            )

        population_soft = sum((sample["soft_features"] for sample in population), Counter())
        target_soft = {
            feature: count * target / len(population)
            for feature, count in population_soft.items()
        }
        soft_weights = _soft_feature_weights(target_soft)
        chosen_soft = sum((sample["soft_features"] for sample in chosen), Counter())
        while len(chosen) < target:
            eligible = [
                sample
                for sample in remaining
                if _preserves_holdout_coverage(
                    hard_counts, sample["hard_features"], support
                )
            ]
            if not eligible:
                eligible = remaining
            candidate = min(
                eligible,
                key=lambda sample: (
                    -sum(
                        protocol_counts[protocol] < required_protocols.get(protocol, 0)
                        for protocol in sample["protocols"]
                    ),
                    _addition_delta(
                        chosen_soft,
                        sample["soft_features"],
                        target_soft,
                        soft_weights,
                    ),
                    _stable_token(seed, dataset_id, str(sample["sample_id"])),
                ),
            )
            chosen.append(candidate)
            remaining.remove(candidate)
            hard_counts.update(candidate["hard_features"])
            protocol_counts.update(candidate["protocols"])
            chosen_soft.update(candidate["soft_features"])
        deficits = {
            protocol: target_count - protocol_counts[protocol]
            for protocol, target_count in required_protocols.items()
            if protocol_counts[protocol] < target_count
        }
        if deficits:
            raise ValueError(
                f"Dataset {dataset_id} cannot meet protocol targets: {deficits}"
            )
        chosen = _improve_by_swaps(
            chosen=chosen,
            remaining=remaining,
            target_soft=target_soft,
            seed=seed,
            dataset_id=dataset_id,
            support=support,
            protocol_targets=required_protocols,
            soft_weights=soft_weights,
        )
        selected.update(str(sample["sample_id"]) for sample in chosen)
    return sorted(selected)


def _addition_delta(
    current: Counter[str],
    addition: Counter[str],
    target: dict[str, float],
    weights: dict[str, float],
) -> float:
    delta = 0.0
    for feature, amount in addition.items():
        before = current[feature] - target.get(feature, 0.0)
        after = before + amount
        delta += (
            weights.get(feature, 1.0)
            * (after * after - before * before)
            / (target.get(feature, 0.0) + 1.0)
        )
    return delta


def _soft_feature_weights(target: dict[str, float]) -> dict[str, float]:
    family_counts = Counter(_soft_feature_family(feature) for feature in target)
    return {
        feature: 1.0 / family_counts[_soft_feature_family(feature)]
        for feature in target
    }


def _soft_feature_family(feature: str) -> str:
    for prefix in (
        "video_length_q",
        "p3_onset_q",
        "p3_stream_q",
        "p3_window_t",
        "p4_history_q",
        "p4_query_q",
    ):
        if feature.startswith(prefix):
            return prefix
    return feature.split(":", 1)[0]


def _preserves_holdout_coverage(
    current: Counter[str], addition: set[str], support: Counter[str]
) -> bool:
    return all(
        support[feature] == 1
        or current[feature] >= support[feature]
        or current[feature] + 1 < support[feature]
        for feature in addition
    )


def _improve_by_swaps(
    *,
    chosen: list[dict[str, Any]],
    remaining: list[dict[str, Any]],
    target_soft: dict[str, float],
    seed: str,
    dataset_id: str,
    support: Counter[str],
    protocol_targets: dict[str, int],
    soft_weights: dict[str, float],
) -> list[dict[str, Any]]:
    hard_counts = Counter(feature for sample in chosen for feature in sample["hard_features"])
    soft_counts = sum((sample["soft_features"] for sample in chosen), Counter())
    protocol_counts = Counter(
        protocol for sample in chosen for protocol in sample["protocols"]
    )
    for _iteration in range(100):
        best: tuple[float, str, int, int] | None = None
        for chosen_index, outgoing in enumerate(chosen):
            for remaining_index, incoming in enumerate(remaining):
                if any(
                    hard_counts[feature] == 1 and feature not in incoming["hard_features"]
                    for feature in outgoing["hard_features"]
                ):
                    continue
                new_protocol_counts = protocol_counts.copy()
                new_protocol_counts.subtract(outgoing["protocols"])
                new_protocol_counts.update(incoming["protocols"])
                if any(
                    new_protocol_counts[protocol] < target
                    for protocol, target in protocol_targets.items()
                ):
                    continue
                new_hard_counts = hard_counts.copy()
                new_hard_counts.subtract(outgoing["hard_features"])
                new_hard_counts.update(incoming["hard_features"])
                if any(
                    support[feature] > 1
                    and hard_counts[feature] < support[feature]
                    and new_hard_counts[feature] >= support[feature]
                    for feature in incoming["hard_features"]
                ):
                    continue
                delta = _swap_delta(
                    soft_counts,
                    outgoing["soft_features"],
                    incoming["soft_features"],
                    target_soft,
                    soft_weights,
                )
                token = _stable_token(
                    seed,
                    dataset_id,
                    str(outgoing["sample_id"]),
                    str(incoming["sample_id"]),
                )
                candidate = (delta, token, chosen_index, remaining_index)
                if best is None or candidate < best:
                    best = candidate
        if best is None or best[0] >= -1e-12:
            break
        _delta, _token, chosen_index, remaining_index = best
        outgoing = chosen[chosen_index]
        incoming = remaining[remaining_index]
        hard_counts.subtract(outgoing["hard_features"])
        hard_counts.update(incoming["hard_features"])
        soft_counts.subtract(outgoing["soft_features"])
        soft_counts.update(incoming["soft_features"])
        protocol_counts.subtract(outgoing["protocols"])
        protocol_counts.update(incoming["protocols"])
        chosen[chosen_index], remaining[remaining_index] = incoming, outgoing
    return chosen


def _swap_delta(
    current: Counter[str],
    outgoing: Counter[str],
    incoming: Counter[str],
    target: dict[str, float],
    weights: dict[str, float],
) -> float:
    delta = 0.0
    for feature in set(outgoing) | set(incoming):
        before = current[feature] - target.get(feature, 0.0)
        after = before - outgoing[feature] + incoming[feature]
        delta += (
            weights.get(feature, 1.0)
            * (after * after - before * before)
            / (target.get(feature, 0.0) + 1.0)
        )
    return delta


def _stable_token(seed: str, *parts: str) -> str:
    material = "\0".join((seed, *parts)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _selection_manifest(
    *,
    release: dict[str, Any],
    questions: list[dict[str, Any]],
    p3_rows: list[dict[str, Any]],
    sample_ids: set[str],
    role: str,
    method: dict[str, Any],
    partition_digest: str,
) -> dict[str, Any]:
    selected_questions = [
        row for row in questions if str(row["sample_id"]) in sample_ids
    ]
    selected_p3 = [row for row in p3_rows if str(row["sample_id"]) in sample_ids]
    manifest = {
        "schema_version": "uteval.selection.v1",
        "suite_id": "formal",
        "purpose": "formal",
        "release_id": str(release["release_id"]),
        "release_fingerprint": str(release["release_fingerprint"]),
        "data_release_digest": str(release["data_release_digest"]),
        "release_status": str(release["release_status"]),
        "split": "test",
        "language": "en",
        "datasets": list(DATASET_ORDER),
        "protocols": list(PROTOCOL_ORDER),
        "stages": list(STAGE_ORDER),
        "response_types": ["single_choice", "numeric_interval"],
        "sampling_policy": {
            "algorithm": PARTITION_POLICY,
            "max_samples_per_protocol": None,
            "max_samples_per_dataset": None,
            "partition_role": role,
            "partition_digest": partition_digest,
            "confidence_level": method["confidence_level"],
            "worst_case_margin": method["worst_case_margin"],
            "selection_seed": method["selection_seed"],
            "dataset_sample_targets": method["dataset_sample_targets"],
            "dataset_protocol_targets": method["dataset_protocol_targets"],
            "protocol_allocation": method["protocol_allocation"],
            "minimum_holdout_per_protocol_stratum": method[
                "minimum_holdout_per_protocol_stratum"
            ],
        },
        "qa_ids": [str(row["qa_id"]) for row in selected_questions],
        "p3_ids": [str(row["p3_id"]) for row in selected_p3],
        "sample_ids": sorted(sample_ids),
        "counts": {
            "samples": len(sample_ids),
            "static_questions": len(selected_questions),
            "p3_instances": len(selected_p3),
        },
    }
    manifest["selection_digest"] = canonical_digest(manifest)
    return manifest


def _build_audit(
    *,
    inventory: list[dict[str, Any]],
    public_ids: set[str],
    holdout_ids: set[str],
    targets: dict[str, int],
    protocol_targets: dict[str, dict[str, int]],
    questions: list[dict[str, Any]],
    p3_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    public = [sample for sample in inventory if sample["sample_id"] in public_ids]
    holdout = [sample for sample in inventory if sample["sample_id"] in holdout_ids]
    full_hard = set().union(*(sample["hard_features"] for sample in inventory))
    public_hard = set().union(*(sample["hard_features"] for sample in public))
    holdout_hard = set().union(*(sample["hard_features"] for sample in holdout))
    hard_support = Counter(
        feature for sample in inventory for feature in sample["hard_features"]
    )
    holdout_missing = full_hard - holdout_hard
    singleton_holdout_missing = sorted(
        feature for feature in holdout_missing if hard_support[feature] == 1
    )
    unexpected_holdout_missing = sorted(
        feature for feature in holdout_missing if hard_support[feature] > 1
    )
    dataset_counts = []
    for dataset_id in DATASET_ORDER:
        total = sum(sample["dataset_id"] == dataset_id for sample in inventory)
        public_count = sum(sample["dataset_id"] == dataset_id for sample in public)
        dataset_counts.append(
            {
                "dataset_id": dataset_id,
                "total_samples": total,
                "public_samples": public_count,
                "holdout_samples": total - public_count,
                "target_public_samples": targets[dataset_id],
            }
        )
    protocol_counts = []
    protocol_dataset_counts = []
    for protocol in PROTOCOL_ORDER:
        total = sum(protocol in sample["protocols"] for sample in inventory)
        public_count = sum(protocol in sample["protocols"] for sample in public)
        protocol_counts.append(
            {
                "protocol": protocol,
                "total_units": total,
                "public_units": public_count,
                "holdout_units": total - public_count,
            }
        )
        for dataset_id in DATASET_ORDER:
            dataset_total = sum(
                protocol in sample["protocols"] and sample["dataset_id"] == dataset_id
                for sample in inventory
            )
            if not dataset_total:
                continue
            dataset_public = sum(
                protocol in sample["protocols"] and sample["dataset_id"] == dataset_id
                for sample in public
            )
            protocol_dataset_counts.append(
                {
                    "protocol": protocol,
                    "dataset_id": dataset_id,
                    "total_units": dataset_total,
                    "public_units": dataset_public,
                    "holdout_units": dataset_total - dataset_public,
                    "target_public_units": protocol_targets[dataset_id][protocol],
                }
            )
    static_counts = []
    for protocol in ("P1", "P2", "P4"):
        protocol_rows = [row for row in questions if row["protocol"] == protocol]
        public_rows = [
            row for row in protocol_rows if str(row["sample_id"]) in public_ids
        ]
        total_chains = len({str(row["chain_id"]) for row in protocol_rows})
        public_chains = len({str(row["chain_id"]) for row in public_rows})
        static_counts.append(
            {
                "protocol": protocol,
                "total_chains": total_chains,
                "public_chains": public_chains,
                "holdout_chains": total_chains - public_chains,
                "total_questions": len(protocol_rows),
                "public_questions": len(public_rows),
                "holdout_questions": len(protocol_rows) - len(public_rows),
            }
        )
    p3_event_counts = []
    for key, total in sorted(Counter((row["dataset_id"], row["event_type"]) for row in p3_rows).items()):
        public_count = sum(
            (row["dataset_id"], row["event_type"]) == key
            and str(row["sample_id"]) in public_ids
            for row in p3_rows
        )
        p3_event_counts.append(
            {
                "dataset_id": key[0],
                "event_type": key[1],
                "total_instances": total,
                "public_instances": public_count,
                "holdout_instances": total - public_count,
            }
        )
    continuous = []
    for field in (
        "video_frames",
        "p3_onset_fraction",
        "p3_stream_length",
        "p3_window_width",
        "p4_history_length",
        "p4_query_frame",
    ):
        for dataset_id in DATASET_ORDER:
            full_values = [
                float(sample[field])
                for sample in inventory
                if sample["dataset_id"] == dataset_id and sample[field] is not None
            ]
            public_values = [
                float(sample[field])
                for sample in public
                if sample["dataset_id"] == dataset_id and sample[field] is not None
            ]
            if not full_values:
                continue
            continuous.append(
                {
                    "dimension": field,
                    "dataset_id": dataset_id,
                    "full_count": len(full_values),
                    "public_count": len(public_values),
                    "standardized_mean_difference": _standardized_mean_difference(
                        public_values, full_values
                    ),
                    "ks_distance": _ks_distance(public_values, full_values),
                }
            )
    p3_registered_total = sum(1 + len(row["s_chain_template_ids"]) for row in p3_rows)
    p3_registered_public = sum(
        1 + len(row["s_chain_template_ids"])
        for row in p3_rows
        if str(row["sample_id"]) in public_ids
    )
    return {
        "schema_version": "uteval.test_partition_audit.v1",
        "counts": {
            "total_samples": len(inventory),
            "public_samples": len(public),
            "holdout_samples": len(holdout),
            "total_static_questions": len(questions),
            "public_static_questions": sum(
                str(row["sample_id"]) in public_ids for row in questions
            ),
            "holdout_static_questions": sum(
                str(row["sample_id"]) in holdout_ids for row in questions
            ),
            "total_p3_instances": len(p3_rows),
            "public_p3_instances": sum(
                str(row["sample_id"]) in public_ids for row in p3_rows
            ),
            "holdout_p3_instances": sum(
                str(row["sample_id"]) in holdout_ids for row in p3_rows
            ),
            "total_registered_questions": len(questions) + p3_registered_total,
            "public_registered_questions": sum(
                str(row["sample_id"]) in public_ids for row in questions
            )
            + p3_registered_public,
            "holdout_registered_questions": sum(
                str(row["sample_id"]) in holdout_ids for row in questions
            )
            + p3_registered_total
            - p3_registered_public,
        },
        "invariants": {
            "sample_overlap": len(public_ids & holdout_ids),
            "sample_union_complete": public_ids | holdout_ids
            == {str(sample["sample_id"]) for sample in inventory},
            "public_hard_coverage": len(public_hard),
            "full_hard_coverage": len(full_hard),
            "public_missing_hard_features": sorted(full_hard - public_hard),
            "holdout_hard_coverage": len(holdout_hard),
            "holdout_missing_hard_features": sorted(holdout_missing),
            "singleton_holdout_gaps": singleton_holdout_missing,
            "additional_holdout_gaps_after_public_coverage": unexpected_holdout_missing,
        },
        "by_dataset": dataset_counts,
        "by_protocol": protocol_counts,
        "by_protocol_dataset": protocol_dataset_counts,
        "static_questions_by_protocol": static_counts,
        "p3_events": p3_event_counts,
        "continuous_balance": continuous,
    }


def _standardized_mean_difference(sample: list[float], population: list[float]) -> float:
    if not sample or not population:
        return 0.0
    sample_mean = sum(sample) / len(sample)
    population_mean = sum(population) / len(population)
    variance = sum((value - population_mean) ** 2 for value in population) / len(population)
    if variance == 0:
        return 0.0
    return abs(sample_mean - population_mean) / math.sqrt(variance)


def _ks_distance(sample: list[float], population: list[float]) -> float:
    if not sample or not population:
        return 0.0
    values = sorted(set(sample) | set(population))
    sample_sorted = sorted(sample)
    population_sorted = sorted(population)
    sample_index = 0
    population_index = 0
    distance = 0.0
    for value in values:
        while sample_index < len(sample_sorted) and sample_sorted[sample_index] <= value:
            sample_index += 1
        while population_index < len(population_sorted) and population_sorted[population_index] <= value:
            population_index += 1
        distance = max(
            distance,
            abs(sample_index / len(sample_sorted) - population_index / len(population_sorted)),
        )
    return distance


def _report(partition: dict[str, Any], audit: dict[str, Any]) -> str:
    counts = audit["counts"]
    lines = [
        "# UTEval 1.5 Public/Holdout Test Partition",
        "",
        "The test set is partitioned at canonical-video (`sample_id`) level. All P1-P4",
        "records derived from one video remain in the same role.",
        "",
        f"- Partition digest: `{partition['partition_digest']}`",
        f"- Public videos: {counts['public_samples']} / {counts['total_samples']}",
        f"- Holdout videos: {counts['holdout_samples']} / {counts['total_samples']}",
        f"- Public static QA: {counts['public_static_questions']} / {counts['total_static_questions']}",
        f"- Public P3 instances: {counts['public_p3_instances']} / {counts['total_p3_instances']}",
        "",
        "## Dataset allocation",
        "",
        "| Dataset | Public | Holdout | Total |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in audit["by_dataset"]:
        lines.append(
            f"| {row['dataset_id']} | {row['public_samples']} | "
            f"{row['holdout_samples']} | {row['total_samples']} |"
        )
    lines.extend(
        [
            "",
            "The public result tables must identify this selection digest. The holdout",
            "manifest is a frozen complement and is not authorized for target-model tuning.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
