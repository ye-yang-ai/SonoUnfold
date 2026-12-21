"""Build and audit the optimized five-track P3 release."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from usvqa.datasets.brachial_plexus_us.qa import build_brachial_qa
from usvqa.datasets.busv_breastvid.qa import build_busv_qa
from usvqa.datasets.thyroid_cine_clip.qa import build_thyroid_qa
from usvqa.qa.jsonl import read_jsonl


RELEASE_VERSION = "1.4"
RELEASE_ROOT = Path("data/annotations/benchmark_v1.4")
BUILD_ARTIFACTS_ROOT = RELEASE_ROOT / "_build_artifacts"
DATASETS = (
    "maternal_fetal_iugc2024",
    "busv_breastvid",
    "thyroid_cine_clip",
    "brachial_plexus_us",
)
EXPECTED_INSTANCE_COUNTS = {
    "maternal_fetal_iugc2024": 340,
    "busv_breastvid": 182,
    "thyroid_cine_clip": 192,
    "brachial_plexus_us": 214,
}
EXPECTED_POLICY_COUNTS = {
    "p3.iugc.standard_plane_onset": 340,
    "p3.busv.single_high_bbox_area_onset": 173,
    "p3.busv.multi_first_confirmed_window": 9,
    "p3.thyroid.high_mask_area_onset": 192,
    "p3.brachial.no_needle_high_mask_area_onset": 214,
}
AREA_POLICIES = {
    "p3.busv.single_high_bbox_area_onset",
    "p3.thyroid.high_mask_area_onset",
    "p3.brachial.no_needle_high_mask_area_onset",
}


@dataclass
class DatasetP3Artifacts:
    instances: list[dict[str, Any]]
    qa: list[dict[str, Any]]
    asset_index: list[dict[str, Any]]
    trigger_audit: list[dict[str, Any]]


def _source_iugc(repo_root: Path, language: str) -> DatasetP3Artifacts:
    root = repo_root / BUILD_ARTIFACTS_ROOT / "maternal_fetal_iugc2024"
    instances = read_jsonl(root / f"p3_source_instances.{language}.jsonl")
    qa = read_jsonl(root / f"p3_source_qa.{language}.jsonl")
    trigger_audit = [
        {
            "video_id": row["video_id"],
            "status": row["gold_event"]["status"],
            "event_start_frame": row["gold_event"].get("event_start_frame"),
            "confirmation_frame": row["gold_event"].get("confirmation_frame"),
            "event_end_frame": row["gold_event"].get("event_end_frame"),
            "source": "benchmark_v1.4_frozen_iugc_sp_index_onset",
            "source_p3_instance_id": row["p3_instance_id"],
        }
        for row in instances
    ]
    return DatasetP3Artifacts(instances=instances, qa=qa, asset_index=[], trigger_audit=trigger_audit)


def build_optimized_p3(repo_root: Path, language: str) -> dict[str, DatasetP3Artifacts]:
    if language not in {"zh", "en"}:
        raise ValueError(f"Unsupported P3 release language: {language}")
    repo_root = repo_root.resolve()

    busv = build_busv_qa(
        repo_root,
        language=language,
        template_filter="p3",
        p3_optimized=True,
    )
    thyroid = build_thyroid_qa(
        repo_root,
        language=language,
        template_filter="p3",
        p3_optimized=True,
        asset_root=RELEASE_ROOT / "thyroid_cine_clip/assets/P3/overlays",
    )
    brachial = build_brachial_qa(
        repo_root,
        language=language,
        template_filter="p3",
        p3_optimized=True,
        asset_root=RELEASE_ROOT / "brachial_plexus_us/assets/P3",
    )
    for dataset, result in (("busv_breastvid", busv), ("thyroid_cine_clip", thyroid), ("brachial_plexus_us", brachial)):
        if result["errors"]:
            raise ValueError(f"{dataset} optimized P3 build failed: {result['errors'][:8]}")

    artifacts = {
        "maternal_fetal_iugc2024": _source_iugc(repo_root, language),
        "busv_breastvid": DatasetP3Artifacts(
            instances=busv["p3_instances"],
            qa=busv["records"],
            asset_index=busv["asset_index"],
            trigger_audit=busv["p3_trigger_evidence"],
        ),
        "thyroid_cine_clip": DatasetP3Artifacts(
            instances=thyroid["p3_instances"],
            qa=thyroid["records"],
            asset_index=thyroid["final_asset_index"],
            trigger_audit=thyroid["p3_trigger_gold"],
        ),
        "brachial_plexus_us": DatasetP3Artifacts(
            instances=brachial["p3_instances"],
            qa=brachial["records"],
            asset_index=brachial["asset_index"],
            trigger_audit=brachial["p3_trigger_audit"],
        ),
    }
    audit_optimized_p3(repo_root, artifacts)
    return artifacts


def audit_optimized_p3(
    repo_root: Path,
    artifacts: dict[str, DatasetP3Artifacts],
) -> dict[str, Any]:
    errors: list[str] = []
    all_instances = [row for dataset in DATASETS for row in artifacts[dataset].instances]
    all_qa = [row for dataset in DATASETS for row in artifacts[dataset].qa]
    instance_by_id = {str(row["p3_instance_id"]): row for row in all_instances}
    if len(instance_by_id) != len(all_instances):
        errors.append("duplicate p3_instance_id")
    if len({str(row["video_id"]) for row in all_instances}) != len(all_instances):
        errors.append("a video has multiple P3 instances")
    if len({str(row["qa_id"]) for row in all_qa}) != len(all_qa):
        errors.append("duplicate qa_id")

    counts = {dataset: len(artifacts[dataset].instances) for dataset in DATASETS}
    if counts != EXPECTED_INSTANCE_COUNTS:
        errors.append(f"instance counts differ: {counts}")
    policy_counts = Counter(str(row["trigger_policy_id"]) for row in all_instances)
    if dict(policy_counts) != EXPECTED_POLICY_COUNTS:
        errors.append(f"policy counts differ: {dict(policy_counts)}")

    linked = Counter(str(row.get("p3_instance_id")) for row in all_qa)
    for row in all_instances:
        instance_id = str(row["p3_instance_id"])
        event = row["gold_event"]
        if row.get("trigger_policy_type") != "streaming_event" or row.get("evaluation_type") != "causal_event_detection":
            errors.append(f"non-streaming optimized instance: {instance_id}")
        if event["status"] != "present":
            errors.append(f"non-positive event entered optimized P3: {instance_id}")
        if event["status"] == "present" and linked[instance_id] == 0:
            errors.append(f"positive instance has no S-chain QA: {instance_id}")
        if row["trigger_policy_id"] in AREA_POLICIES and event["status"] == "present":
            derivation = row.get("gold_derivation") or {}
            a = event["event_start_frame"]
            c = event["confirmation_frame"]
            b = event["event_end_frame"]
            m = derivation.get("anchor_frame")
            if not all(isinstance(value, int) for value in (a, c, b, m)) or not (a == c <= m <= b):
                errors.append(f"invalid optimized a/c/m/b: {instance_id}")
            if derivation.get("threshold_numerator") != 9 or derivation.get("threshold_denominator") != 10:
                errors.append(f"invalid optimized area threshold: {instance_id}")

    for row in all_qa:
        instance_id = str(row.get("p3_instance_id"))
        instance = instance_by_id.get(instance_id)
        if instance is None:
            errors.append(f"QA links unknown instance: {row.get('qa_id')}")
            continue
        event = instance["gold_event"]
        if row.get("trigger_policy_id") != instance.get("trigger_policy_id"):
            errors.append(f"QA policy mismatch: {row.get('qa_id')}")
        if row.get("trigger_event_id") != event.get("event_id"):
            errors.append(f"QA event mismatch: {row.get('qa_id')}")
        if row.get("query", {}).get("frame") != event.get("confirmation_frame"):
            errors.append(f"QA frame mismatch: {row.get('qa_id')}")

    brachial_videos = {
        str(row["video_id"]): row
        for row in read_jsonl(repo_root / "data/manifests/frames_v1/brachial_plexus_us/videos.jsonl")
    }
    brachial_instances = artifacts["brachial_plexus_us"].instances
    if any(int(brachial_videos[str(row["video_id"])].get("needle_mask_count", 0)) > 0 for row in brachial_instances):
        errors.append("Brachial with-needle video entered optimized P3")
    brachial_statuses = Counter(row["gold_event"]["status"] for row in brachial_instances)
    if brachial_statuses != {"present": 214}:
        errors.append(f"Brachial status counts differ: {dict(brachial_statuses)}")
    brachial_audit_statuses = Counter(
        str(row["status"]) for row in artifacts["brachial_plexus_us"].trigger_audit
    )
    expected_brachial_audit = {
        "present": 214,
        "excluded_no_positive_mask": 4,
        "excluded_unknown": 2,
        "excluded_with_needle": 6,
    }
    if brachial_audit_statuses != expected_brachial_audit:
        errors.append(f"Brachial trigger audit counts differ: {dict(brachial_audit_statuses)}")
    iugc_videos = {
        str(row["video_id"]): row
        for row in read_jsonl(repo_root / "data/manifests/frames_v1/maternal_fetal_iugc2024/videos.jsonl")
    }
    iugc_instance_splits = Counter(
        str(iugc_videos[str(row["video_id"])]["split"])
        for row in artifacts["maternal_fetal_iugc2024"].instances
    )
    if iugc_instance_splits.get("train", 0):
        errors.append("IUGC train video entered optimized P3")

    for dataset in DATASETS:
        for asset in artifacts[dataset].asset_index:
            reference = asset.get("reference_asset")
            if reference and not (repo_root / str(reference)).is_file():
                errors.append(f"missing P3 reference asset: {reference}")
        for qa in artifacts[dataset].qa:
            media_paths = list((qa.get("choice_assets") or {}).values())
            reference = qa.get("reference_asset")
            if reference:
                media_paths.append(reference)
            for path_value in media_paths:
                if not (repo_root / str(path_value)).is_file():
                    errors.append(f"missing P3 QA asset: {path_value}")

    if errors:
        raise ValueError("Optimized P3 audit failed: " + "; ".join(errors[:20]))
    return {
        "status": "passed",
        "instance_count": len(all_instances),
        "qa_count": len(all_qa),
        "instance_counts_by_dataset": counts,
        "qa_counts_by_dataset": {dataset: len(artifacts[dataset].qa) for dataset in DATASETS},
        "policy_counts": dict(policy_counts),
        "gold_status_counts": dict(Counter(row["gold_event"]["status"] for row in all_instances)),
        "negative_stream_policy": "excluded",
        "brachial_trigger_audit_counts": dict(brachial_audit_statuses),
        "iugc_instance_counts_by_source_split": {
            "test": iugc_instance_splits.get("test", 0),
            "val": iugc_instance_splits.get("val", 0),
            "train": iugc_instance_splits.get("train", 0),
        },
    }


def render_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
