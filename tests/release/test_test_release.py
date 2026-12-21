from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
from types import ModuleType

from usvqa.release.builder import (
    P3_RUNTIME_FORBIDDEN_TOKENS,
    P3_GATE_PROMPT_MANIFEST_FILENAME,
    P3_GATE_RELEASE_PROMPT_FILENAMES,
    RELEASE_PROMPT_FILENAMES,
    _sanitize_internal_strings,
    _write_gzip_bytes,
    plan_test_release,
    write_release_prompt_snapshot,
)
from usvqa.release.p3_materializer import (
    _release_path_map,
    _rewrite_paths,
    _rewrite_public_dependencies,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str) -> ModuleType:
    path = REPO_ROOT / "scripts/releases" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_release_plan_matches_frozen_test_registry(tmp_path: Path) -> None:
    plan = plan_test_release(REPO_ROOT, tmp_path / "release")

    assert plan.qa_count_by_language == {"en": 9407, "zh": 9407}
    assert plan.sample_count == 535
    assert plan.p3_instance_count == 447
    assert plan.protocol_counts == {"P1": 2415, "P2": 6143, "P4": 849}


def test_release_prompt_snapshot_is_self_contained(tmp_path: Path) -> None:
    release = tmp_path / "release"
    stale = release / "evaluation/prompts/canonical/p4/stale.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("obsolete", encoding="utf-8")

    write_release_prompt_snapshot(REPO_ROOT, release)

    prompt_root = release / "evaluation/prompts"
    assert all((prompt_root / filename).is_file() for filename in RELEASE_PROMPT_FILENAMES)
    assert {path.name for path in prompt_root.iterdir()} == {
        "README.md",
        "canonical",
        P3_GATE_PROMPT_MANIFEST_FILENAME,
        *RELEASE_PROMPT_FILENAMES,
    }
    assert not stale.exists()
    p4_snapshot = prompt_root / "canonical/p4/direct/en/prompt.yaml"
    assert p4_snapshot.read_bytes() == (
        REPO_ROOT / "configs/prompts/p4/direct/en/prompt.yaml"
    ).read_bytes()
    direct = (prompt_root / "direct_en_v3.txt").read_text(encoding="utf-8")
    direct_zh = (prompt_root / "direct_zh_v3.txt").read_text(encoding="utf-8")
    conditioned = (prompt_root / "conditioned_en_v3.txt").read_text(encoding="utf-8")
    assert "{question}" in direct and "{prior_context}" in direct
    assert "{question}" in direct_zh and "{prior_context}" in direct_zh
    assert "一般医学和超声知识" in direct_zh
    assert "不要推断未显示的帧或未来帧" in direct_zh
    assert "{question}" in conditioned and "{prior_context}" in conditioned
    for filename in P3_GATE_RELEASE_PROMPT_FILENAMES:
        gate = (prompt_root / filename).read_text(encoding="utf-8")
        assert "{gate_question}" in gate and "{media_context}" in gate
    gate_manifest = json.loads(
        (prompt_root / P3_GATE_PROMPT_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert gate_manifest["answer_format"] == "binary_gate_json_v1"
    assert gate_manifest["media_policy"] == "full_prefix"
    assert len(gate_manifest["profiles"]) == 10
    assert {
        (profile["dataset_id"], profile["event_type"], profile["language"])
        for profile in gate_manifest["profiles"]
    } == {
        ("maternal_fetal_iugc2024", "standard_plane_onset", "en"),
        ("maternal_fetal_iugc2024", "standard_plane_onset", "zh"),
        ("brachial_plexus_us", "nerve_target_high_mask_area_onset", "en"),
        ("brachial_plexus_us", "nerve_target_high_mask_area_onset", "zh"),
        ("busv_breastvid", "single_instance_high_bbox_area_onset", "en"),
        ("busv_breastvid", "single_instance_high_bbox_area_onset", "zh"),
        ("busv_breastvid", "multi_instance_first_confirmed_window", "en"),
        ("busv_breastvid", "multi_instance_first_confirmed_window", "zh"),
        ("thyroid_cine_clip", "lesion_high_mask_area_onset", "en"),
        ("thyroid_cine_clip", "lesion_high_mask_area_onset", "zh"),
    }


def test_p3_runtime_resource_sanitization_and_gzip_are_deterministic(
    tmp_path: Path,
) -> None:
    source = {
        "frame_path": "p3_assets/frames/example.png",
        "source_media_path": "data/raw/example/video.mp4",
        "nested": ["Ultrasound video dataset/private/source.mp4"],
    }
    sanitized = _sanitize_internal_strings(source)
    serialized = json.dumps(sanitized, sort_keys=True)

    assert sanitized["frame_path"] == source["frame_path"]
    assert sanitized["source_media_path"].startswith("release_redacted:")
    assert all(token not in serialized for token in P3_RUNTIME_FORBIDDEN_TOKENS)
    assert sanitized == _sanitize_internal_strings(source)

    first = tmp_path / "first.json.gz"
    second = tmp_path / "second.json.gz"
    payload = serialized.encode("utf-8")
    _write_gzip_bytes(first, payload)
    _write_gzip_bytes(second, payload)

    assert first.read_bytes() == second.read_bytes()
    with gzip.open(first, "rb") as handle:
        assert handle.read() == payload


def test_release_validator_scans_decompressed_p3_resources(tmp_path: Path) -> None:
    validator = _load_script("validate_test_release.py")
    resource = tmp_path / "resource.jsonl.gz"
    _write_gzip_bytes(resource, b'{"path":"data/raw/private/frame.png"}\n')

    assert validator._forbidden_gzip_token(resource) == "data/raw/"


def test_p3_runtime_dependencies_are_rewritten_to_public_ids() -> None:
    row = {
        "qa_id": "internal_s2",
        "depends_on": ["internal_s1"],
        "context_from": ["internal_s1"],
    }
    mapping = {
        "internal_s1": "p3_000001__s1",
        "internal_s2": "p3_000001__s2",
    }

    _rewrite_public_dependencies(row, mapping)

    assert row["depends_on"] == ["p3_000001__s1"]
    assert row["context_from"] == ["p3_000001__s1"]


def test_p3_runtime_resource_paths_are_condition_independent(tmp_path: Path) -> None:
    frame_manifest = (
        "data/manifests/frames_v1/brachial_plexus_us/frame_index.jsonl"
    )
    release_resource = (
        "evaluation/p3_runtime/resources/brachial_plexus_us_frames.jsonl.gz"
    )
    path_map = _release_path_map(
        asset_rows=[
            {
                "workspace_path": "p3_assets/frames/example.png",
                "release_path": "media/example.png",
            }
        ],
        resource_rows=[
            {
                "role": "brachial_plexus_us_frames",
                "release_path": release_resource,
            }
        ],
    )

    rewritten = [
        _rewrite_paths(
            {"frame_manifest": frame_manifest},
            workspace=tmp_path / condition,
            repo_root=tmp_path,
            release_prefix="data/releases/uteval_v1.5_test_public",
            source_path_map=path_map,
        )
        for condition in ("direct", "model_conditioned")
    ]

    expected = f"data/releases/uteval_v1.5_test_public/{release_resource}"
    assert rewritten == [{"frame_manifest": expected}, {"frame_manifest": expected}]


def test_public_scorer_keeps_missing_in_denominator_and_free_text_unscored(
    tmp_path: Path,
) -> None:
    scorer = _load_script("score_test_release.py")
    release = tmp_path / "release"
    questions = [
        {
            "qa_id": "qa_000001", "dataset_id": "d", "protocol": "P1", "stage": "S1",
            "response_type": "single_choice", "choices": {"A": "yes", "B": "no"},
        },
        {
            "qa_id": "qa_000002", "dataset_id": "d", "protocol": "P2", "stage": "S2",
            "response_type": "numeric_interval", "choices": {"A": "0-1", "B": "1-2"},
        },
        {
            "qa_id": "qa_000003", "dataset_id": "d", "protocol": "P1", "stage": "S5",
            "response_type": "free_text", "choices": {},
        },
    ]
    gold = [
        {"qa_id": "qa_000001", "response_type": "single_choice", "answer": "A"},
        {"qa_id": "qa_000002", "response_type": "numeric_interval", "answer": "B"},
        {"qa_id": "qa_000003", "response_type": "free_text", "reference_answer": "reference"},
    ]
    _write_jsonl(release / "questions/test.en.jsonl", questions)
    _write_jsonl(release / "gold/answers.en.jsonl", gold)
    _write_jsonl(release / "gold/p3_events.jsonl", [])
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(
        predictions,
        [{"qa_id": "qa_000001", "prediction": "a", "status": "answered"}],
    )

    metrics, results = scorer.score_release(release, "en", predictions)

    assert metrics["overall"]["objective_count"] == 2
    assert metrics["overall"]["correct_count"] == 1
    assert metrics["overall"]["accuracy"] == 0.5
    assert metrics["overall"]["free_text_requires_judge_count"] == 1
    assert [row["status"] for row in results] == ["answered", "missing", "missing"]
    assert results[-1]["unscored_reason"] == "requires_rubric_judge"


def test_release_scorer_maps_gold_into_compiled_choice_order(tmp_path: Path) -> None:
    scorer = _load_script("score_test_release.py")
    release = tmp_path / "release"
    questions = [
        {
            "qa_id": "qa_000001", "dataset_id": "d", "protocol": "P1", "stage": "S1",
            "response_type": "single_choice", "choices": {"A": "yes", "B": "no"},
        },
    ]
    gold = [
        {"qa_id": "qa_000001", "response_type": "single_choice", "answer": "A"},
    ]
    _write_jsonl(release / "questions/test.en.jsonl", questions)
    _write_jsonl(release / "gold/answers.en.jsonl", gold)
    _write_jsonl(release / "gold/p3_events.jsonl", [])
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(
        predictions,
        [{"qa_id": "qa_000001", "prediction": "B", "status": "answered"}],
    )

    metrics, results = scorer.score_release(
        release,
        "en",
        predictions,
        displayed_choices_by_qa={"qa_000001": {"A": "no", "B": "yes"}},
    )

    assert metrics["overall"]["accuracy"] == 1.0
    assert results[0]["gold_answer"] == "B"
    assert results[0]["correct"] is True
