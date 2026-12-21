from __future__ import annotations

import json
from pathlib import Path

import pytest

import usvqa.eval.anchors as anchors
from usvqa.runtime.hashing import sha256_file


IDENTITY = {
    "benchmark_version": "1.5",
    "data_release_digest": "a" * 64,
    "schema_digest": "b" * 64,
    "prompt_bundle_digest": "c" * 64,
    "selection_digest": "selection",
    "scorer_digest": "d" * 64,
}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def _direct_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, stage: str = "S1"
):
    run_dir = tmp_path / "direct"
    run_dir.mkdir()
    config = {
        "run_id": "direct-run",
        "prompt": {"reasoning_mode": "direct", "language": "en"},
        "selection": {"protocols": ["P1"], "selection_digest": "selection"},
        "model": {"profile_digest": "profile"},
        "input_policy": {"media": "frozen"},
        "benchmark": {"identity": IDENTITY},
    }
    item = {
        "item_id": f"item-{stage.lower()}",
        "qa_id": f"qa-{stage.lower()}",
        "routing": {"protocol": "P1", "stage": stage, "chain_id": "chain-1"},
        "audit": {
            "input_digest": "input-digest",
            "source_record_digest": "source-digest",
        },
    }
    prediction = {
        "run_id": "direct-run",
        "item_id": f"item-{stage.lower()}",
        "qa_id": f"qa-{stage.lower()}",
        "input_digest": "input-digest",
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    (run_dir / "run_config.yaml").write_text("fixture\n", encoding="utf-8")
    _write_jsonl(run_dir / "compiled_inputs.jsonl", [item])
    _write_jsonl(run_dir / "predictions.jsonl", [prediction])
    monkeypatch.setattr(anchors, "load_run_config", lambda *_: config)
    monkeypatch.setattr(anchors, "validate_contract", lambda *_: None)
    source = type(
        "Source",
        (),
        {
            "source_digest": "source-digest",
            "data": {
                "chain_id": "chain-1",
                "protocol": "P1",
                "skill": stage,
                "depends_on": [],
            },
        },
    )()
    return run_dir, config, item, prediction, {f"qa-{stage.lower()}": source}


def _write_passed_audit(run_dir: Path) -> None:
    artifacts = {
        name: sha256_file(run_dir / name)
        for name in (
            "run_manifest.json",
            "run_config.yaml",
            "compiled_inputs.jsonl",
            "predictions.jsonl",
        )
    }
    (run_dir / "audit_report.json").write_text(
        json.dumps(
            {"run_id": "direct-run", "status": "passed", "artifact_digests": artifacts}
        ),
        encoding="utf-8",
    )


def _load(run_dir: Path, source_by_qa: dict):
    return anchors.load_direct_anchor(
        repo_root=run_dir.parent,
        run_dir=run_dir,
        protocol="P1",
        model_profile_digest="profile",
        selection_digest="selection",
        source_by_qa=source_by_qa,
        expected_identity=IDENTITY,
        expected_input_policy={"media": "frozen"},
        expected_language="en",
    )


def test_direct_anchor_requires_passed_artifact_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, _, _, _, source_by_qa = _direct_fixture(tmp_path, monkeypatch)

    with pytest.raises(FileNotFoundError, match="audit_report"):
        _load(run_dir, source_by_qa)

    _write_passed_audit(run_dir)
    loaded = _load(run_dir, source_by_qa)
    assert loaded.metadata["anchor_stage"] == "S1"


def test_direct_anchor_accepts_chain_root_that_starts_at_s2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, _, _, _, source_by_qa = _direct_fixture(
        tmp_path, monkeypatch, stage="S2"
    )
    _write_passed_audit(run_dir)

    loaded = _load(run_dir, source_by_qa)

    assert loaded.metadata["anchor_stage"] == "S2"
    assert [item["routing"]["stage"] for item in loaded.items] == ["S2"]


def test_direct_anchor_rejects_post_audit_prediction_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, _, _, prediction, source_by_qa = _direct_fixture(tmp_path, monkeypatch)
    _write_passed_audit(run_dir)
    prediction["prediction"] = "X"
    _write_jsonl(run_dir / "predictions.jsonl", [prediction])

    with pytest.raises(ValueError, match="not covered by its passed audit"):
        _load(run_dir, source_by_qa)


def test_gold_anchor_selection_accepts_a_chain_root_named_s2() -> None:
    root = {
        "item_id": "root",
        "qa_id": "qa-root",
        "routing": {"chain_id": "chain-1", "stage": "S2"},
    }
    downstream = {
        "item_id": "downstream",
        "qa_id": "qa-downstream",
        "routing": {"chain_id": "chain-1", "stage": "S3"},
    }
    root_source = type(
        "Source",
        (),
        {
            "data": {
                "chain_id": "chain-1",
                "protocol": "P3",
                "skill": "S2",
                "depends_on": [],
            }
        },
    )()
    downstream_source = type(
        "Source",
        (),
        {
            "data": {
                "chain_id": "chain-1",
                "protocol": "P3",
                "skill": "S3",
                "depends_on": ["qa-root"],
            }
        },
    )()

    selected = anchors.select_gold_anchor_items(
        compiled_items=[root, downstream],
        downstream_items=[downstream],
        source_by_qa={
            "qa-root": root_source,
            "qa-downstream": downstream_source,
        },
    )

    assert selected == [root]


def test_gold_anchor_is_pinned_by_run_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "gold"
    run_dir.mkdir()
    item = {
        "item_id": "gold-s1",
        "qa_id": "qa-s1",
        "routing": {"protocol": "P1", "stage": "S1", "chain_id": "chain-1"},
        "audit": {
            "reasoning_mode": "gold_conditioned",
            "input_digest": "input-digest",
            "source_record_digest": "source-digest",
        },
    }
    anchor_path = run_dir / "anchor_inputs.jsonl"
    _write_jsonl(anchor_path, [item])
    metadata = anchors.gold_anchor_metadata(anchor_path, [item])
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"gold_anchor": metadata}), encoding="utf-8"
    )
    monkeypatch.setattr(anchors, "validate_contract", lambda *_: None)
    source = type(
        "Source",
        (),
        {
            "source_digest": "source-digest",
            "data": {
                "chain_id": "chain-1",
                "protocol": "P1",
                "skill": "S1",
                "depends_on": [],
            },
        },
    )()

    loaded = anchors.load_gold_anchor(
        repo_root=tmp_path,
        run_dir=run_dir,
        source_by_qa={"qa-s1": source},
        protocol="P1",
    )
    assert loaded == [item]

    item["audit"]["input_digest"] = "changed"
    _write_jsonl(anchor_path, [item])
    with pytest.raises(ValueError, match="changed after run preparation"):
        anchors.load_gold_anchor(
            repo_root=tmp_path,
            run_dir=run_dir,
            source_by_qa={"qa-s1": source},
            protocol="P1",
        )
