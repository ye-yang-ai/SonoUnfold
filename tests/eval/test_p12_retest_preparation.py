from __future__ import annotations

import json
import runpy
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts/eval/prepare_p12_public_reuse.py"
)


def _script_namespace() -> dict:
    return runpy.run_path(str(SCRIPT))


def test_prepare_target_runs_can_limit_preparation_to_direct(
    tmp_path: Path, monkeypatch,
) -> None:
    namespace = _script_namespace()
    prepare = namespace["_prepare_target_runs"]
    prepare.__globals__["REPO_ROOT"] = tmp_path
    prepare.__globals__["MODEL_CONFIGS"] = {"model": Path("model.yaml")}
    calls: list[list[str]] = []

    monkeypatch.setattr(
        prepare.__globals__["subprocess"],
        "run",
        lambda command, **kwargs: calls.append(command),
    )

    prepare("retest", ("model",), modes=("direct",))

    assert len(calls) == 2
    assert all(command[command.index("--reasoning-mode") + 1] == "direct" for command in calls)
    assert {command[command.index("--protocol") + 1] for command in calls} == {"P1", "P2"}


def test_prepare_conditioned_runs_requires_audited_direct_anchors(
    tmp_path: Path, monkeypatch,
) -> None:
    namespace = _script_namespace()
    prepare = namespace["_prepare_conditioned_runs"]
    prepare.__globals__["REPO_ROOT"] = tmp_path
    prepare.__globals__["MODEL_CONFIGS"] = {"model": Path("model.yaml")}
    validated: list[Path] = []
    calls: list[list[str]] = []
    prepare.__globals__["_validate_direct_anchor"] = validated.append
    monkeypatch.setattr(
        prepare.__globals__["subprocess"],
        "run",
        lambda command, **kwargs: calls.append(command),
    )

    prepare(
        experiment_id="retest",
        direct_experiment_id="anchors",
        models=("model",),
    )

    assert len(validated) == 2
    assert len(calls) == 2
    assert all(
        command[command.index("--reasoning-mode") + 1] == "model_conditioned"
        for command in calls
    )
    assert all("--direct-anchor-run-dir" in command for command in calls)


def test_validate_direct_anchor_rejects_nonpassed_audit(tmp_path: Path) -> None:
    validate = _script_namespace()["_validate_direct_anchor"]
    for name in (
        "run_config.yaml",
        "compiled_inputs.jsonl",
        "predictions.jsonl",
        "metrics.json",
    ):
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "run_manifest.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    (tmp_path / "audit_report.json").write_text(
        json.dumps({"status": "failed"}), encoding="utf-8"
    )

    try:
        validate(tmp_path)
    except ValueError as error:
        assert "not completed and audited" in str(error)
    else:
        raise AssertionError("nonpassed Direct anchor was accepted")


def test_base_item_digest_uses_media_content_identity() -> None:
    digest = _script_namespace()["_base_item_digest"]
    item = {
        "model_input": {
            "conditioned_context": None,
            "media": [
                {
                    "path": "data/releases/full/media/video.mp4",
                    "content_digest": "abc123",
                    "role": "current",
                    "sequence_index": 0,
                }
            ],
        },
        "audit": {
            "input_digest": "input",
            "conditioned_context_digest": None,
        },
    }
    relocated = json.loads(json.dumps(item))
    relocated["model_input"]["media"][0]["path"] = (
        "data/releases/public/media/video.mp4"
    )
    changed = json.loads(json.dumps(relocated))
    changed["model_input"]["media"][0]["content_digest"] = "different"

    assert digest(item) == digest(relocated)
    assert digest(item) != digest(changed)


def test_portable_request_condition_ignores_release_bundle_digest() -> None:
    portable = _script_namespace()["_portable_request_condition"]
    config = {
        "benchmark": {"version": "1.5", "qa_source_digest": "full"},
        "model": {
            "provider": "local_transformers",
            "name": "model",
            "requested_version": "revision",
            "input_transport": "native_video",
            "temperature": 0.0,
            "max_output_tokens": 64,
        },
        "prompt": {
            "template_id": "direct",
            "template_digest": "prompt",
            "language": "en",
            "reasoning_mode": "direct",
            "answer_format": "single_choice_json",
        },
        "output_policy": {},
    }
    public_config = json.loads(json.dumps(config))
    public_config["benchmark"]["qa_source_digest"] = "public"
    item = {
        "item_id": "item",
        "qa_id": "qa",
        "audit": {"input_digest": "same-model-visible-input"},
    }

    assert portable(config, item) == portable(public_config, item)
