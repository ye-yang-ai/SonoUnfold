import pytest

from usvqa.release.identity import bundle_manifest, validate_identity, verify_bundle


def test_identity_rejects_legacy_missing_and_malformed_fields():
    identity = {"benchmark_version": "1.5", "git_commit": "a" * 40,
                **{key: "b" * 64 for key in ("data_release_digest", "schema_digest",
                   "prompt_bundle_digest", "selection_digest", "scorer_digest")}}
    validate_identity(identity)
    for bad in ({**identity, "benchmark_version": "1.4"},
                {**identity, "git_commit": "abc"},
                {**identity, "selection_digest": ""}):
        with pytest.raises(ValueError):
            validate_identity(bad)


def test_bundle_digest_reproducible_and_detects_mutation(tmp_path):
    (tmp_path / "a").write_text("a", encoding="utf-8")
    (tmp_path / "b").write_text("b", encoding="utf-8")
    manifest = bundle_manifest(tmp_path, ["b", "a"])
    assert manifest == bundle_manifest(tmp_path, ["a", "b"])
    verify_bundle(tmp_path, manifest)
    (tmp_path / "a").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_bundle(tmp_path, manifest)
    with pytest.raises(ValueError):
        bundle_manifest(tmp_path, ["../outside"])
    with pytest.raises(ValueError):
        bundle_manifest(tmp_path, ["b", "b"])


def test_verified_identity_rejects_missing_bundle_omitted_members_and_tampering(tmp_path):
    from usvqa.release.identity import DIGEST_FIELDS, build_identity, verify_identity
    for i, field in enumerate(DIGEST_FIELDS):
        (tmp_path / (field + ".txt")).write_text(str(i), encoding="utf-8")
    members = {field: [field + ".txt"] for field in DIGEST_FIELDS}
    bundles = {field: bundle_manifest(tmp_path, members[field]) for field in DIGEST_FIELDS}
    roots = {field: tmp_path for field in DIGEST_FIELDS}
    identity = build_identity("a" * 40, bundles)
    verify_identity(identity, bundles, roots, members)
    wrong_members = {**members, DIGEST_FIELDS[0]: ["unexpected.txt"]}
    with pytest.raises(ValueError, match="coverage"):
        verify_identity(identity, bundles, roots, wrong_members)
    with pytest.raises(ValueError, match="five"):
        verify_identity(identity, {}, roots, members)
    wrong_identity = {**identity, DIGEST_FIELDS[0]: "0" * 64}
    with pytest.raises(ValueError, match="does not match"):
        verify_identity(wrong_identity, bundles, roots, members)
    (tmp_path / (DIGEST_FIELDS[0] + ".txt")).write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        verify_identity(identity, bundles, roots, members)


def test_run_config_schema_accepts_complete_15_and_rejects_identity_mismatch(monkeypatch):
    import copy
    from pathlib import Path
    from types import SimpleNamespace
    from usvqa.eval.config import build_run_config
    from usvqa.runtime.schemas import validate_contract, ContractError
    root = Path(__file__).resolve().parents[2]
    loader = SimpleNamespace(language="en", benchmark_version="1.4", qa_source_digest=lambda: "0" * 64)
    # Construct a historical-shaped fixture without activating the retired 1.4 schema.
    import usvqa.eval.config as config_module
    monkeypatch.setattr(config_module, "validate_contract", lambda *args: None)
    config, _, _ = build_run_config(repo_root=root, run_id="identity-test",
        output_dir=root / "outputs/runs/identity-test-not-written",
        pilot_path=root / "configs/eval/legacy/pilots/p3_canonical_development_en.yaml", loader=loader)
    identity = {"benchmark_version": "1.5", "git_commit": "a" * 40,
                **{field: "b" * 64 for field in ("data_release_digest", "schema_digest", "prompt_bundle_digest", "selection_digest", "scorer_digest")}}
    config["benchmark"].update({"version": "1.5", "identity": identity, "release_root": "data/releases/current"})
    config["schema_version"] = "2.0"
    config["benchmark"]["release_status"] = "final"
    config["code"]["git_commit"] = identity["git_commit"]
    config["selection"].update({
        "suite_manifest": "configs/eval/suites/formal.yaml",
        "purpose": "formal",
        "language": "en",
        "selection_manifest": "selection.json",
        "selection_digest": identity["selection_digest"],
        "qa_ids_digest": "c" * 64,
        "p3_ids_digest": "d" * 64,
    })
    config["input_policy"].pop("p3_frame_count", None)
    validate_contract(root, "run_config", config)
    validate_contract(root, "benchmark_identity", identity)
    old = copy.deepcopy(config); old["benchmark"]["version"] = "1.4"
    with pytest.raises(ContractError):
        validate_contract(root, "run_config", old)
    wrong = copy.deepcopy(config); wrong["selection"]["selection_digest"] = "c" * 64
    with pytest.raises(ContractError, match="selection_digest"):
        validate_contract(root, "run_config", wrong)
    wrong = copy.deepcopy(config); del wrong["benchmark"]["identity"]["scorer_digest"]
    with pytest.raises(ContractError):
        validate_contract(root, "run_config", wrong)
    wrong = copy.deepcopy(config); wrong["input_policy"]["p3_frame_count"] = 8
    with pytest.raises(ContractError):
        validate_contract(root, "run_config", wrong)


def test_release_loader_requires_verified_15_complete_immutable_payload(tmp_path):
    import json
    from usvqa.release.runtime import TestReleaseLoader
    root = tmp_path / "release"; (root / "questions").mkdir(parents=True)
    question = root / "questions/test.en.jsonl"
    question.write_text("{}\n", encoding="utf-8")
    bundle = bundle_manifest(root, ["questions/test.en.jsonl"])
    manifest = {"benchmark_version": "1.5", "release_status": "final", "split": "test",
                "data_release_digest": bundle["digest"], "data_bundle": bundle}
    path = root / "release.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loader = TestReleaseLoader(tmp_path, root, "en")
    assert loader.benchmark_version == "1.5" and loader.split == "test"
    candidate = {**manifest, "release_status": "release_candidate"}
    path.write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(ValueError, match="not allowed"):
        TestReleaseLoader(tmp_path, root, "en")
    loader = TestReleaseLoader(
        tmp_path,
        root,
        "en",
        allowed_statuses=("release_candidate",),
    )
    assert loader.manifest["release_status"] == "release_candidate"
    legacy = {**manifest, "benchmark_version": "1.4"}
    path.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="1.5"):
        TestReleaseLoader(tmp_path, root, "en")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (root / "unlisted.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="complete payload"):
        TestReleaseLoader(tmp_path, root, "en")
    (root / "unlisted.txt").unlink()
    question.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        TestReleaseLoader(tmp_path, root, "en")


def test_release_builder_targets_15_and_requires_frozen_sources(tmp_path):
    from usvqa.release import builder
    assert builder.BENCHMARK_VERSION == "1.5"
    with pytest.raises(FileNotFoundError):
        builder.plan_release(tmp_path, tmp_path / "release", "test")
    with pytest.raises(FileNotFoundError):
        builder.build_release(tmp_path, tmp_path / "release", split="test")
    assert not (tmp_path / "release").exists()
