"""Build and load reproducible run configurations."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from usvqa.runtime.benchmark_loader import (
    BenchmarkLoader,
    is_chain_anchor_record,
    record_stage,
)
from usvqa.release.identity import validate_identity
from usvqa.runtime.hashing import canonical_digest, sha256_file
from usvqa.runtime.schemas import validate_contract

from .config_layout import load_model_profile, load_suite_config
from .prompts import P3GatePromptTemplate, PromptTemplate
from .selection import validate_selection_manifest


def load_yaml_object(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML document must be an object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
            rows.append(row)
    return rows


def suite_prompt_config_path(
    suite: dict[str, Any], protocol: str, reasoning_mode: str
) -> str:
    """Resolve a protocol-specific prompt without changing legacy suite behavior."""
    prompts = suite["prompts"]
    overrides = prompts.get("protocol_overrides", {})
    protocol_prompts = overrides.get(protocol, {})
    return str(protocol_prompts.get(reasoning_mode, prompts[reasoning_mode]))


def build_release_run_config(
    *,
    repo_root: Path,
    run_id: str,
    output_dir: Path,
    suite_path: Path,
    release_loader: Any,
    selection_manifest_path: Path,
    model_config_path: Path,
    protocol: str,
    reasoning_mode: str,
    dynamic_records: list[Any] | None = None,
    dynamic_qa_source_path: Path | None = None,
    p3_gate_run_digest: str | None = None,
    direct_anchor: dict[str, Any] | None = None,
    eligible_chain_ids: set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], PromptTemplate, list[str]]:
    """Build one identity-complete static or release-materialized run."""
    repo_root = repo_root.resolve()
    if protocol not in {"P1", "P2", "P3", "P4"}:
        raise ValueError("Release run supports only P1, P2, P3, or P4")
    suite_path = _repo_path(repo_root, str(suite_path))
    suite = load_suite_config(repo_root, suite_path)
    if reasoning_mode not in suite["reasoning_modes"][protocol]:
        raise ValueError(
            f"Suite {suite['suite_id']} does not allow {reasoning_mode} for {protocol}"
        )
    if protocol == "P4" and reasoning_mode == "gold_conditioned":
        raise ValueError("P4 does not support gold_conditioned")
    if reasoning_mode == "model_conditioned" and direct_anchor is None:
        raise ValueError("Model-conditioned release runs require a Direct anchor")
    if reasoning_mode != "model_conditioned" and direct_anchor is not None:
        raise ValueError("Only Model-conditioned runs may reference a Direct anchor")
    if eligible_chain_ids is not None and not (
        reasoning_mode == "model_conditioned" and protocol == "P4"
    ):
        raise ValueError("A Direct W1 cohort is valid only for Model-conditioned P4")
    if (
        protocol == "P3"
        and reasoning_mode == "model_conditioned"
        and direct_anchor is not None
        and direct_anchor.get("p3_gate_run_digest") != p3_gate_run_digest
    ):
        raise ValueError("P3 Direct anchor and Model run use different gate materializations")

    selection_path = _repo_path(repo_root, str(selection_manifest_path))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict):
        raise ValueError("Selection manifest must be a JSON object")
    validate_selection_manifest(
        repo_root=repo_root,
        release=release_loader.manifest,
        manifest=selection,
    )
    if selection["suite_id"] != suite["suite_id"]:
        raise ValueError("Selection suite differs from requested suite")
    if protocol not in selection["protocols"]:
        raise ValueError(f"Selection does not include protocol {protocol}")

    model_path = _repo_path(repo_root, str(model_config_path))
    model_runtime, model_profile, provider_profile = load_model_profile(
        repo_root, model_path
    )
    if protocol not in model_profile["capabilities"]["eligible_protocols"]:
        raise ValueError(
            f"Model {model_profile['model_id']} is not eligible for {protocol}"
        )
    if (
        suite["purpose"] == "formal"
        and model_profile["capabilities"]["status"] != "verified"
    ):
        raise ValueError(
            f"Formal run requires verified capabilities: {model_profile['model_id']}"
        )

    configured_prompt_path = _repo_path(
        repo_root,
        suite_prompt_config_path(suite, protocol, reasoning_mode),
    )
    prompt_relative = configured_prompt_path.relative_to(
        repo_root / "configs/prompts"
    )
    prompt_config_path = (
        release_loader.release_root
        / "evaluation/prompts/canonical"
        / prompt_relative
    )
    prompt_config = load_yaml_object(prompt_config_path)
    if prompt_config.get("language") != "en":
        raise ValueError("Active release run prompt must be English")
    if prompt_config.get("reasoning_mode") != reasoning_mode:
        raise ValueError("Prompt reasoning mode differs from requested run")
    configured_protocol = prompt_config.get("protocol")
    if configured_protocol is not None and configured_protocol != protocol:
        raise ValueError("Protocol-specific prompt differs from requested protocol")
    if suite["purpose"] == "formal" and prompt_config.get("status") != "final":
        raise ValueError("Formal run requires a finalized prompt configuration")
    template_relative = Path(str(prompt_config["template_path"])).relative_to(
        "configs/prompts"
    )
    prompt_path = (
        release_loader.release_root
        / "evaluation/prompts/canonical"
        / template_relative
    )
    prompt_template = PromptTemplate.load(
        str(prompt_config["template_id"]),
        prompt_path,
        "en",
        reasoning_mode,
    )

    dynamic_source_path: Path | None = None
    if protocol == "P3":
        if (
            dynamic_records is None
            or dynamic_qa_source_path is None
            or not p3_gate_run_digest
        ):
            raise ValueError("P3 release run requires materialized records and a gate digest")
        selected_p3_ids = set(str(value) for value in selection["p3_ids"])
        records = list(dynamic_records)
        if any(
            str(record.data.get("p3_instance_id")) not in selected_p3_ids
            for record in records
        ):
            raise ValueError("Materialized P3 records differ from the frozen selection")
        dynamic_source_path = dynamic_qa_source_path.resolve()
        source_paths = {record.source_path.resolve() for record in records}
        if source_paths and source_paths != {dynamic_source_path}:
            raise ValueError("Materialized P3 records must share one frozen source file")
        qa_ids = [record.qa_id for record in records]
    else:
        if (
            dynamic_records is not None
            or dynamic_qa_source_path is not None
            or p3_gate_run_digest is not None
        ):
            raise ValueError("Dynamic P3 inputs are not valid for a static release run")
        selected_ids = set(str(value) for value in selection["qa_ids"])
        records = release_loader.select_records(
            datasets=selection["datasets"],
            splits=["test"],
            protocols=[protocol],
            stages=selection["stages"],
            response_types=selection["response_types"],
        )
        qa_ids = [record.qa_id for record in records if record.qa_id in selected_ids]
    if reasoning_mode != "direct":
        qa_ids = [
            record.qa_id
            for record in records
            if record.qa_id in set(qa_ids)
            and not is_chain_anchor_record(record.data)
            and (
                eligible_chain_ids is None
                or str(record.data["chain_id"]) in eligible_chain_ids
            )
        ]
    if not qa_ids and protocol != "P3":
        raise ValueError(f"Selection contains no runnable {protocol} questions")
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError("Selected release QA IDs are not unique")

    commit, dirty = _git_state(repo_root)
    if suite["purpose"] == "formal" and dirty:
        raise ValueError("Formal run requires a clean Git worktree")
    release = release_loader.manifest
    identity = {
        "benchmark_version": "1.5",
        "git_commit": commit,
        "data_release_digest": str(release["data_release_digest"]),
        "schema_digest": str(release["schema_digest"]),
        "prompt_bundle_digest": str(release["prompt_bundle_digest"]),
        "selection_digest": str(selection["selection_digest"]),
        "scorer_digest": str(release["scorer_digest"]),
    }
    validate_identity(identity)
    cache = dict(suite["runtime"]["cache"])
    cache["namespace"] = str(cache["namespace"]).format(run_id=run_id)
    model_runtime.update(
        {
            "profile_id": str(model_profile["model_id"]),
            "profile_path": _relative_repo_path(repo_root, model_path),
            "profile_digest": sha256_file(model_path),
            "provider_config_digest": sha256_file(
                _repo_path(repo_root, str(model_profile["provider_config"]))
            ),
            "provider_class": str(provider_profile["provider_class"]),
            "category": str(model_profile["category"]),
            "display_name": str(model_profile["display_name"]),
        }
    )
    qa_source_digest = (
        sha256_file(dynamic_source_path)
        if dynamic_source_path is not None
        else release_loader.qa_source_digest()
    )
    run_config = {
        "schema_version": "2.0",
        "run_id": run_id,
        "created_at": _now(),
        "benchmark": {
            "name": "online_ultrasound_video_understanding",
            "version": "1.5",
            "qa_source_digest": qa_source_digest,
            "release_root": _relative_repo_path(repo_root, release_loader.release_root),
            "release_status": str(release["release_status"]),
            "identity": identity,
        },
        "code": {"git_commit": commit, "dirty_worktree": dirty},
        "selection": {
            "datasets": list(selection["datasets"]),
            "splits": ["test"],
            "protocols": [protocol],
            "stages": list(selection["stages"]),
            "suite_manifest": _relative_repo_path(repo_root, suite_path),
            "purpose": str(suite["purpose"]),
            "language": "en",
            "max_videos": None,
            "response_types": list(selection["response_types"]),
            "selection_manifest": _relative_repo_path(repo_root, selection_path),
            "selection_digest": str(selection["selection_digest"]),
            "qa_ids_digest": canonical_digest(qa_ids),
            "p3_ids_digest": canonical_digest(selection["p3_ids"]),
        },
        "model": model_runtime,
        "prompt": {
            "template_id": prompt_template.template_id,
            "template_digest": prompt_template.digest,
            "language": "en",
            "reasoning_mode": reasoning_mode,
            "answer_format": str(prompt_config["answer_format"]),
        },
        "output_policy": dict(suite["runtime"]["output_policy"]),
        "input_policy": dict(suite["runtime"]["input_policy"]),
        "failure_policy": dict(suite["runtime"]["failure_policy"]),
        "cache": cache,
        "output_dir": _relative_repo_path(repo_root, output_dir),
        "random_seed": int(suite["runtime"]["random_seed"]),
    }
    if dynamic_source_path is not None:
        run_config["benchmark"]["dynamic_qa_source"] = _relative_repo_path(
            repo_root, dynamic_source_path
        )
        run_config["selection"]["p3_gate_run_digest"] = p3_gate_run_digest
    if direct_anchor is not None:
        run_config["direct_anchor"] = dict(direct_anchor)
    validate_contract(repo_root, "run_config", run_config)
    _validate_output_contract(run_config)
    return run_config, suite, prompt_template, qa_ids


def build_run_config(
    *,
    repo_root: Path,
    run_id: str,
    output_dir: Path,
    pilot_path: Path,
    loader: BenchmarkLoader,
    model_config_path: Path | None = None,
    prompt_config_path: Path | None = None,
    release_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], PromptTemplate]:
    pilot = load_yaml_object(pilot_path)
    model_path = model_config_path or _repo_path(repo_root, str(pilot["model_config"]))
    prompt_config_path = prompt_config_path or _repo_path(repo_root, str(pilot["prompt_config"]))
    model_path = model_path if model_path.is_absolute() else repo_root / model_path
    prompt_config_path = (
        prompt_config_path if prompt_config_path.is_absolute() else repo_root / prompt_config_path
    )
    model = load_yaml_object(model_path)
    prompt_config = load_yaml_object(prompt_config_path)
    prompt_path = _repo_path(repo_root, str(prompt_config["template_path"]))
    prompt_template = PromptTemplate.load(
        str(prompt_config["template_id"]),
        prompt_path,
        str(prompt_config["language"]),
        str(prompt_config["reasoning_mode"]),
    )
    if loader.language != prompt_template.language:
        raise ValueError(
            f"Benchmark language {loader.language} differs from prompt language "
            f"{prompt_template.language}"
        )
    selection_spec = pilot["selection"]
    output_relative = _relative_repo_path(repo_root, output_dir)
    pilot_relative = _relative_repo_path(repo_root, pilot_path)
    commit, dirty = _git_state(repo_root)
    cache = dict(pilot["cache"])
    cache["namespace"] = str(cache["namespace"]).format(run_id=run_id)
    output_policy = pilot.get("output_policy")
    run_config = {
        "schema_version": "1.1" if output_policy is not None else "1.0",
        "run_id": run_id,
        "created_at": _now(),
        "benchmark": {
            "name": "online_ultrasound_video_understanding",
            "version": loader.benchmark_version,
            "qa_source_digest": loader.qa_source_digest(),
        },
        "code": {"git_commit": commit, "dirty_worktree": dirty},
        "selection": {
            "datasets": list(selection_spec["datasets"]),
            "splits": list(selection_spec["splits"]),
            "protocols": list(selection_spec["protocols"]),
            "stages": list(selection_spec["stages"]),
            "pilot_manifest": pilot_relative,
            "max_videos": selection_spec.get("max_videos"),
            "response_types": list(
                selection_spec.get("response_types", ["single_choice", "numeric_interval"])
            ),
        },
        "model": model,
        "prompt": {
            "template_id": prompt_template.template_id,
            "template_digest": prompt_template.digest,
            "language": str(prompt_config["language"]),
            "reasoning_mode": str(prompt_config["reasoning_mode"]),
            "answer_format": str(prompt_config["answer_format"]),
        },
        "input_policy": pilot["input_policy"],
        "failure_policy": pilot["failure_policy"],
        "cache": cache,
        "output_dir": output_relative,
        "random_seed": int(pilot["random_seed"]),
    }
    if output_policy is not None:
        run_config["output_policy"] = dict(output_policy)
    if release_root is not None:
        run_config["benchmark"]["release_root"] = _relative_repo_path(repo_root, release_root)
    validate_contract(repo_root, "run_config", run_config)
    _validate_output_contract(run_config)
    return run_config, pilot, prompt_template


def load_run_config(repo_root: Path, run_dir: Path) -> dict[str, Any]:
    config = load_yaml_object(run_dir / "run_config.yaml")
    validate_contract(repo_root, "run_config", config)
    _validate_output_contract(config)
    return config


def prompt_for_run_config(repo_root: Path, run_config: dict[str, Any]) -> PromptTemplate:
    template_id = str(run_config["prompt"]["template_id"])
    release_relative = run_config.get("benchmark", {}).get("release_root")
    prompt_root = (
        repo_root / str(release_relative) / "evaluation/prompts/canonical"
        if release_relative
        else repo_root / "configs/prompts"
    )
    registry = load_yaml_object(prompt_root / "registry.yaml")
    matches = [entry for entry in registry["entries"] if entry["template_id"] == template_id]
    if len(matches) > 1:
        raise ValueError(f"Duplicate prompt template ID: {template_id}")
    if release_relative:
        if not matches:
            raise ValueError(f"Release prompt registry has no template: {template_id}")
        relative = Path(str(matches[0]["config_path"])).relative_to("configs/prompts")
        config_path = prompt_root / relative
    else:
        config_path = (
            _repo_path(repo_root, str(matches[0]["config_path"])) if matches
            else repo_root
            / "configs"
            / "eval"
            / "legacy"
            / "prompts"
            / f"{template_id}.yaml"
        )
    prompt_config = load_yaml_object(config_path)
    if release_relative:
        relative = Path(str(prompt_config["template_path"])).relative_to("configs/prompts")
        prompt_path = prompt_root / relative
    else:
        prompt_path = _repo_path(repo_root, str(prompt_config["template_path"]))
    template = PromptTemplate.load(
        template_id,
        prompt_path,
        str(run_config["prompt"]["language"]),
        str(run_config["prompt"]["reasoning_mode"]),
    )
    if template.digest != run_config["prompt"]["template_digest"]:
        raise ValueError("Prompt template has changed since this run was compiled")
    return template


def load_p3_gate_prompt(
    repo_root: Path,
    config_path: Path | None = None,
) -> P3GatePromptTemplate:
    path = config_path or repo_root / "configs/eval/legacy/prompts/p3_gate_zh_v1.yaml"
    path = path if path.is_absolute() else repo_root / path
    config = load_yaml_object(path)
    answer_format = str(config.get("answer_format", ""))
    supported_answer_formats = {
        "binary_gate_choice_id_v1",
        "binary_gate_choice_xy_id_v1",
        "binary_gate_json_v1",
        "binary_gate_label_v1",
    }
    if answer_format not in supported_answer_formats:
        raise ValueError(
            "P3 gate prompt must use one of "
            f"{sorted(supported_answer_formats)}, got {answer_format!r}"
        )
    if config.get("media_policy") != "full_prefix":
        raise ValueError("P3 gate prompt must use full_prefix media")
    language = str(config.get("language", "zh"))
    template_path = _repo_path(repo_root, str(config["template_path"]))
    return P3GatePromptTemplate.load(
        str(config["template_id"]),
        template_path,
        language,
        answer_format,
    )


def write_run_config(path: Path, run_config: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(run_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _validate_output_contract(run_config: dict[str, Any]) -> None:
    output_policy = run_config.get("output_policy")
    answer_format = str(run_config["prompt"]["answer_format"])
    if output_policy is None:
        if answer_format != "single_choice_json_v1":
            raise ValueError(
                "Legacy free-text decoding requires single_choice_json_v1 prompt output"
            )
        return
    choice_policy = {
        "decoding": "constrained_choice_v1",
        "serialization": "single_choice_json_v1",
    }
    free_text_policy = {
        "decoding": "free_text_v1",
        "serialization": "raw_text_v1",
    }
    if output_policy == choice_policy and answer_format != "single_choice_id_v1":
        raise ValueError(
            "constrained_choice_v1 requires a single_choice_id_v1 prompt"
        )
    if output_policy == free_text_policy and answer_format != "free_text_v1":
        raise ValueError("free_text_v1 requires a free_text_v1 prompt")
    if output_policy not in (choice_policy, free_text_policy):
        raise ValueError(f"Unsupported output policy: {output_policy}")


def _repo_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _relative_repo_path(repo_root: Path, path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"Run paths must stay below the repository: {resolved}") from error


def _git_state(repo_root: Path) -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
