"""Load the active reusable evaluation configuration layout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from usvqa.runtime.schemas import validate_contract


ACTIVE_MODEL_ROOTS = {
    "open_source": Path("configs/eval/models/open_source"),
    "closed_source": Path("configs/eval/models/closed_source"),
}
ACTIVE_PROVIDER_ROOTS = {
    "local": Path("configs/eval/providers/local"),
    "api": Path("configs/eval/providers/api"),
}
ACTIVE_SUITE_ROOT = Path("configs/eval/suites")
CANONICAL_PROMPT_ROOT = Path("configs/prompts")


def load_yaml_object(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML document must be an object: {path}")
    return value


def load_suite_config(repo_root: Path, suite_path: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    path = _active_path(repo_root, suite_path, ACTIVE_SUITE_ROOT, "suite")
    suite = load_yaml_object(path)
    validate_contract(repo_root, "suite_config", suite)
    if suite["suite_id"] != suite["purpose"]:
        raise ValueError("Suite ID and purpose must match")
    statuses = set(suite["release_policy"]["allowed_statuses"])
    if suite["purpose"] == "formal" and statuses != {"final"}:
        raise ValueError("Formal suite must accept only final releases")
    if suite["purpose"] != "formal" and not statuses <= {"release_candidate", "final"}:
        raise ValueError("Development suite has an unsupported release status")
    for prompt_path in _suite_prompt_paths(suite["prompts"]):
        resolved = _repo_path(repo_root, Path(str(prompt_path)))
        if not resolved.is_relative_to(repo_root / CANONICAL_PROMPT_ROOT):
            raise ValueError(f"Suite prompt is outside configs/prompts: {prompt_path}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Suite prompt is missing: {resolved}")
    return suite


def _suite_prompt_paths(prompts: dict[str, Any]):
    for key, value in prompts.items():
        if key != "protocol_overrides":
            yield str(value)
            continue
        for protocol_prompts in value.values():
            if not isinstance(protocol_prompts, dict):
                raise ValueError("Protocol prompt override must be an object")
            yield from (str(path) for path in protocol_prompts.values())


def load_model_profile(
    repo_root: Path, model_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_root = repo_root.resolve()
    path = _repo_path(repo_root, model_path)
    roots = {key: repo_root / value for key, value in ACTIVE_MODEL_ROOTS.items()}
    model_class = next(
        (key for key, root in roots.items() if path.is_relative_to(root)), None
    )
    if model_class is None:
        raise ValueError(f"Model config is outside the active model roots: {path}")
    model = load_yaml_object(path)
    validate_contract(repo_root, "model_config", model)
    expected_class = "closed_source" if model["category"] == "commercial" else "open_source"
    if model_class != expected_class:
        raise ValueError(
            f"Model category {model['category']} must be below {expected_class}"
        )

    provider_path = _repo_path(repo_root, Path(str(model["provider_config"])))
    provider = load_yaml_object(provider_path)
    validate_contract(repo_root, "provider_config", provider)
    expected_provider_class = "api" if model_class == "closed_source" else "local"
    provider_root = repo_root / ACTIVE_PROVIDER_ROOTS[expected_provider_class]
    if not provider_path.is_relative_to(provider_root):
        raise ValueError(
            f"{model_class} model must use an active {expected_provider_class} provider"
        )
    if provider["provider_class"] != expected_provider_class:
        raise ValueError("Provider class differs from its active directory")

    runtime = dict(provider["defaults"])
    runtime.update(model["runtime"])
    if runtime.get("provider") != provider["provider_id"]:
        raise ValueError("Resolved provider ID differs from provider configuration")
    return runtime, model, provider


def assert_model_protocol_eligible(model: dict[str, Any], protocol: str) -> None:
    if protocol not in model["capabilities"]["eligible_protocols"]:
        raise ValueError(
            f"Model {model['model_id']} is not eligible for protocol {protocol}"
        )
    if model["capabilities"]["status"] != "verified":
        raise ValueError(
            f"Model {model['model_id']} capabilities are not verified"
        )


def _active_path(
    repo_root: Path, path: Path, relative_root: Path, label: str
) -> Path:
    resolved = _repo_path(repo_root, path)
    root = repo_root / relative_root
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label.capitalize()} config is outside {relative_root}: {resolved}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{label.capitalize()} config is missing: {resolved}")
    return resolved


def _repo_path(repo_root: Path, path: Path) -> Path:
    resolved = (path if path.is_absolute() else repo_root / path).resolve()
    if not resolved.is_relative_to(repo_root):
        raise ValueError(f"Configuration path must stay below the repository: {resolved}")
    return resolved
