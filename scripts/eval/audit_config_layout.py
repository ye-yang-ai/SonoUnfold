"""Audit the active release-native evaluation configuration layout."""

from __future__ import annotations

import csv
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config_layout import (  # noqa: E402
    ACTIVE_MODEL_ROOTS,
    ACTIVE_PROVIDER_ROOTS,
    ACTIVE_SUITE_ROOT,
    load_model_profile,
    load_suite_config,
    load_yaml_object,
)
from usvqa.eval.p3_gate_migrations import (  # noqa: E402
    DEFAULT_REGISTRY_PATHS,
    load_p3_gate_migration_registry,
)
from usvqa.runtime.schemas import validate_contract  # noqa: E402


MIGRATED_P3_ROSTER_STATUSES = {
    "completed_migrated",
    "completed_test_public_3condition",
}


def audit() -> list[str]:
    errors: list[str] = []
    migrated_profiles: set[str] = set()
    for registry_path in DEFAULT_REGISTRY_PATHS:
        try:
            migration_registry = load_p3_gate_migration_registry(
                REPO_ROOT, registry_path
            )
            migrated_profiles.update(
                str(entry["model_profile"])
                for entry in migration_registry["models"]
            )
        except Exception as error:  # noqa: BLE001 - aggregate audit findings
            errors.append(
                f"invalid P3 Gate migration registry {registry_path}: {error}"
            )

    expected_suites = {"smoke.yaml", "pilot.yaml", "formal.yaml"}
    suite_root = REPO_ROOT / ACTIVE_SUITE_ROOT
    actual_suites = {path.name for path in suite_root.glob("*.yaml")}
    if actual_suites != expected_suites:
        errors.append(
            f"active suites differ: expected={sorted(expected_suites)} "
            f"actual={sorted(actual_suites)}"
        )

    suites = {}
    for path in sorted(suite_root.glob("*.yaml")):
        try:
            suites[path.stem] = load_suite_config(REPO_ROOT, path)
        except Exception as error:  # noqa: BLE001 - aggregate audit findings
            errors.append(f"invalid suite {path.relative_to(REPO_ROOT)}: {error}")
    formal = suites.get("formal")
    if formal is not None:
        if formal.get("split") != "test" or formal.get("languages") != ["en"]:
            errors.append("formal suite must be exactly test.en")
        if formal.get("release_policy", {}).get("allowed_statuses") != ["final"]:
            errors.append("formal suite must accept only final releases")
        if formal.get("selection", {}).get("max_samples_per_protocol") is not None:
            errors.append("formal suite must select the full release")

    for provider_class, relative_root in ACTIVE_PROVIDER_ROOTS.items():
        for path in sorted((REPO_ROOT / relative_root).glob("*.yaml")):
            try:
                provider = load_yaml_object(path)
                validate_contract(REPO_ROOT, "provider_config", provider)
                if provider.get("provider_class") != provider_class:
                    errors.append(f"provider class/path mismatch: {path}")
            except Exception as error:  # noqa: BLE001
                errors.append(f"invalid provider {path.relative_to(REPO_ROOT)}: {error}")

    model_count = 0
    for relative_root in ACTIVE_MODEL_ROOTS.values():
        for path in sorted((REPO_ROOT / relative_root).glob("*.yaml")):
            model_count += 1
            try:
                load_model_profile(REPO_ROOT, path)
                if "configs/eval/legacy/" in path.read_text(encoding="utf-8"):
                    errors.append(f"active model references legacy config: {path}")
            except Exception as error:  # noqa: BLE001
                errors.append(f"invalid model {path.relative_to(REPO_ROOT)}: {error}")
    flat_models = sorted((REPO_ROOT / "configs/eval/models").glob("*.yaml"))
    if flat_models:
        errors.append(f"model configs are outside active class roots: {flat_models}")
    if model_count == 0:
        errors.append("no active model profiles found")

    roster_path = REPO_ROOT / "docs/benchmark/tables/model_roster.csv"
    roster_migrated_profiles: set[str] = set()
    with roster_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            config_path = str(row.get("config_path") or "")
            if row.get("p3") in MIGRATED_P3_ROSTER_STATUSES:
                roster_migrated_profiles.add(config_path)
            if not config_path:
                continue
            path = (REPO_ROOT / config_path).resolve()
            if not path.is_file():
                errors.append(f"roster config is missing: {config_path}")
            elif not any(
                path.is_relative_to(REPO_ROOT / root)
                for root in ACTIVE_MODEL_ROOTS.values()
            ):
                errors.append(f"roster config is not active: {config_path}")
    if roster_migrated_profiles != migrated_profiles:
        errors.append(
            "roster migrated P3 profiles differ from migration registry: "
            f"roster={sorted(roster_migrated_profiles)} "
            f"registry={sorted(migrated_profiles)}"
        )

    forbidden = ("BenchmarkLoader", "P3BenchmarkLoader", "data/annotations")
    for relative in (
        "scripts/eval/prepare_release_run.py",
        "scripts/eval/run_release_p3_gate.py",
        "scripts/eval/run_batch.py",
        "scripts/eval/score_run.py",
    ):
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        for token in forbidden:
            if token in source:
                errors.append(f"formal entry {relative} contains forbidden token {token}")
    for relative in (
        "configs/eval/schemas/run_config.schema.json",
        "configs/eval/schemas/experiment_manifest.schema.json",
    ):
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        if "configs/eval/legacy/models/" in source:
            errors.append(f"active artifact schema references legacy models: {relative}")
    return errors


def main() -> int:
    errors = audit()
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("active_eval_layout=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
