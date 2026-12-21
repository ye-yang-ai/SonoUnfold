"""Build self-contained public/private subsets from a frozen test release."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from usvqa.release import builder as release_builder


LANGUAGES = ("en", "zh")
ROLES = ("public", "holdout")
STATIC_EXACT_EXCLUSIONS = {
    "DATASET_CARD.md",
    "README.md",
    "SHA256SUMS",
    "release.json",
    "manifests/files.jsonl",
    "manifests/frames.jsonl",
    "manifests/samples.jsonl",
    "manifests/subset_selection.json",
    "manifests/videos.jsonl",
}
STATIC_PREFIX_EXCLUSIONS = (
    "assets/",
    "evaluation/p3_runtime/",
    "evaluation/prompts/",
    "examples/",
    "gold/answers.",
    "gold/p3_events.jsonl",
    "gold/p3_runtime_answers.",
    "media/",
    "protocols/p3.",
    "questions/test.",
)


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


def plan_test_subset_release(
    *, parent_root: Path, selection_path: Path, role: str
) -> dict[str, Any]:
    parent_root = parent_root.resolve(strict=True)
    selection = _load_selection(parent_root, selection_path, role)
    questions = _selected_questions(parent_root, selection)
    p3_rows = _selected_p3(parent_root, selection)
    return {
        "role": role,
        "release_id": _release_id(role),
        "parent_release": str(parent_root),
        "selection": str(selection_path.resolve(strict=True)),
        "samples": len(selection["sample_ids"]),
        "static_questions_per_language": len(questions["en"]),
        "p3_instances": len(p3_rows["en"]),
        "registered_questions_per_language": len(questions["en"])
        + _p3_registered_count(p3_rows["en"]),
    }


def build_test_subset_release(
    *,
    repo_root: Path,
    parent_root: Path,
    selection_path: Path,
    output_root: Path,
    role: str,
    replace: bool = False,
) -> dict[str, Any]:
    if role not in ROLES:
        raise ValueError(f"Unsupported partition role: {role!r}")
    repo_root = repo_root.resolve(strict=True)
    parent_root = parent_root.resolve(strict=True)
    selection_path = selection_path.resolve(strict=True)
    output_root = output_root.resolve()
    if not output_root.is_relative_to((repo_root / "data/releases").resolve()):
        raise ValueError(f"Subset release must stay below data/releases: {output_root}")
    if output_root == parent_root:
        raise ValueError("Subset release cannot overwrite its parent release")
    if output_root.exists() and not replace:
        raise FileExistsError(f"Subset release already exists: {output_root}")

    parent = _read_object(parent_root / "release.json")
    selection = _load_selection(parent_root, selection_path, role)
    questions = _selected_questions(parent_root, selection)
    answers = _selected_rows_by_id(
        parent_root=parent_root,
        relative_pattern="gold/answers.{language}.jsonl",
        languages=LANGUAGES,
        key="qa_id",
        selected_ids=set(selection["qa_ids"]),
        label="answers",
    )
    protocols = _selected_p3(parent_root, selection)
    p3_ids = set(selection["p3_ids"])
    p3_events = _filter_rows(
        read_jsonl(parent_root / "gold/p3_events.jsonl"),
        key="p3_id",
        selected_ids=p3_ids,
    )
    runtime_answers = _selected_rows_by_id(
        parent_root=parent_root,
        relative_pattern="gold/p3_runtime_answers.{language}.jsonl",
        languages=LANGUAGES,
        key="p3_id",
        selected_ids=p3_ids,
        label="P3 runtime answers",
        require_exact=False,
    )
    sample_ids = set(selection["sample_ids"])
    samples = _filter_rows(
        read_jsonl(parent_root / "manifests/samples.jsonl"),
        key="sample_id",
        selected_ids=sample_ids,
    )
    frames = _filter_rows(
        read_jsonl(parent_root / "manifests/frames.jsonl"),
        key="sample_id",
        selected_ids=sample_ids,
    )
    videos = _filter_rows(
        read_jsonl(parent_root / "manifests/videos.jsonl"),
        key="sample_id",
        selected_ids=sample_ids,
    )
    _validate_subset_closure(
        selection=selection,
        questions=questions,
        answers=answers,
        protocols=protocols,
        p3_events=p3_events,
        samples=samples,
    )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    ).resolve()
    known_hashes: dict[str, tuple[str, int]] = {}
    try:
        _copy_static_payload(parent_root, staging)
        release_builder.write_release_prompt_snapshot(repo_root, staging)
        for language in LANGUAGES:
            release_builder._write_jsonl(
                staging / f"questions/test.{language}.jsonl", questions[language]
            )
            release_builder._write_jsonl(
                staging / f"gold/answers.{language}.jsonl", answers[language]
            )
            release_builder._write_jsonl(
                staging / f"protocols/p3.{language}.jsonl", protocols[language]
            )
            release_builder._write_jsonl(
                staging / f"gold/p3_runtime_answers.{language}.jsonl",
                runtime_answers[language],
            )
        release_builder._write_jsonl(staging / "gold/p3_events.jsonl", p3_events)
        release_builder._write_jsonl(staging / "manifests/samples.jsonl", samples)
        release_builder._write_jsonl(staging / "manifests/frames.jsonl", frames)
        release_builder._write_jsonl(staging / "manifests/videos.jsonl", videos)
        release_builder._write_json(
            staging / "manifests/subset_selection.json", selection
        )

        payload_paths = {
            str(row["path"]) for row in frames + videos
        } | _question_asset_paths(questions["en"])
        _copy_selected_paths(parent_root, staging, payload_paths)
        _write_filtered_p3_runtime(
            repo_root=repo_root,
            parent_root=parent_root,
            release_root=staging,
            protocols=protocols["en"],
            selected_sample_ids=sample_ids,
            known_hashes=known_hashes,
        )
        _write_examples(staging, questions["en"], answers["en"])
        counts = subset_counts(questions["en"], samples, protocols["en"])
        (staging / "README.md").write_text(
            _subset_readme(role, parent, selection, counts),
            encoding="utf-8",
            newline="\n",
        )
        (staging / "DATASET_CARD.md").write_text(
            _subset_dataset_card(role, counts),
            encoding="utf-8",
            newline="\n",
        )

        payload_inventory = release_builder._inventory(
            staging,
            known_hashes,
            excluded={"release.json", "manifests/files.jsonl", "SHA256SUMS"},
        )
        release_fingerprint = release_builder._canonical_digest(payload_inventory)
        release_builder._write_jsonl(
            staging / "manifests/files.jsonl", payload_inventory
        )
        release_builder._write_sha256sums(staging)
        data_members = sorted(
            path.relative_to(staging).as_posix()
            for path in staging.rglob("*")
            if path.is_file() and path.name != "release.json"
        )
        data_bundle = release_builder._bundle_manifest(staging, data_members)
        schema_bundle = release_builder._bundle_for_prefixes(staging, ("schemas/",))
        prompt_bundle = release_builder._bundle_for_prefixes(
            staging, ("evaluation/prompts/",)
        )
        selection_bundle = release_builder._bundle_manifest(
            staging, ["manifests/subset_selection.json"]
        )
        scorer_bundle = release_builder._bundle_manifest(
            staging,
            [
                "evaluation/metric_config.json",
                "evaluation/score.py",
                "gold/scoring_manifest.json",
            ],
        )
        manifest = _subset_manifest(
            parent=parent,
            role=role,
            selection=selection,
            counts=counts,
            payload_inventory=payload_inventory,
            release_fingerprint=release_fingerprint,
            data_bundle=data_bundle,
            schema_bundle=schema_bundle,
            prompt_bundle=prompt_bundle,
            selection_bundle=selection_bundle,
            scorer_bundle=scorer_bundle,
        )
        release_builder._write_json(staging / "release.json", manifest)
        release_builder._validate_built_release(staging, "test")
        _validate_output_membership(staging, selection)

        if output_root.exists():
            shutil.rmtree(output_root)
        staging.replace(output_root)
        output_root.chmod(0o755 if role == "public" else 0o700)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def audit_test_subset_release_pair(
    *, parent_root: Path, public_root: Path, holdout_root: Path
) -> dict[str, Any]:
    roots = {
        "parent": parent_root.resolve(strict=True),
        "public": public_root.resolve(strict=True),
        "holdout": holdout_root.resolve(strict=True),
    }
    manifests = {
        name: _read_object(root / "release.json") for name, root in roots.items()
    }
    for role in ROLES:
        manifest = manifests[role]
        if manifest.get("partition_role") != role:
            raise ValueError(f"{role} release has the wrong partition role")
        parent_identity = manifest.get("parent_release") or {}
        for key in ("release_id", "release_fingerprint", "data_release_digest"):
            if parent_identity.get(key) != manifests["parent"].get(key):
                raise ValueError(f"{role} release does not identify its parent {key}")
    if manifests["public"].get("partition_digest") != manifests["holdout"].get(
        "partition_digest"
    ):
        raise ValueError("Public and holdout releases use different partitions")

    relative_sources = {
        "sample_ids": "manifests/samples.jsonl",
        "qa_ids": "questions/test.en.jsonl",
        "p3_ids": "protocols/p3.en.jsonl",
    }
    key_names = {"sample_ids": "sample_id", "qa_ids": "qa_id", "p3_ids": "p3_id"}
    audit: dict[str, Any] = {}
    for label, relative in relative_sources.items():
        key = key_names[label]
        identifiers = {
            name: {str(row[key]) for row in read_jsonl(root / relative)}
            for name, root in roots.items()
        }
        overlap = identifiers["public"] & identifiers["holdout"]
        missing = identifiers["parent"] - (
            identifiers["public"] | identifiers["holdout"]
        )
        extra = (
            identifiers["public"] | identifiers["holdout"]
        ) - identifiers["parent"]
        if overlap or missing or extra:
            raise ValueError(
                f"Partition audit failed for {label}: overlap={len(overlap)}, "
                f"missing={len(missing)}, extra={len(extra)}"
            )
        audit[label] = {
            "parent": len(identifiers["parent"]),
            "public": len(identifiers["public"]),
            "holdout": len(identifiers["holdout"]),
            "overlap": 0,
            "union_complete": True,
        }
    return {
        "status": "passed",
        "partition_digest": manifests["public"]["partition_digest"],
        **audit,
    }


def subset_counts(
    questions: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    protocols: list[dict[str, Any]],
) -> dict[str, Any]:
    p3_registered = _p3_registered_count(protocols)
    return {
        "questions": {language: len(questions) for language in LANGUAGES},
        "static_questions_per_language": len(questions),
        "p3_registered_questions_per_language": p3_registered,
        "registered_questions_per_language": len(questions) + p3_registered,
        "samples": len(samples),
        "p3_instances": len(protocols),
        "by_dataset": dict(
            sorted(Counter(str(row["dataset_id"]) for row in samples).items())
        ),
        "by_protocol": dict(
            sorted(Counter(str(row["protocol"]) for row in questions).items())
        ),
        "by_response_type": dict(
            sorted(Counter(str(row["response_type"]) for row in questions).items())
        ),
    }


def _load_selection(
    parent_root: Path, selection_path: Path, role: str
) -> dict[str, Any]:
    if role not in ROLES:
        raise ValueError(f"Unsupported partition role: {role!r}")
    parent = _read_object(parent_root / "release.json")
    selection = _read_object(selection_path)
    if selection.get("schema_version") != "uteval.selection.v1":
        raise ValueError("Selection manifest schema is not uteval.selection.v1")
    policy = selection.get("sampling_policy") or {}
    expected = {
        "release_id": parent.get("release_id"),
        "release_fingerprint": parent.get("release_fingerprint"),
        "data_release_digest": parent.get("data_release_digest"),
        "split": "test",
    }
    mismatches = {
        key: (selection.get(key), value)
        for key, value in expected.items()
        if selection.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Selection does not identify the parent release: {mismatches}")
    if policy.get("partition_role") != role:
        raise ValueError(
            f"Selection role {policy.get('partition_role')!r} does not match {role!r}"
        )
    for key in ("sample_ids", "qa_ids", "p3_ids"):
        values = selection.get(key)
        if not isinstance(values, list) or len(values) != len(set(values)):
            raise ValueError(f"Selection {key} must be a unique list")
    return selection


def _selected_questions(
    parent_root: Path, selection: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    selected = set(selection["qa_ids"])
    result = _selected_rows_by_id(
        parent_root=parent_root,
        relative_pattern="questions/test.{language}.jsonl",
        languages=LANGUAGES,
        key="qa_id",
        selected_ids=selected,
        label="questions",
    )
    for language, rows in result.items():
        sample_ids = {str(row["sample_id"]) for row in rows}
        if sample_ids != set(selection["sample_ids"]):
            raise ValueError(f"{language} questions do not cover selected samples exactly")
    return result


def _selected_p3(
    parent_root: Path, selection: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    return _selected_rows_by_id(
        parent_root=parent_root,
        relative_pattern="protocols/p3.{language}.jsonl",
        languages=LANGUAGES,
        key="p3_id",
        selected_ids=set(selection["p3_ids"]),
        label="P3 protocols",
    )


def _selected_rows_by_id(
    *,
    parent_root: Path,
    relative_pattern: str,
    languages: Iterable[str],
    key: str,
    selected_ids: set[str],
    label: str,
    require_exact: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    result = {
        language: _filter_rows(
            read_jsonl(parent_root / relative_pattern.format(language=language)),
            key=key,
            selected_ids=selected_ids,
        )
        for language in languages
    }
    id_lists = {
        language: [str(row[key]) for row in rows] for language, rows in result.items()
    }
    if len({tuple(values) for values in id_lists.values()}) != 1:
        raise ValueError(f"Bilingual {label} IDs or order differ")
    if require_exact and set(next(iter(id_lists.values()), [])) != selected_ids:
        raise ValueError(f"Parent release does not contain the selected {label} exactly")
    return result


def _filter_rows(
    rows: Iterable[dict[str, Any]], *, key: str, selected_ids: set[str]
) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get(key)) in selected_ids]


def _validate_subset_closure(
    *,
    selection: dict[str, Any],
    questions: dict[str, list[dict[str, Any]]],
    answers: dict[str, list[dict[str, Any]]],
    protocols: dict[str, list[dict[str, Any]]],
    p3_events: list[dict[str, Any]],
    samples: list[dict[str, Any]],
) -> None:
    sample_ids = set(selection["sample_ids"])
    if {str(row["sample_id"]) for row in samples} != sample_ids:
        raise ValueError("Selected sample manifest is not an exact closure")
    for language in LANGUAGES:
        question_ids = [str(row["qa_id"]) for row in questions[language]]
        answer_ids = [str(row["qa_id"]) for row in answers[language]]
        if question_ids != answer_ids:
            raise ValueError(f"Question/gold order differs for {language}")
        if any(str(row["sample_id"]) not in sample_ids for row in questions[language]):
            raise ValueError(f"Question outside selected samples for {language}")
    event_ids = [str(row["p3_id"]) for row in p3_events]
    for language in LANGUAGES:
        if [str(row["p3_id"]) for row in protocols[language]] != event_ids:
            raise ValueError(f"P3 protocol/event order differs for {language}")


def _copy_static_payload(parent_root: Path, release_root: Path) -> None:
    for source in sorted(path for path in parent_root.rglob("*") if path.is_file()):
        relative = source.relative_to(parent_root).as_posix()
        if relative in STATIC_EXACT_EXCLUSIONS or relative.startswith(
            STATIC_PREFIX_EXCLUSIONS
        ):
            continue
        _copy_file(source, release_root / relative)


def _copy_selected_paths(
    parent_root: Path, release_root: Path, relative_paths: Iterable[str]
) -> None:
    for value in sorted(set(relative_paths)):
        relative = _safe_relative(value)
        _copy_file(parent_root.joinpath(*relative.parts), release_root.joinpath(*relative.parts))


def _copy_file(source: Path, destination: Path) -> None:
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"Missing or non-regular parent release file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _safe_relative(value: str) -> PurePosixPath:
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or "\\" in value:
        raise ValueError(f"Unsafe release-relative path: {value!r}")
    return relative


def _question_asset_paths(rows: Iterable[dict[str, Any]]) -> set[str]:
    result: set[str] = set()
    for row in rows:
        reference = row.get("reference_asset")
        if reference:
            result.add(str(reference))
        result.update(str(value) for value in (row.get("choice_assets") or {}).values())
    return result


def _write_filtered_p3_runtime(
    *,
    repo_root: Path,
    parent_root: Path,
    release_root: Path,
    protocols: list[dict[str, Any]],
    selected_sample_ids: set[str],
    known_hashes: dict[str, tuple[str, int]],
) -> None:
    p3_ids = [str(row["p3_id"]) for row in protocols]
    sources = {
        str(row["p3_id"]): row
        for row in read_jsonl(parent_root / "evaluation/p3_runtime/sources.en.jsonl")
    }
    selected_sources = [sources[p3_id] for p3_id in p3_ids]
    if {str(row["sample_id"]) for row in selected_sources} - selected_sample_ids:
        raise ValueError("P3 runtime source lies outside selected samples")
    sample_id_map = {
        str(row["internal_video_id"]): str(row["sample_id"])
        for row in selected_sources
    }
    p3_id_map = {
        str(row["internal_p3_instance_id"]): str(row["p3_id"])
        for row in selected_sources
    }
    p3_rows = [dict(row["plan"]) for row in selected_sources]
    by_dataset: dict[str, set[str]] = defaultdict(set)
    for row in selected_sources:
        by_dataset[str(row["dataset_id"])].add(str(row["internal_video_id"]))
    frame_path_map: dict[str, str] = {}
    for dataset, video_ids in by_dataset.items():
        frame_rows = read_jsonl(
            repo_root / f"data/manifests/frames_v1/{dataset}/frame_index.jsonl"
        )
        for row in frame_rows:
            video_id = str(row["video_id"])
            if video_id not in video_ids:
                continue
            source_rel = release_builder._normalize_repo_path(
                repo_root, str(row["path"])
            ).as_posix()
            suffix = Path(source_rel).suffix.lower()
            release_path = (
                f"media/{dataset}/{sample_id_map[video_id]}/frames/"
                f"{int(row['frame_index']):06d}{suffix}"
            )
            if not (release_root / release_path).is_file():
                raise FileNotFoundError(f"Selected P3 frame is missing: {release_path}")
            frame_path_map[source_rel] = release_path
    release_builder._write_p3_runtime_bundle(
        repo_root=repo_root,
        release_root=release_root,
        selected_video_ids=set(sample_id_map),
        sample_id_map=sample_id_map,
        p3_id_map=p3_id_map,
        p3_rows=p3_rows,
        frame_path_map=frame_path_map,
        known_hashes=known_hashes,
    )


def _write_examples(
    release_root: Path,
    questions: list[dict[str, Any]],
    answers: list[dict[str, Any]],
) -> None:
    gold = {str(row["qa_id"]): row for row in answers}
    examples = []
    for question in questions:
        answer = gold[str(question["qa_id"])]
        if "answer" not in answer:
            continue
        examples.append(
            {
                "schema_version": "usvqa.release_prediction.v1",
                "qa_id": question["qa_id"],
                "prediction": answer["answer"],
                "status": "answered",
            }
        )
        if len(examples) == 3:
            break
    release_builder._write_jsonl(
        release_root / "examples/predictions.example.jsonl", examples
    )
    script = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "python evaluation/score.py --release-root . --language en "
        "--predictions examples/predictions.example.jsonl --output-dir example_score\n"
    )
    path = release_root / "examples/score_command.sh"
    path.write_text(script, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def _subset_manifest(
    *,
    parent: dict[str, Any],
    role: str,
    selection: dict[str, Any],
    counts: dict[str, Any],
    payload_inventory: list[dict[str, Any]],
    release_fingerprint: str,
    data_bundle: dict[str, Any],
    schema_bundle: dict[str, Any],
    prompt_bundle: dict[str, Any],
    selection_bundle: dict[str, Any],
    scorer_bundle: dict[str, Any],
) -> dict[str, Any]:
    result = copy.deepcopy(parent)
    result.update(
        release_id=_release_id(role),
        release_type=(
            "test_public_subset_with_public_gold"
            if role == "public"
            else "test_holdout_private_subset_with_gold"
        ),
        split="test",
        partition_role=role,
        distribution_scope="public" if role == "public" else "private",
        parent_release={
            "release_id": parent["release_id"],
            "release_fingerprint": parent["release_fingerprint"],
            "data_release_digest": parent["data_release_digest"],
        },
        partition_digest=selection["sampling_policy"]["partition_digest"],
        partition_selection_digest=selection["selection_digest"],
        subset_policy={
            "algorithm": "selection_manifest_filter_v1",
            "selection_path": "manifests/subset_selection.json",
            "qa_content_regenerated": False,
            "identifiers_preserved": True,
        },
        counts=counts,
        payload={
            "file_count": len(payload_inventory),
            "byte_count": sum(int(row["byte_count"]) for row in payload_inventory),
        },
        release_fingerprint=release_fingerprint,
        data_release_digest=data_bundle["digest"],
        data_bundle=data_bundle,
        schema_digest=schema_bundle["digest"],
        schema_bundle=schema_bundle,
        prompt_bundle_digest=prompt_bundle["digest"],
        prompt_bundle=prompt_bundle,
        selection_digest=selection_bundle["digest"],
        selection_bundle=selection_bundle,
        scorer_digest=scorer_bundle["digest"],
        scorer_bundle=scorer_bundle,
    )
    return result


def _subset_readme(
    role: str,
    parent: dict[str, Any],
    selection: dict[str, Any],
    counts: dict[str, Any],
) -> str:
    access = (
        "This is the reproducible public evaluation package with public gold."
        if role == "public"
        else "PRIVATE: reserved holdout package. Do not distribute or use for tuning."
    )
    return f"""# UTEval 1.5 Test {role.title()} Release

{access}

This package is a filtered, self-contained derivative of `{parent['release_id']}`.
Existing QA content and identifiers are preserved; QA was not regenerated.

- Partition role: `{role}`
- Partition digest: `{selection['sampling_policy']['partition_digest']}`
- Samples: {counts['samples']}
- Static QA per language: {counts['static_questions_per_language']}
- P3 instances: {counts['p3_instances']}
- Registered questions per language: {counts['registered_questions_per_language']}

Validate the package:

```bash
python evaluation/validate_release.py --release-root . --verify-hashes
```

Score canonical-choice predictions:

```bash
python evaluation/score.py --release-root . --language en \\
  --predictions /path/to/predictions.jsonl --output-dir /path/to/score
```

The model runner must not load `gold/` while constructing model inputs.
"""


def _subset_dataset_card(role: str, counts: dict[str, Any]) -> str:
    visibility = "public reproducibility" if role == "public" else "private reserved holdout"
    return f"""# Dataset Card

UTEval 1.5 evaluates non-cardiac ultrasound video understanding under P1-P4.
This is the `{role}` test partition for {visibility}, containing
{counts['samples']} videos and {counts['registered_questions_per_language']}
registered questions per language.

The package is derived by filtering the frozen full test release at canonical
`sample_id` level. All checkpoints, chains, P3 plans, media, assets and gold for
one sample remain in the same partition. It is not a clinical device.
"""


def _validate_output_membership(
    root: Path, selection: dict[str, Any]
) -> None:
    question_ids = {
        str(row["qa_id"]) for row in read_jsonl(root / "questions/test.en.jsonl")
    }
    sample_ids = {
        str(row["sample_id"]) for row in read_jsonl(root / "manifests/samples.jsonl")
    }
    p3_ids = {
        str(row["p3_id"]) for row in read_jsonl(root / "protocols/p3.en.jsonl")
    }
    expected = {
        "qa_ids": set(selection["qa_ids"]),
        "sample_ids": set(selection["sample_ids"]),
        "p3_ids": set(selection["p3_ids"]),
    }
    actual = {
        "qa_ids": question_ids,
        "sample_ids": sample_ids,
        "p3_ids": p3_ids,
    }
    if actual != expected:
        raise ValueError("Built subset membership differs from its selection manifest")


def _p3_registered_count(rows: Iterable[dict[str, Any]]) -> int:
    return sum(1 + len(row.get("s_chain_template_ids") or []) for row in rows)


def _release_id(role: str) -> str:
    return (
        "uteval_v1.5_test_public"
        if role == "public"
        else "uteval_v1.5_test_holdout_private"
    )


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value
