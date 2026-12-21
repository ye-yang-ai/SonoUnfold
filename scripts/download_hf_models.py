#!/usr/bin/env python3
"""Download the VQA model set from Hugging Face into ``checkpoints``.

The command is deliberately resumable: ``snapshot_download`` reuses existing
files and the completeness check skips repositories whose indexed weight
shards are all present. Credentials are read from ``HF_TOKEN`` or from the
normal Hugging Face CLI login cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    relative_dir: str
    gated: bool = False


MODEL_SPECS = (
    ModelSpec("qwen3_vl_8b", "Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"),
    ModelSpec(
        "qwen3_vl_30b_a3b",
        "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "Qwen/Qwen3-VL-30B-A3B-Instruct",
    ),
    ModelSpec("internvl3_5_8b", "OpenGVLab/InternVL3_5-8B", "OpenGVLab/InternVL3_5-8B"),
    ModelSpec("glm4_6v_flash", "zai-org/GLM-4.6V-Flash", "zai-org/GLM-4.6V-Flash"),
    ModelSpec(
        "llava_onevision_1_5_8b",
        "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct",
        "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct",
    ),
    ModelSpec("minicpm_v_4_5", "openbmb/MiniCPM-V-4_5", "openbmb/MiniCPM-V-4_5"),
    ModelSpec("gemma3_27b_it", "google/gemma-3-27b-it", "google/gemma-3-27b-it", gated=True),
    ModelSpec(
        "medgemma_1_5_4b_it",
        "google/medgemma-1.5-4b-it",
        "google/medgemma-1.5-4b-it",
        gated=True,
    ),
    ModelSpec(
        "lingshu_i_8b",
        "lingshu-medical-mllm/Lingshu-I-8B",
        "lingshu-medical-mllm/Lingshu-I-8B",
    ),
    ModelSpec(
        "huatuogpt_vision_7b",
        "FreedomIntelligence/HuatuoGPT-Vision-7B",
        "FreedomIntelligence/HuatuoGPT-Vision-7B",
    ),
    ModelSpec(
        "medgemma_27b_it",
        "google/medgemma-27b-it",
        "google/medgemma-27b-it",
        gated=True,
    ),
    ModelSpec(
        "lingshu_32b",
        "lingshu-medical-mllm/Lingshu-32B",
        "lingshu-medical-mllm/Lingshu-32B",
    ),
    ModelSpec(
        "qwen2_5_vl_7b",
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "Qwen/Qwen2.5-VL-7B-Instruct",
    ),
    ModelSpec(
        "llava_med",
        "microsoft/llava-med-v1.5-mistral-7b",
        "microsoft/llava-med-v1.5-mistral-7b",
    ),
)


def _load_hub():
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on the user's env
        raise SystemExit(
            "huggingface_hub is missing. Install it with "
            "python -m pip install -U 'huggingface_hub[cli]' hf_xet"
        ) from exc
    return HfApi, snapshot_download


def _weight_files(model_dir: Path) -> set[str]:
    """Return all weight files referenced by a local index, if any."""
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = model_dir / name
        if not index_path.is_file():
            continue
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            return set(payload.get("weight_map", {}).values())
        except (OSError, json.JSONDecodeError):
            return set()
    return set()


def is_complete(model_dir: Path) -> bool:
    """Check the config and every indexed weight shard without network access."""
    if not (model_dir / "config.json").is_file():
        return False
    indexed = _weight_files(model_dir)
    if indexed:
        return all(
            (model_dir / name).is_file() and (model_dir / name).stat().st_size > 0
            for name in indexed
        )
    # Some repositories publish one unindexed weight file.
    return any(
        p.is_file() and p.stat().st_size > 0
        for pattern in ("*.safetensors", "pytorch_model.bin")
        for p in model_dir.glob(pattern)
    )


def _parse_selection(raw: str) -> list[ModelSpec]:
    by_key = {spec.key: spec for spec in MODEL_SPECS}
    by_repo = {spec.repo_id: spec for spec in MODEL_SPECS}
    if raw in {"all", "missing"}:
        return list(MODEL_SPECS)
    selected: list[ModelSpec] = []
    for value in raw.split(","):
        value = value.strip()
        if not value:
            continue
        spec = by_key.get(value) or by_repo.get(value)
        if spec is None:
            valid = ", ".join(by_key)
            raise SystemExit(f"Unknown model {value!r}. Use one of: {valid}")
        selected.append(spec)
    if not selected:
        raise SystemExit("No models selected")
    return selected


def _print_status(root: Path, specs: list[ModelSpec], only_missing: bool = False) -> list[ModelSpec]:
    missing: list[ModelSpec] = []
    print(f"checkpoint root: {root}")
    print(f"{'status':<10} {'key':<28} repo")
    print(f"{'-' * 10} {'-' * 28} {'-' * 55}")
    for spec in specs:
        target = root / spec.relative_dir
        complete = is_complete(target)
        status = "complete" if complete else "missing"
        if not complete:
            missing.append(spec)
        if not only_missing or not complete:
            print(f"{status:<10} {spec.key:<28} {spec.repo_id}")
    print(f"\ncomplete: {len(specs) - len(missing)}, missing/incomplete: {len(missing)}")
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default="missing",
        help="all, missing, a comma-separated list of keys, or repo IDs (default: missing)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "checkpoints",
        help="directory where model folders are stored",
    )
    parser.add_argument(
        "--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    )
    parser.add_argument("--token", default=None, help="HF token; prefer HF_TOKEN or `hf auth login`")
    parser.add_argument("--workers", type=int, default=4, help="parallel file downloads per repository")
    parser.add_argument("--list", action="store_true", help="show local status and exit")
    parser.add_argument("--dry-run", action="store_true", help="show downloads without starting them")
    args = parser.parse_args()

    specs = _parse_selection(args.models)
    missing = _print_status(args.root, specs, only_missing=args.models == "missing")
    if args.list or args.dry_run:
        for spec in missing:
            print(f"would download: {spec.repo_id} -> {args.root / spec.relative_dir}")
        return 0
    if not missing:
        print("Nothing to download.")
        return 0

    HfApi, snapshot_download = _load_hub()
    token = args.token or os.environ.get("HF_TOKEN")
    print(f"Hugging Face endpoint: {args.endpoint}")
    print("Proxy: " + (os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "<not set>"))
    if any(spec.gated for spec in missing) and not token:
        print(
            "Note: gated models require an accepted model license and an authenticated HF token "
            "(`hf auth login` or HF_TOKEN). Public models can still download without one."
        )

    failures = 0
    api = HfApi(endpoint=args.endpoint, token=token)
    for spec in missing:
        target = args.root / spec.relative_dir
        target.mkdir(parents=True, exist_ok=True)
        print(f"\n==> {spec.repo_id}\n    target: {target}")
        try:
            # A metadata request gives a useful early error for bad endpoint/auth.
            api.model_info(spec.repo_id)
            snapshot_download(
                repo_id=spec.repo_id,
                repo_type="model",
                local_dir=str(target),
                endpoint=args.endpoint,
                token=token,
                max_workers=max(1, args.workers),
            )
            if not is_complete(target):
                raise RuntimeError("download returned, but local weight index is incomplete")
            print(f"    complete: {target}")
        except Exception as exc:  # Continue with other public repositories.
            failures += 1
            print(f"    FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    print("\nFinal status:")
    _print_status(args.root, specs)
    if failures:
        print(f"{failures} repository(s) failed. Re-run the same command to resume.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
