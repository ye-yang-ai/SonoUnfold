"""Prepare an exact-input prompt variant from a completed/compiled run."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from usvqa.eval.config import (  # noqa: E402
    load_jsonl,
    load_run_config,
    load_yaml_object,
    write_run_config,
)
from usvqa.eval.prompts import PromptTemplate  # noqa: E402
from usvqa.qa.jsonl import write_jsonl  # noqa: E402
from usvqa.runtime.input_compiler import compute_input_digest  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--prompt-config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = _repo_path(args.base_run)
    output_dir = _repo_path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    base_config = load_run_config(REPO_ROOT, base_dir)
    prompt_config_path = _repo_path(args.prompt_config)
    prompt_config = load_yaml_object(prompt_config_path)
    template_path = _repo_path(str(prompt_config["template_path"]))
    prompt = PromptTemplate.load(
        str(prompt_config["template_id"]),
        template_path,
        str(prompt_config["language"]),
    )
    if str(prompt_config["reasoning_mode"]) != "direct":
        raise ValueError("Exact-input prompt variant is restricted to Direct runs")
    config = copy.deepcopy(base_config)
    config["run_id"] = str(args.run_id)
    config["prompt"] = {
        "template_id": prompt.template_id,
        "template_digest": prompt.digest,
        "language": prompt.language,
        "reasoning_mode": str(prompt_config["reasoning_mode"]),
        "answer_format": str(prompt_config["answer_format"]),
    }
    config["output_dir"] = output_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    config["selection"]["pilot_manifest"] = config["selection"]["pilot_manifest"]
    validate_contract(REPO_ROOT, "run_config", config)

    items = load_jsonl(base_dir / "compiled_inputs.jsonl")
    variant_items = []
    for base_item in items:
        item = copy.deepcopy(base_item)
        item["audit"]["prompt_template_id"] = prompt.template_id
        rendered = prompt.render(item)
        item["audit"]["input_digest"] = compute_input_digest(
            item,
            prompt=rendered,
            prompt_template_digest=prompt.digest,
        )
        validate_contract(REPO_ROOT, "eval_item", item)
        variant_items.append(item)

    output_dir.mkdir(parents=True)
    write_run_config(output_dir / "run_config.yaml", config)
    write_jsonl(output_dir / "compiled_inputs.jsonl", variant_items)
    print(f"run_id={args.run_id}")
    print(f"items={len(variant_items)}")
    print(f"output_dir={output_dir}")
    return 0


def _repo_path(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
